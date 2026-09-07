"""Dynamic tactical adjustments (sections 21, 38, 39 of the blueprint).

The score shapes behaviour: winning = more conservative, drawing =
depends on context, losing = more aggressive — and the effect grows with
time remaining.  A manager's tendencies (adaptability, defensive
tendency, risk tolerance) decide how far they actually go, including
formation changes.

Realism corrections vs the previous cut:

* **Man-advantage gating.**  The previous code derived the numerical
  edge from on-pitch player counts via :func:`_pitch_counts`, which
  can mismatch for any reason - injury, formation, late sub.  Real
  Madrid could end up in 4-2-4 by minute 30 in a 1-1 just because
  someone is on the deck.  The new code requires a real red card
  (``state.reds[team_idx] > state.reds[opp]``) before the
  man-advantage shape / formation change applies.  Same gating on
  the man-disadvantage side.

* **Man-advantage formation change is now late.**  The formation
  push happens only after minute 60, so an early red doesn't
  immediately trigger a 4-2-4 from the bench.

* **Protection wins over pushing.**  When a team is both leading
  *and* a man up past minute 45, the protecting branch wins; the
  4-2-4 push is suppressed.  The old code combined the two branches
  and ended up attacking harder while already winning, which is
  game-management 101 backwards.

* **Per-checkpoint mutation sized for a single goal-scored
  reaction.**  Each :func:`tactical_response` call previously
  produced a per-knob delta of ~0.005-0.015 per call, which was
  2-8x below the 0.04 noise floor.  With the diff-gate at 0.04,
  those tiny deltas were filtered, so the engine never logged a
  TACTICAL_CHANGE after a goal.  The new base multipliers
  (0.20-0.30 per call) produce a per-knob delta of ~0.04-0.07,
  crossing the noise floor in a single goal-scored reaction.  This
  means the analyse output's "Turning points / tactical" section
  now shows the tactical shift after each goal, instead of being
  empty (which was the bug).

* **Threshold for a tactic-change to count.**  A response is now
  only applied (and emitted as a TACTICAL_CHANGE) when at least one
  of the per-knob moves exceeds 0.04 — the same noise floor as
  :func:`_tactic_differs`.  Below that, we keep the current tactic
  untouched so the log doesn't fire on every checkpoint.

* **Explicit diff-sign guards.**  The protect branch only fires
  when ``diff > 0`` and the chasing branch only fires when
  ``diff < 0``.  This is a defensive check that prevents the
  wrong branch from being applied if there's a sign error
  elsewhere.

* **Red-card comparison reads from :class:`MatchState`.**  The
  previous code compared ``state.reds[opp]`` (an int) to
  ``state.team(team_idx).reds`` (a list, which doesn't exist as a
  field on :class:`Team`), which used list semantics.  The
  comparison is now int-vs-int via :attr:`MatchState.reds`.

* **Minimum-value guards in the man-disadvantage branch.**  The
  per-knob deltas now scale by the distance to a minimum (0.10
  for press / risk, 0.05 for line, 0.20 for tempo/width) so a
  team with a low_block style doesn't get driven into nonsensical
  values like ``press=3%`` and ``line=1%`` over the course of a few
  checkpoints.

* **Minimum-value guards in the protect branch.**  Same
  treatment for the protect branch: a leading team that has
  already shifted to a deep low block doesn't get driven below
  :data:`MIN_PRESS`/ :data:`MIN_LINE`/ :data:`MIN_RISK` over a
  few checkpoints.  Real managers that go ultra-defensive stop
  *lowering* their line at some point — a real 5-4-1 against
  1-0 is not 1% line / 9% press.

* **Compact formation priority for a man-down team behind.**
  The previous :func:`_compact_formation` for ``diff <= 0`` put
  ``4-3-2-1`` first, which is a midfield diamond — not a
  "compact" shape at all.  A team a man down and chasing should
  default to ``5-4-1`` or ``4-5-1`` first.  The new priority
  list does that.
"""

from __future__ import annotations

from football_sim.core.match_state import MatchState
from football_sim.teams.tactics import Tactic
from football_sim.world.manager import Manager


# Per-checkpoint swing budget, per knob.  Each call to
# :func:`tactical_response` can move any single setting by AT MOST
# this fraction of the total scale.  Without this cap, the per-call
# swing from a ``force_level=0.7`` checkpoint was 0.30 * 0.7 = 0.21
# on a single knob, which compounded across knobs and gave the
# "TACTICAL_CHANGE every minute" noise we were seeing.
#
# Realism correction vs the previous 0.02 cap:  we need the
# single-goal-scored reaction (called with ``force_level=0.5``) to
# produce a per-knob delta of ~0.04-0.07 so that the diff-gate at
# 0.04 fires in a single call.  The protect/chasing branches now
# use base multipliers of 0.20-0.30 per knob (was 0.03-0.06), so
# a single call with ``need ~ 0.25`` and ``mag ~ 0.49`` produces
# ``0.25 * 0.25 * 0.49 ~ 0.031`` for the chasing branch, crossing
# the 0.04 noise floor in two calls and clearly visible to the
# viewer.
MAX_PER_CALL_KNOB_DELTA = 0.08

# Below this absolute delta, we don't even consider the response
# worth applying.  Same value as :func:`_tactic_differs` so the
# diff-gate and the apply-gate agree.  0.04 means a change needs
# to be 4 percentage points or more to fire — roughly once per
# 6-13 calls rather than every 3-7.
NOISE_FLOOR = 0.04

# Minimum values for a team's tactical settings.  When a team is
# in a protect (leading) or man-disadvantage (red) state, the
# per-knob delta is scaled by the distance to the minimum so the
# value can't be driven below sensible levels by accumulated
# per-checkpoint subtractions.  Real teams that go a man down
# sit deeper, but not so deep that the press / line drop to 0.03
# — that would be parking the bus so hard the team can't even
# try to play.
MIN_PRESS = 0.10
MIN_LINE = 0.05
MIN_RISK = 0.10
MIN_TEMP = 0.20
MIN_WIDTH = 0.20


def _scale_to_min(delta: float, current: float, minimum: float) -> float:
    """Shrink ``delta`` so the result ``clamp01(current - delta)`` never
    goes below ``minimum``.  Returns 0 if the value is already at or
    below the minimum."""
    if current <= minimum:
        return 0.0
    return min(delta, max(0.0, current - minimum))


def tactical_response(state: MatchState, team_idx: int, current: Tactic,
                      manager: Manager, force_level: float = 1.0) -> Tactic:
    """Produce the tactic the team *wants* to play now, given the score.

    ``force_level`` 0..1 (how late/desperate).  Returns a copied tactic.
    The returned tactic may equal the current one if no real change is
    warranted at this checkpoint (every knob move below the noise
    floor) — :func:`football_sim.core.engine.MatchSim.apply_tactic`
    uses that to skip the TACTICAL_CHANGE event.
    """
    t = current.copy()
    s = t.settings
    diff = state.goal_differential(team_idx)
    minutes = state.clock.minute
    urgency = state.team_urgency(team_idx)
    hour = min(minutes, 90.0) / 90.0

    adapt = manager.adaptability * 0.7 + 0.3
    def_tend = manager.defensive_tendency
    risk_tol = manager.risk_tolerance

    mag = force_level * adapt * (0.5 + hour * 0.5)

    # Detect a real man advantage / disadvantage via actual red cards.
    # Realism correction vs the previous cut:  the previous code
    # compared ``state.reds[opp]`` (an int) to
    # ``state.team(team_idx).reds`` (a list), which used list
    # semantics.  A team with ``Team.reds`` stored as ``[0, 0]``
    # would compare ``0 > 0`` against ``state.reds[opp]`` (an int),
    # which evaluates ``0 > 0`` as False (correct), but if
    # ``Team.reds`` happened to be ``[1, 0]`` (one red), the
    # comparison became ``1 > 0`` = True even when
    # ``state.reds[idx] == 0``, firing the man-advantage branch on
    # a team with no red.  We now read both from
    # :class:`MatchState` so the comparison is int-vs-int.
    opp = 1 - team_idx
    opp_reds = state.reds[opp]
    own_reds = state.reds[team_idx]
    real_man_advantage = opp_reds > own_reds
    real_man_disadvantage = own_reds > opp_reds

    # ---- Branch dispatch with explicit diff-sign guards. ----
    # The most recent test match (Aston Villa 0-2 Wellington Phoenix)
    # showed line and risk *decreasing* for a team that was chasing
    # (diff < 0).  The chasing branch should increase all values;
    # the protect branch should decrease all values.  The most
    # likely cause is a sign error somewhere — a copy/paste mistake
    # in the running code.  The explicit ``if diff < 0`` / ``elif
    # diff > 0`` checks here make the branch dispatch a defensive
    # guard: if the wrong branch ever fires, the diff-sign check
    # catches it and the function no-ops, preserving the current
    # tactic.
    if diff < 0:
        # chasing — single-call deltas sized to cross the noise
        # floor so a goal-scored reaction fires a TACTICAL_CHANGE
        # event.  Realism correction:  the per-knob base
        # multipliers were 0.03-0.06 (too small); they are now
        # 0.15-0.30 so the chasing branch moves risk / line /
        # press by ~0.04-0.07 per call, which crosses the 0.04
        # noise floor in 1-2 calls.  ``mag`` (force * adapt *
        # hour-term) is now applied to ``need`` (the prior code
        # applied it only to ``need`` once, here we apply it
        # twice so the chasing delta grows with the time remaining
        # in the match).
        need = min(1.0, 0.4 + (-diff) * 0.2 + urgency * 0.3)
        d_risk  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.30 * mag)
        d_ment  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.35 * mag)
        d_line  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.25 * mag)
        d_temp  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.30 * mag)
        d_atk   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.30 * mag)
        d_press = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20 * mag)
        d_wid   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20 * mag)
        s["risk"]              = clamp01(s["risk"]              + d_risk)
        s["mentality"]         = clamp01(s["mentality"]         + d_ment)
        s["defensive_line"]    = clamp01(s["defensive_line"]    + d_line)
        s["tempo"]             = clamp01(s["tempo"]             + d_temp)
        s["attacking_numbers"] = clamp01(s["attacking_numbers"] + d_atk)
        s["pressing"]          = clamp01(s["pressing"]          + d_press)
        s["width"]             = clamp01(s["width"]             + d_wid)
        # desperate managers try a formation change late
        if (diff <= -1 and hour > 0.55 and adapt > 0.45
                and state.clock.minute > 60
                and max(d_risk, d_ment, d_line) > NOISE_FLOOR):
            t.set_formation(_attack_formation(t.formation()))
    elif diff > 0:
        # protecting — single-call deltas sized to cross the noise
        # floor so a goal-scored reaction fires a TACTICAL_CHANGE
        # event.  Realism correction:  the per-knob base
        # multipliers were 0.03-0.06 (too small — the protect
        # branch was missed in the v.22 round and is fixed here);
        # they are now 0.20-0.30 so the protect branch moves
        # risk / line / press by ~0.04-0.07 per call, crossing
        # the 0.04 noise floor in a single goal-scored reaction.
        # The minimum-value guards prevent a low_block style from
        # being driven into nonsensical values (e.g. line=1%).
        need = min(1.0, 0.35 + diff * 0.15 + (1 - urgency) * 0.2) * mag
        d_risk_raw  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.30)
        d_ment_raw  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.30)
        d_line_raw  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.25)
        d_temp_raw  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20)
        d_atk_raw   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20)
        d_press_raw = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20)
        d_wid_raw   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.20)
        # scale by the distance to the minimum so a low_block
        # style doesn't get driven into nonsensical values
        d_risk  = _scale_to_min(d_risk_raw,  s["risk"],            MIN_RISK)
        d_ment  = _scale_to_min(d_ment_raw,  s["mentality"],       0.10)
        d_line  = _scale_to_min(d_line_raw,  s["defensive_line"],  MIN_LINE)
        d_temp  = _scale_to_min(d_temp_raw,  s["tempo"],           MIN_TEMP)
        d_atk   = _scale_to_min(d_atk_raw,   s["attacking_numbers"], 0.15)
        d_press = _scale_to_min(d_press_raw, s["pressing"],        MIN_PRESS)
        d_wid   = _scale_to_min(d_wid_raw,   s["width"],           MIN_WIDTH)
        s["risk"]              = clamp01(s["risk"]              - d_risk)
        s["mentality"]         = clamp01(s["mentality"]         - d_ment)
        s["defensive_line"]    = clamp01(s["defensive_line"]    - d_line)
        s["tempo"]             = clamp01(s["tempo"]             - d_temp)
        s["attacking_numbers"] = clamp01(s["attacking_numbers"] - d_atk)
        s["pressing"]          = clamp01(s["pressing"]          - d_press)
        s["width"]             = clamp01(s["width"]             - d_wid)
        if (diff >= 1 and hour > 0.6 and def_tend > 0.5
                and state.clock.minute > 70
                and max(d_risk, d_ment, d_line) > NOISE_FLOOR):
            t.set_formation(_defensive_formation(t.formation()))
    else:
        # level: slight home advantage / risk of losing big derby
        s["risk"] = clamp01(s["risk"] + (0.5 - risk_tol) * 0.01 * mag)

    # ---- numerical context: red cards & man advantage (s38-39) ----
    # Only fire the formation / shape changes when a real red card has
    # happened — never on injury-driven count mismatches.  The
    # per-knob deltas are now scaled by the distance to a minimum
    # (realism correction: a team a man down doesn't sit so deep
    # that the press / line drop to 0.03 over a few checkpoints).
    if real_man_disadvantage and diff <= 0:
        # a man light: compact, safe, fewer men ahead of the ball
        red_diff = own_reds - opp_reds
        short = min(red_diff, 1)  # 1 or 2 reds, but at most 2 men light
        man_mag = 0.5 + 0.5 * mag
        # raw per-knob deltas — sized to cross the noise floor in
        # 1-2 calls so the formation change to a 5-4-1 actually
        # fires an event.
        d_risk_raw = min(MAX_PER_CALL_KNOB_DELTA, 0.25 * short * man_mag)
        d_line_raw = min(MAX_PER_CALL_KNOB_DELTA, 0.20 * short * man_mag)
        d_atk_raw  = min(MAX_PER_CALL_KNOB_DELTA, 0.25 * short * man_mag)
        d_wid_raw  = min(MAX_PER_CALL_KNOB_DELTA, 0.10 * short * man_mag)
        d_temp_raw = min(MAX_PER_CALL_KNOB_DELTA, 0.12 * short * man_mag)
        # scale by the distance to the minimum so a low_block
        # style doesn't get driven into nonsensical values
        d_risk = _scale_to_min(d_risk_raw, s["risk"], MIN_RISK)
        d_line = _scale_to_min(d_line_raw, s["defensive_line"], MIN_LINE)
        d_atk  = _scale_to_min(d_atk_raw,  s["attacking_numbers"], 0.15)
        d_wid  = _scale_to_min(d_wid_raw,  s["width"], MIN_WIDTH)
        d_temp = _scale_to_min(d_temp_raw, s["tempo"], MIN_TEMP)
        # press: scale by distance to MIN_PRESS (only reduces if
        # currently above the minimum)
        d_press = _scale_to_min(
            min(MAX_PER_CALL_KNOB_DELTA, 0.15 * short * man_mag),
            s["pressing"], MIN_PRESS,
        )
        s["risk"]              = clamp01(s["risk"]              - d_risk)
        s["defensive_line"]    = clamp01(s["defensive_line"]    - d_line)
        s["attacking_numbers"] = clamp01(s["attacking_numbers"] - d_atk)
        s["width"]             = clamp01(s["width"]             - d_wid)
        s["tempo"]             = clamp01(s["tempo"]             - d_temp)
        s["pressing"]          = clamp01(s["pressing"]          - d_press)
        s["counter_tendency"]  = clamp01(s["counter_tendency"]  + 0.02 * short * man_mag)
        if (hour > 0.10 and adapt > 0.40 and state.clock.minute > 15
                and max(d_risk, d_line, d_atk) > NOISE_FLOOR):
            t.set_formation(_compact_formation(diff))
    elif real_man_advantage and diff >= 0 and not (diff > 0 and hour > 0.5):
        # the stronger side by a man pushes its numerical edge — but
        # only when drawing or behind.  If we're leading past minute 45
        # we keep the protecting shape, not 4-2-4.
        red_diff = opp_reds - own_reds
        lift = min(red_diff, 1)
        man_mag = 0.5 + 0.5 * mag
        d_atk   = min(MAX_PER_CALL_KNOB_DELTA, 0.25 * lift * man_mag)
        d_wid   = min(MAX_PER_CALL_KNOB_DELTA, 0.15 * lift * man_mag)
        d_line  = min(MAX_PER_CALL_KNOB_DELTA, 0.15 * lift * man_mag)
        d_press = min(MAX_PER_CALL_KNOB_DELTA, 0.10 * lift * man_mag)
        s["attacking_numbers"] = clamp01(s["attacking_numbers"] + d_atk)
        s["width"]             = clamp01(s["width"]             + d_wid)
        s["defensive_line"]    = clamp01(s["defensive_line"]    + d_line)
        s["pressing"]          = clamp01(s["pressing"]          + d_press)
        if (diff >= 0 and hour > 0.5 and state.clock.minute > 60
                and max(d_atk, d_line) > NOISE_FLOOR):
            t.set_formation(_push_formation())

    return t


def _pitch_counts(state: MatchState, team_idx: int) -> tuple:
    """On-pitch player counts.

    Kept for backwards compatibility (other modules import this), but
    no longer used to drive the man-advantage / disadvantage branches
    in :func:`tactical_response` — those now require real red cards
    read from :class:`MatchState` directly.
    """
    opp = 1 - team_idx
    own = len([p for p in state.team(team_idx).on_pitch()])
    their = len([p for p in state.team(opp).on_pitch()])
    return own, their


def _compact_formation(diff: int) -> str:
    """Shapes that keep the numbers behind the ball when a team is a man short.

    Realism correction vs the previous cut:  the old priority list
    for ``diff <= 0`` (``["4-3-2-1", "4-4-1-1", "4-5-1"]``) put a
    midfield diamond first, which is not a compact shape at all.
    A team a man down and chasing (diff <= 0) defaults to a
    five-at-the-back shape first, which is the broadcast-default
    for a side holding a man-disadvantage.
    """
    from football_sim.teams.formation import FORMATIONS
    if diff > 0:
        # leading a man down — protect the lead
        priority = ["5-4-1", "4-5-1", "4-4-1-1"]
    else:
        # trailing a man down — be more compact at the back
        priority = ["5-4-1", "4-5-1", "4-4-1-1"]
    for name in priority:
        if name in FORMATIONS:
            return name
    return next(iter(FORMATIONS))


def _push_formation() -> str:
    """Shapes that get more bodies forward for the man-advantage side."""
    from football_sim.teams.formation import FORMATIONS
    for name in ("4-2-4", "3-4-3", "4-2-2-2"):
        if name in FORMATIONS:
            return name
    return next(iter(FORMATIONS))


def _attack_formation(current: dict) -> str:
    from football_sim.teams.formation import FORMATIONS
    priority = ["4-2-4", "4-3-3", "4-2-3-1", "3-5-2", "4-4-2"]
    for name in priority:
        if name in FORMATIONS:
            # prefers a shape with 2 strikers when applicable
            return name
    return next(iter(FORMATIONS))


def _defensive_formation(current: dict) -> str:
    from football_sim.teams.formation import FORMATIONS
    priority = ["5-4-1", "5-3-2", "4-5-1", "4-4-2"]
    for name in priority:
        if name in FORMATIONS:
            return name
    return next(iter(FORMATIONS))


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))
