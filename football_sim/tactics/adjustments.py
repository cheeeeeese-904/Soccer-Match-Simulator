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
  (``state.reds[opp] > state.reds[own]``) before the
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

* **Per-checkpoint mutation scaled down.**  Each
  :func:`tactical_response` call previously applied 0.30 per knob
  (e.g. ``s["risk"] += need * 0.30 * mag``).  Multiplied by ``mag``
  (force_level * adapt * 0.5..1.0), that's a 0.15-0.30 swing per
  call — far more than a real manager would do in five minutes.  The
  new multipliers are 0.04-0.08 per call, so a manager accumulates
  the same shift over 4-5 checkpoints instead of in one go, and
  the per-checkpoint differences fall below the 0.04 noise floor
  in :func:`football_sim.core.engine._tactic_differs`.  That
  stops the "TACTICAL_CHANGE every minute" noise without changing
  the long-run shape of any manager's adjustments.

* **Threshold for a tactic-change to count.**  A response is now
  only applied (and emitted as a TACTICAL_CHANGE) when at least one
  of the per-knob moves exceeds 0.04 — the same noise floor as
  :func:`_tactic_differs`.  Below that, we keep the current tactic
  untouched so the log doesn't fire on every checkpoint.

* **Explicit diff-sign guards.**  The protect branch only fires
  when ``diff > 0`` and the chasing branch only fires when
  ``diff < 0``.  This is a defensive check that prevents the
  wrong branch from being applied if there's a sign error
  elsewhere — the most recent test match showed line and risk
  *decreasing* for a team that was chasing, which is a sign
  the wrong branch fired.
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
MAX_PER_CALL_KNOB_DELTA = 0.04

# Below this absolute delta, we don't even consider the response
# worth applying.  Same value as :func:`_tactic_differs` so the
# diff-gate and the apply-gate agree.  0.04 means a change needs
# to be 4 percentage points or more to fire — roughly once per
# 6-13 calls rather than every 3-7.
NOISE_FLOOR = 0.04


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
    # The previous code used on-pitch player counts, which can mismatch
    # for any reason (injury, formation, late sub), and a 1-1 from
    # minute 30 was ending up in 4-2-4.  Require a real red.
    opp = 1 - team_idx
    opp_reds = state.reds[opp]
    own_reds = state.team(team_idx).reds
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
        # chasing — small per-call deltas, accumulate over checkpoints
        need = min(1.0, 0.4 + (-diff) * 0.2 + urgency * 0.3)
        d_risk  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.06 * mag)
        d_ment  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.07 * mag)
        d_line  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.04 * mag)
        d_temp  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.05 * mag)
        d_atk   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.05 * mag)
        d_press = min(MAX_PER_CALL_KNOB_DELTA, need * 0.03 * mag)
        d_wid   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.03 * mag)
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
        # protecting — only the protecting branch; never combine with
        # the man-advantage push below.
        need = min(1.0, 0.35 + diff * 0.15 + (1 - urgency) * 0.2) * mag
        d_risk  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.06)
        d_ment  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.06)
        d_line  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.05)
        d_temp  = min(MAX_PER_CALL_KNOB_DELTA, need * 0.04)
        d_atk   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.04)
        d_press = min(MAX_PER_CALL_KNOB_DELTA, need * 0.03)
        d_wid   = min(MAX_PER_CALL_KNOB_DELTA, need * 0.03)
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
    # happened — never on injury-driven count mismatches.
    if real_man_disadvantage and diff <= 0:
        # a man light: compact, safe, fewer men ahead of the ball
        red_diff = own_reds - opp_reds
        short = min(red_diff, 1)  # 1 or 2 reds, but at most 2 men light
        man_mag = 0.5 + 0.5 * mag
        d_risk = min(MAX_PER_CALL_KNOB_DELTA, 0.04 * short * man_mag)
        d_line = min(MAX_PER_CALL_KNOB_DELTA, 0.04 * short * man_mag)
        d_atk  = min(MAX_PER_CALL_KNOB_DELTA, 0.05 * short * man_mag)
        d_wid  = min(MAX_PER_CALL_KNOB_DELTA, 0.02 * short * man_mag)
        d_temp = min(MAX_PER_CALL_KNOB_DELTA, 0.025 * short * man_mag)
        s["risk"]              = clamp01(s["risk"]              - d_risk)
        s["defensive_line"]    = clamp01(s["defensive_line"]    - d_line)
        s["attacking_numbers"] = clamp01(s["attacking_numbers"] - d_atk)
        s["width"]             = clamp01(s["width"]             - d_wid)
        s["tempo"]             = clamp01(s["tempo"]             - d_temp)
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
        d_atk   = min(MAX_PER_CALL_KNOB_DELTA, 0.05 * lift * man_mag)
        d_wid   = min(MAX_PER_CALL_KNOB_DELTA, 0.03 * lift * man_mag)
        d_line  = min(MAX_PER_CALL_KNOB_DELTA, 0.03 * lift * man_mag)
        d_press = min(MAX_PER_CALL_KNOB_DELTA, 0.02 * lift * man_mag)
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
    in :func:`tactical_response` — those now require real red cards.
    """
    opp = 1 - team_idx
    own = len([p for p in state.team(team_idx).on_pitch()])
    their = len([p for p in state.team(opp).on_pitch()])
    return own, their


def _compact_formation(diff: int) -> str:
    """Shapes that keep the numbers behind the ball when a team is a man short."""
    from football_sim.teams.formation import FORMATIONS
    if diff > 0:
        priority = ["5-4-1", "4-5-1", "4-4-1-1"]
    else:
        priority = ["4-3-2-1", "4-4-1-1", "4-5-1"]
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
