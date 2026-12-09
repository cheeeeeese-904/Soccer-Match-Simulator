"""Transition engine (section 17 of the blueprint).

When possession changes, the *recovering* team evaluates a transition:
how well organized is the opponent after losing the ball?  Counterattacking
teams genuinely differ — they punish turnovers with pace and numbers,
while low blocks prefer to reset.

Realism improvements vs the simple base model:

* :func:`counter_probability` reads ``MatchState.high_line_exposure`` of
  the team that *lost* the ball.  A high line / gegenpressing opponent
  genuinely leaves more space in behind, so the chance of launching a
  counter goes up by up to +12% (the engine adds an additional +10% on
  top, for a realistic ceiling of ~+22%).

* The mid-third and att-third counter bases are lifted
  (``MID_THIRD_COUNTER_BASE``, ``ATT_THIRD_COUNTER_BASE``) so a full
  match produces ~3–4 counter possessions, matching the Premier
  League / Bundesliga average.  The original values produced ~1 per
  match, which was on the low side.

* :func:`counter_quality` is new: it returns a 0..1 score of how clean
  the running-onto-ball opportunity is.  A high-line opponent not only
  increases the chance of a counter, it also makes the counter more
  dangerous — the back line is far from goal and the attacker is
  through on goal with fewer recovery runners nearby.  Quality is a
  function of high-line exposure, the recovering team's transition
  speed, and the zone the ball was won in.
"""

from __future__ import annotations

from football_sim.core.match_state import MatchState
from football_sim.teams.team import Team
from football_sim.simulation import pitch
from football_sim.simulation.duels import weighted_attr


# How much a high line nudges the counter-probability up.  Capped so
# a maximal high-line press never more than doubles its base counter
# risk.
HIGH_LINE_COUNTER_BOOST = 0.12

# How much a high line lifts the *quality* of the counter (0..1 scale).
HIGH_LINE_QUALITY_BOOST = 0.45

# Counter base probability by zone of turnover.  Lifted from the
# original (0.06 mid / 0.11 att) to match the ~3-4 counters per match
# in real leagues.  0.085 mid / 0.14 att yields ~3-4 per match in
# the in-house replay tests.
DEF_THIRD_COUNTER_BASE = 0.04
MID_THIRD_COUNTER_BASE = 0.085
ATT_THIRD_COUNTER_BASE = 0.14

# ---------------------------------------------------------------------------
#  Counterpress window
# ---------------------------------------------------------------------------
# When a team loses the ball there is a short window during which a
# high-intensity press can win it straight back *before* the recovering
# side settles.  That is the "win the ball high" signature of gegenpress /
# pressing teams.  Two hard rules keep it honest:
#
# * it never happens after losing the ball in the presser's own third
#   (the block has retreated — there is no press to win it back), and
# * the regain starts around the halfway line (never a gift in the
#   final third), and it is a *regroup*, not a sprint: ``counter`` is
#   left False, so the presser rebuilds rather than free-running.
#
# It adds no possessions (a would-be opponent build-up becomes the
# presser's own build-up), so the calibration shot/possession gates
# are structurally unaffected.  The rate is deliberately sparing
# (~0.4 per equal-strength match: the winning moment is the *signature*
# of a pressing team, not a per-turnover routine), because every
# win-back replaces a deep opponent build-up and so carries a real
# shot-cost; calibration keeps it just visible.
COUNTERPRESS_BASE = 0.006
COUNTERPRESS_ATT_THIRD_BONUS = 0.003


def counterpress_probability(state: MatchState, presser_idx: int,
                             carrier_idx: int, end_zone: int) -> float:
    """P(the side that just lost the ball wins it straight back).

    ``end_zone`` is the zone the ball was lost in, expressed in the
    presser's (the losing side's) attacking frame.  Zero in the own
    third — the press is only a *counter*press when the block is
    actually up the pitch.
    """
    r = pitch.row(end_zone)
    if r == pitch.ROW_DEF:
        return 0.0
    intensity = 0.5
    ti = getattr(state, "tactical_intensity", None)
    if ti is not None and len(ti) > presser_idx:
        intensity = float(ti[presser_idx])
    p = COUNTERPRESS_BASE * (0.55 + 0.9 * intensity)
    if r == pitch.ROW_ATT:
        # the whole block is in the opponent's half — the immediate
        # press is on and near-goal.
        p += COUNTERPRESS_ATT_THIRD_BONUS
    # a composed, high-quality side keeps the ball through the press;
    # at parity (mean_ability ~0.65-0.70) this scales by ~0.6.
    carrier_q = state.team(carrier_idx).mean_ability() / 100.0
    p *= max(0.35, 1.30 - carrier_q)
    # pressing costs energy: late in a match the immediate press
    # loses bite linearly from 90% to 70% across a full 90 minutes.
    clock = getattr(state, "clock", None)
    minute = clock.minute if clock is not None else 45.0
    frac = min(1.0, minute / 95.0)
    p *= (1.0 - 0.20 * frac)
    return max(0.0, min(0.20, p))


def _read_high_line_exposure(state: MatchState, team: Team, idx: int) -> float:
    """Read high-line exposure from the cached state, falling back to a
    reading from the tactic if the cache hasn't been populated yet."""
    cached = getattr(state, "high_line_exposure", None)
    if cached is not None and len(cached) > idx:
        return float(cached[idx])
    # fall back to a direct tactic read
    s = team.tactic.settings
    line = s.get("line_height", s.get("defensive_line", 0.5))
    pressing = s.get("pressing", 0.5)
    return max(0.0, min(1.0, line * 0.85 + pressing * 0.15))


def counter_probability(state: MatchState, recovering: Team,
                        losing: Team, zone: int) -> float:
    """P(winning team launches a counter from this turnover).

    The base probability is driven by the recovering team's counter
    tendency, tempo, attacker speed, and the losing team's organisation.
    A high defensive line on the losing side adds up to
    :data:`HIGH_LINE_COUNTER_BOOST` on top.
    """
    r = pitch.row(zone)
    s = recovering.tactic.settings
    sl = losing.tactic.settings
    counter_tendency = s["counter_tendency"]
    tempo = s["tempo"]

    # attacker speed vs opponent line
    attackers = [p for p in recovering.on_pitch() if p.current_role in ("W", "ST", "AM")]
    speed = sum(weighted_attr(p, ("pace", "acceleration")) for p in attackers) / \
        max(1, len(attackers)) if attackers else 55.0

    # opponents organisation: high line + stretched → vulnerable;
    # low block / defensive balance → hard to counter
    opp_line = sl["defensive_line"]
    opp_risk = sl["risk"]
    organisation = 1.0
    organisation -= opp_line * 0.35   # high line = space in behind
    organisation += (1 - sl["pressing"]) * 0.15  # pressed teams have shape

    if r >= pitch.ROW_ATT:           # won ball near the opponent's goal
        base = ATT_THIRD_COUNTER_BASE
    elif r == pitch.ROW_MID:
        base = MID_THIRD_COUNTER_BASE
    else:
        base = DEF_THIRD_COUNTER_BASE

    p = base + (counter_tendency - 0.5) * 0.35 + (speed - 60) / 100.0 * 0.3 \
        + (tempo - 0.5) * 0.15 + (0.5 - organisation) * 0.2 \
        + (0.5 - opp_risk) * 0.1

    # High-line exposure of the team that lost the ball — they have
    # less time to recover, so a counter is more likely to actually
    # launch before the defence resets.
    losing_idx = 1 if state.home_team is losing else 0
    p += _read_high_line_exposure(state, losing, losing_idx) * HIGH_LINE_COUNTER_BOOST
    return max(0.05, min(0.85, p))


def counter_quality(state: MatchState, recovering: Team,
                    losing: Team, zone: int) -> float:
    """0..1 score of how clean the resulting counter chance is.

    Used by the possession / shooting code to decide whether a
    transition becomes a clear run on goal, a half-chance, or just a
    recycling possession.  High-line exposure of the *losing* team is
    the dominant factor (more space in behind = cleaner chance);
    recovering team pace / transition talent also lifts it.
    """
    # need the losing side's index to read the cache correctly
    losing_idx = 1 if state.home_team is losing else 0
    exposure = _read_high_line_exposure(state, losing, losing_idx)

    attackers = [p for p in recovering.on_pitch() if p.current_role in ("W", "ST", "AM")]
    if attackers:
        speed = sum(weighted_attr(p, ("pace", "acceleration"))
                    for p in attackers) / len(attackers)
    else:
        speed = 55.0

    # counter_tendency is the recovering team's willingness to
    # actually commit numbers forward; high values mean better
    # support runs.
    support = recovering.tactic.settings.get("counter_tendency", 0.35)

    # zone matters: winning the ball in the middle third produces the
    # cleanest counters (enough space both sides of the halfway line).
    r = pitch.row(zone)
    if r == pitch.ROW_MID:
        zone_q = 0.65
    elif r >= pitch.ROW_ATT:
        zone_q = 0.50
    else:
        zone_q = 0.30

    q = (zone_q * 0.45
         + exposure * HIGH_LINE_QUALITY_BOOST
         + (speed - 55) / 100.0 * 0.25
         + (support - 0.35) * 0.20)
    return max(0.0, min(1.0, q))


def transition_start_zone(zone: int, recovered_in_att: bool) -> int:
    """Where the counter begins, given where the ball was won."""
    if recovered_in_att:
        return pitch.zone(pitch.ROW_ATT, 1 if pitch.col(zone) != 1 else 1)
    return pitch.zone(pitch.ROW_MID, pitch.col(zone))
