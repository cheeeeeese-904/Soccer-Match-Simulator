"""Transition engine (section 17 of the blueprint).

When possession changes, the *recovering* team evaluates a transition:
how well organized is the opponent after losing the ball?  Counterattacking
teams genuinely differ — they punish turnovers with pace and numbers,
while low blocks prefer to reset.
"""

from __future__ import annotations

from football_sim.core.match_state import MatchState
from football_sim.teams.team import Team
from football_sim.simulation import pitch
from football_sim.simulation.duels import weighted_attr


def counter_probability(state: MatchState, recovering: Team,
                        losing: Team, zone: int) -> float:
    """P(winning team launches a counter from this turnover)."""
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
        base = 0.11
    elif r == pitch.ROW_MID:
        base = 0.06
    else:
        base = 0.04

    p = base + (counter_tendency - 0.5) * 0.35 + (speed - 60) / 100.0 * 0.3 \
        + (tempo - 0.5) * 0.15 + (0.5 - organisation) * 0.2 \
        + (0.5 - opp_risk) * 0.1
    return max(0.05, min(0.85, p))


def transition_start_zone(zone: int, recovered_in_att: bool) -> int:
    """Where the counter begins, given where the ball was won."""
    if recovered_in_att:
        return pitch.zone(pitch.ROW_ATT, 1 if pitch.col(zone) != 1 else 1)
    return pitch.zone(pitch.ROW_MID, pitch.col(zone))