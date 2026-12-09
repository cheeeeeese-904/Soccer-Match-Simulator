"""Build-up / restart mapping (section 20 / tactics.buildup).

Where a possession starts after each restart depends on the team's build-up
character.  Possession sides play short from the goalkeeper; direct or
counter sides hit long balls up to the target man; wing teams go wide.
"""

from __future__ import annotations

from football_sim.teams.tactics import Tactic
from football_sim.simulation import pitch
from football_sim.core.rng import RandomStream


def start_zone_for_restart(rng: RandomStream, tactic: Tactic,
                           restart: str) -> int:
    """Map a restart label to a starting zone for the possession team."""
    s = tactic.settings
    style = s["style"]

    if restart in ("goal_kick", "free_kick_own", "kickoff"):
        # own build-up from the back
        if style in ("possession", "central_play", "gegenpress"):
            # short, wide first pass
            return pitch.zone(pitch.ROW_DEF, 0 if rng.rand() < 0.5 else 2)
        if style in ("direct", "long_ball") and rng.chance(0.65, "long_goal_kick"):
            return pitch.zone(pitch.ROW_MID, 1)
        if style in ("wing_play",):
            return pitch.zone(pitch.ROW_DEF, 0 if rng.rand() < 0.5 else 2)
        return pitch.zone(pitch.ROW_DEF, 1)

    if restart == "goal_kick_received":
        # restart after a keeper claim — usually mid, but varied
        return pitch.zone(pitch.ROW_MID, rng.weighted([0, 1, 2], [0.3, 0.4, 0.3], "gk_received_zone"))

    if restart == "throw_in":
        return pitch.zone(pitch.ROW_MID, 0 if rng.rand() < 0.5 else 2)

    if restart == "free_kick_mid":
        return pitch.zone(pitch.ROW_MID, rng.weighted([0, 1, 2], [0.2, 0.6, 0.2], "fk_mid_zone"))

    if restart == "turnover":
        # turn-overs are the most common restarts; vary them across the pitch
        row = rng.weighted([pitch.ROW_DEF, pitch.ROW_MID, pitch.ROW_ATT], [0.2, 0.6, 0.2], "turnover_row")
        col = rng.weighted([0, 1, 2], [0.3, 0.4, 0.3], "turnover_col")
        return pitch.zone(row, col)

    # generic fallback: varies across the middle third
    return pitch.zone(pitch.ROW_MID, rng.weighted([0, 1, 2], [0.3, 0.4, 0.3], "fallback_zone"))