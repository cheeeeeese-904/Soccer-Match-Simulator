"""Defensive shape (section 18 of the blueprint).

Tracks how compact / stretched / high / deep / narrow / wide each team is,
and how that influences offsides, crossing space and transition exposure.
"""

from __future__ import annotations

from football_sim.teams.team import Team


def compactness(team: Team) -> float:
    s = team.tactic.settings
    width = s["width"]
    line = s["defensive_line"]
    # narrow + deep = compact; wide + high = stretched
    return max(0.0, min(1.0, (1 - width) * 0.6 + (1 - line) * 0.4))


def line_height(team: Team) -> float:
    return team.tactic.settings["defensive_line"]


def defensive_block_players(team: Team) -> int:
    """Number of on-pitch players currently in defensive roles."""
    return sum(1 for p in team.on_pitch()
               if p.current_role in ("GK", "CB", "FB", "DM"))


def exposure_to_cross(team: Team) -> float:
    """How much crossing space a side concedes (wide = more exposed)."""
    width = team.tactic.settings["width"]
    fbs = [p for p in team.on_pitch() if p.current_role == "FB"]
    return min(1.0, width + len(fbs) * 0.18)


def offside_risk(team: Team, attacking: bool = True) -> float:
    """How likely the team is to play opponents offside (high line)."""
    if not attacking:
        return team.tactic.settings["defensive_line"] * 0.7
    return team.tactic.settings["risk"] * 0.40