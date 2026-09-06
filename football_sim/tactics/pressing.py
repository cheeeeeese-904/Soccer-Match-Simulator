"""Pressing (section 20 / tactics).

Pressing is what it says: the defending team applies pressure derived from
its pressing intensity, its positioning talent and its *fatigue*.  As legs
go, the press goes.  The overall pressing level of the opponent's build-up
skill then shapes how dangerous that press is.
"""

from __future__ import annotations

from football_sim.teams.team import Team
from football_sim.simulation import pitch
from football_sim.simulation import defending as defmod


def effective_press(sim, defending_idx: int, zone: int) -> float:
    """Pressure 0..1 the defending side applies at ``zone``."""
    def_team: Team = sim.team(defending_idx)
    att_team: Team = sim.team(1 - defending_idx)
    base = defmod.defensive_pressure(def_team, att_team, zone)

    # pressing fades with fatigue of the front pressers
    pressers = [p for p in def_team.on_pitch()
                if p.current_role in ("ST", "W", "AM", "CM", "DM") and p.current_role != "GK"]
    if pressers:
        avg_fat = sum(p.fatigue for p in pressers) / len(pressers)
        base *= (1.0 - avg_fat / 100.0 * 0.35)

    # tactical matchup: press intensity vs opponent build-up resilience
    s = def_team.tactic.settings
    intensity = s["pressing"]
    pos = sim.strength(1 - defending_idx)["possession"]
    resilience = (pos / 100.0)
    matchup = (intensity - 0.5) * 0.15 + (0.5 - resilience) * 0.1
    base += matchup
    return max(0.05, min(0.95, base))