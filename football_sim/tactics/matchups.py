"""Tactical matchups (section 6 of the blueprint).

Styles interact differently: a gegenpress beats a team that can't resist
pressure; a low block frustrates a possession side; a counter attack
punishes a suicidal high line.  Match-up effects are computed once per
phase and turn into small modifiers used throughout the phase.
"""

from __future__ import annotations

from typing import Dict

from football_sim.teams.tactics import Tactic
from football_sim.teams.team_strength import strengths


def press_vs_buildup(pressing_tact: Tactic, pressed_tact: Tactic,
                     pressed_possession_strength: float) -> float:
    """Extra pressure applied by a pressing side against a side that
    struggles to build.  Returns a delta (negative = press disrupts)."""
    press = pressing_tact["pressing"]
    resilience = pressed_possession_strength / 100.0
    return (press - 0.5) * 0.12 + (0.5 - resilience) * 0.10


def low_block_vs_penetration(block_tact: Tactic, attack_tact: Tactic) -> float:
    """Blocks reduce the attacking side's chance quality."""
    block = block_tact["defensive_line"]
    directness = attack_tact["passing_length"]
    if block < 0.4:
        # deep block absorbs possession play better
        return -0.06 + (1 - directness) * 0.06
    return 0.02


def counter_vs_high_line(counter_tact: Tactic, line_tact: Tactic) -> float:
    line = line_tact["defensive_line"]
    counter_tend = counter_tact["counter_tendency"]
    return (line - 0.5) * counter_tend * 0.16


def transition_speed_factor(tact, opp_shape_compactness: float) -> float:
    return tact["tempo"] * (1.15 - opp_shape_compactness * 0.5)


def matchup(home: Tactic, away: Tactic, home_team, away_team) -> Dict[str, float]:
    """Return per-team match-up deltas used to nudge the phase's actions."""
    hs = strengths(home_team)
    as_ = strengths(away_team)

    home_press = press_vs_buildup(home, away, as_["possession"])
    away_press = press_vs_buildup(away, home, hs["possession"])

    home_block = low_block_vs_penetration(home, away)
    away_block = low_block_vs_penetration(away, home)

    home_counter = counter_vs_high_line(home, away)
    away_counter = counter_vs_high_line(away, home)

    return {
        "home": {
            "pressure_boost": -(home_press) * 0.5 + away_press * 0.0,
            "chance_quality": home_block + away_counter,
            "turnover_boost": (away_press - home_press) * 0.4,
            "transition_speed": 1.0,
        },
        "away": {
            "pressure_boost": -(away_press) * 0.5 + home_press * 0.0,
            "chance_quality": away_block + home_counter,
            "turnover_boost": (home_press - away_press) * 0.4,
            "transition_speed": 1.0,
        },
    }