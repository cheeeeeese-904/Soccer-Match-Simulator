"""Passing subsystem (section 10 of the blueprint).

A pass is resolved against concrete attributes: passer short/long passing
and vision vs the defender's press, plus weather and tactic.  Zone
selection is tactical (build-up vs direct) rather than random.
"""

from __future__ import annotations

from typing import List, Tuple

from football_sim.players.player import Player
from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch


def pass_success_probability(passer: Player, pressure: float,
                             pass_type: str = "short",
                             team_tempo: float = 0.5,
                             team_passing_length: float = 0.5,
                             weather_pass_penalty: float = 0.0,
                             mo_bonus: float = 0.0,
                             form_bonus: float = 0.0) -> float:
    """Probability a pass reaches its target.

    pressure        0..1 press applied on the passer
    pass_type       short / medium / long / through
    """
    if pass_type == "long":
        tech = 0.45 * passer.effective_attr("long_passing") \
            + 0.35 * passer.effective_attr("vision") \
            + 0.20 * passer.effective_attr("short_passing")
        base = 0.62
    elif pass_type == "through":
        tech = 0.5 * passer.effective_attr("vision") \
            + 0.3 * passer.effective_attr("passing") \
            + 0.2 * passer.effective_attr("ball_control")
        base = 0.48
    else:  # short / medium
        tech = 0.5 * passer.effective_attr("short_passing") \
            + 0.3 * passer.effective_attr("ball_control") \
            + 0.2 * passer.effective_attr("vision")
        base = 0.76

    p = base + (tech - 60) / 100.0 * 0.35
    p += (0.5 - pressure) * 0.25
    p += (team_tempo - 0.5) * 0.04
    p += (0.5 - abs(team_passing_length - (0.3 if pass_type == "short" else 0.7))) * 0.03
    p -= weather_pass_penalty
    p += mo_bonus
    p += form_bonus
    return max(0.08, min(0.97, p))


def choose_target_zone(rng, attacking_team_tactic, zone: int,
                       in_counter: bool = False,
                       holder_is_wide: bool = False) -> int:
    """Pick the next-zone for a pass."""
    s = attacking_team_tactic.settings
    passing_length = s["passing_length"]
    risk = s["risk"]
    directness = s["tempo"] * 0.25 + risk * 0.15 + (0.9 if in_counter else 0.0)

    r = pitch.row(zone)
    c = pitch.col(zone)

    if r >= 2:
        # in the final third: aim at box channels (0,1,2 on row 2)
        if holder_is_wide:
            target_c = 1
        else:
            target_c = pitch.col(zone)
        roll = rng.rand()
        if roll < 0.5:
            return pitch.zone(r, target_c)
        return pitch.zone(r, min(2, target_c + 1))
    if r == 1:
        # middle third: progress if direct, else recycle
        roll = rng.rand()
        prog = directness
        if roll < prog:
            # keep a wide channel open for wing play, else go central
            new_c = c if (holder_is_wide and s["width"] >= 0.55) \
                else (1 if risk > 0.5 else c)
            return pitch.zone(2, new_c)
        if roll < prog + 0.3:
            return pitch.zone(1, c)          # lateral switch
        return pitch.zone(1, 1)              # recycle via centre
    # own third (r == 0)
    roll = rng.rand()
    if roll < 0.75:
        return pitch.zone(1, c if c == 1 else (1 if risk < 0.5 else c))
    return pitch.zone(1, 1)


def passing_length_for(team_tactic, zone: int, rng) -> str:
    s = team_tactic.settings
    if pitch.row(zone) == pitch.ROW_ATT:
        r = rng.rand()
        if r < 0.65:
            return "short"
        return "medium"
    if s["passing_length"] >= 0.75:
        if rng.rand() < 0.6:
            return "long"
        return "medium"
    if s["passing_length"] <= 0.25:
        if rng.rand() < 0.85:
            return "short"
        return "medium"
    r = rng.rand()
    if r < 0.45:
        return "short"
    return "medium"