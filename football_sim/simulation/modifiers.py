"""Ambient modifiers used across the simulation (shared helpers).

Small, always-applied context corrections: weather penalties, momentum,
pressure, crowd.  Each is kept small so that team quality remains the
dominant signal (Rule 5, sections 19-20).
"""

from __future__ import annotations

from typing import Dict

from football_sim.core.match_state import MatchState


def weather_penalty(state: MatchState, key: str) -> float:
    m = state.weather_modifiers if hasattr(state, "weather_modifiers") else {}
    return float(m.get(key, 0.0))


def momentum_bonus(state: MatchState, team_idx: int) -> float:
    """Small performance bonus from momentum (0..~0.03)."""
    return (state.momentum[team_idx] - 0.45) * 0.05


def home_advantage(state: MatchState, team_idx: int) -> float:
    """Crowd/familiarity edge, measured *above* a neutral venue.

    Home strength 0.55 (the default) gives the home side +0.033 and the
    visitors -0.008, matching the old values.  Scaling from
    ``home_strength - 0.5`` makes a neutral venue (0.5) a true zero-sum
    no-op instead of handing the listed home team a phantom crowd.
    """
    edge = max(0.0, state.home_team.home_strength - 0.5)
    if team_idx == 0:
        return edge * 0.66
    return -edge * 0.165


def crowd_effect_on_momentum(state: MatchState) -> float:
    """Home crowd nudges momentum upward for the home side at loud moments."""
    return state.home_team.home_strength * 0.06


def pressure_modifier(state: MatchState, team_idx: int,
                      stat: str = "composure") -> float:
    """Under pressure, composure matters more (decision quality falls,
    clutch play appears).  Returns a small +/- modifier."""
    p = state.pressure(team_idx)
    return (p - 0.5) * 0.06


def card_weighted_situations(state: MatchState, team_idx: int) -> float:
    """Desperation makes tactical, sloppy challenges more likely."""
    u = state.team_urgency(team_idx)
    return (u - 0.5) * 0.3