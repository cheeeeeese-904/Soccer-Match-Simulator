"""Stoppage time (section 41 of the blueprint).

Added minutes are computed from what actually happened: substitutions,
injuries, goals, VAR checks, cards and delays.  Those minutes are then
simulated as real play, not a flat random bonus.
"""

from __future__ import annotations

from typing import Dict

from football_sim.core.match_state import MatchState
from football_sim.core.rng import RandomStream

# typical contribution (in minutes) of each stoppage trigger
TRIGGER_WEIGHT = {
    "goal": 0.55,
    "sub": 0.55,
    "injury_time": 0.6,
    "var": 0.8,
    "card": 0.35,
    "delay": 0.4,
    "celebrate": 0.5,
}


def compute_stoppage(state: MatchState, rng: RandomStream) -> float:
    """Added minutes for the current period, plus natural noise."""
    minutes = 0.0
    for cat, w in TRIGGER_WEIGHT.items():
        count = state.stoppage_triggers.get(cat, 0.0)
        minutes += count * w
    base = 0.8 + rng.uniform(0, 1.6)
    estimate = minutes + base
    estimate += rng.gauss(0.0, 0.3)
    # Second half: guarantee at least a small stoppage window so late
    # one-goal games have a realistic chance of drama, while still scaling
    # up with events (goals, subs, VAR, cards, injuries).
    if state.clock.phase in ("2H", "2H+", "ET2", "ET2+"):
        floor = 2.0 if minutes >= 0.8 else 1.5
        estimate = max(floor, estimate)
        return max(2.0, min(7.0, estimate))
    return max(0.0, min(6.0, estimate))


def reset_triggers(state: MatchState) -> None:
    state.stoppage_triggers = {}