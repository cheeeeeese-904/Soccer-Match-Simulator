"""Dribbling subsystem (section 10 of the blueprint).

A dribble is a duel between the carrier's dribbling/ball-control plus
acceleration and the defender's tackling/positioning plus anticipation.
"""

from __future__ import annotations

from football_sim.players.player import Player
from football_sim.simulation.duels import weighted_attr


def dribble_success(player: Player) -> float:
    return weighted_attr(player, ("dribbling", "ball_control", "acceleration"))


def beat_probability(carrier: Player, defender: Player,
                     pressure: float = 0.0) -> float:
    a = dribble_success(carrier)
    d = weighted_attr(defender, ("tackling", "positioning", "anticipation"))
    diff = a - d
    fuzzy = pressure * 10
    p = 1.0 / (1.0 + 2.718281828 ** (-0.15 * (diff - fuzzy + 5)))
    return max(0.03, min(0.95, p))


def tackle_probability(defender: Player, carrier: Player,
                       risk: float = 0.5) -> float:
    """Chance a committed tackle wins the ball cleanly (vs conceding foul)."""
    d = weighted_attr(defender, ("tackling", "decisions", "strength"))
    a = weighted_attr(carrier, ("ball_control", "balance", "dribbling"))
    diff = d - a
    p = 1.0 / (1.0 + 2.718281828 ** (-0.12 * diff))
    p = p * (0.6 + 0.4 * risk)
    return max(0.05, min(0.9, p))