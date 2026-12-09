"""Player duels (section 11 of the blueprint).

One-v-one contests resolved by comparing *relevant attributes* of two
concrete players.  This is what makes individuals matter: a pacy winger
vs a slow defender is judged on pace + dribbling against tackling +
positioning, not on team ratings.
"""

from __future__ import annotations

import math
from typing import Optional

from football_sim.players.player import Player
from football_sim.core.rng import RandomStream

# logistic scale: how quickly a difference of points swings probability
_K = 0.14


def duel_prob(att_stat: float, def_stat: float,
              adv: float = 0.0, wrinkle: Optional[float] = None) -> float:
    """P(attacker wins).  wrinkle = extra random noise (0..1)."""
    diff = att_stat - def_stat + adv
    p = 1.0 / (1.0 + math.exp(-_K * diff))
    if wrinkle is not None:
        p = p * 0.8 + wrinkle * 0.2
    return max(0.02, min(0.98, p))


def resolve_duel(rng: RandomStream, attacker: Player, defender: Player,
                 att_attr: str, def_attr: str,
                 adv: float = 0.0, context: str = "") -> bool:
    """True if the attacker wins the duel."""
    a = attacker.effective_attr(att_attr)
    d = defender.effective_attr(def_attr)
    p = duel_prob(a, d, adv)
    return rng.chance(p, context=f"duel:{att_attr}v{def_attr}")


def weighted_attr(player: Player, attrs) -> float:
    vals = [player.effective_attr(a) for a in attrs]
    return sum(vals) / len(vals) if vals else 0.0