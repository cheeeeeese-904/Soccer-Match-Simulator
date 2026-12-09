"""Goalkeeper engine (section 15 of the blueprint).

Keeper quality is contextual — a keeper facing eight terrible shots is not
the same as one facing eight dangerous shots.  The engine uses the shot's
xG plus the keeper's actual shot-stopping attributes.
"""

from __future__ import annotations

from football_sim.players.player import Player
from football_sim.simulation.chance_creation import Chance


def keeper_strength(keeper: Player) -> float:
    """0..100 composite for shot-stopping."""
    ks = (keeper.effective_attr("gk_reflexes") * 0.4
          + keeper.effective_attr("gk_positioning") * 0.3
          + keeper.effective_attr("gk_handling") * 0.2
          + keeper.effective_attr("anticipation") * 0.1)
    return ks


def conversion_after_goalkeeper(xg: float, keeper: Player, sim=None) -> float:
    """P(goal) once the keeper is involved given an *on-frame* shot of ``xg``.

    ``xg`` here is the conditional-on-frame xG (see shooting.resolve_shot),
    so a 0.95 conversion for a high-xG opportunity is legitimate.  The
    keeper's shot-stopping shifts the natural conversion around it: a top
    keeper (90) drums it toward 0.80, a weak one (40) lets it run to ~1.0.
    """
    ks = keeper_strength(keeper)
    keeper_mod = 1.22 - 0.25 * (ks / 100.0)
    p = xg * keeper_mod
    return max(0.0, min(0.96, p))


def save_probability(xg: float, keeper: Player) -> float:
    p_goal = conversion_after_goalkeeper(xg, keeper)
    return max(0.0, min(0.97, 1.0 - p_goal))