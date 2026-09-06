"""Referee engine (section 23 of the blueprint).

Referees have personalities: strictness, card tendency, penalty tendency,
advantage tendency.  Cards and penalties come from *situations* — tackle
severity, aggression, desperation, pressing — filtered through the referee
— never from team averages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from football_sim.players.player import Player
from football_sim.core.rng import RandomStream


@dataclass
class Referee:
    name: str = "Referee"
    strictness: float = 0.5        # willingness to whistle
    card_tendency: float = 0.5     # willingness to book
    penalty_tendency: float = 0.5  # willingness to point to the spot
    advantage_tendency: float = 0.5
    fouls_called: int = 0
    yellows: int = 0
    reds: int = 0

    @staticmethod
    def sample(rng: RandomStream, names) -> Optional["Referee"]:
        n = rng.choice(names) if names else "Referee"
        return Referee(
            name=n,
            strictness=clamp01(rng.gauss(0.5, 0.14)),
            card_tendency=clamp01(rng.gauss(0.5, 0.16)),
            penalty_tendency=clamp01(rng.gauss(0.5, 0.12)),
            advantage_tendency=clamp01(rng.gauss(0.5, 0.15)),
        )

    # ------------------------------------------------------------------
    def foul_call(self, rng: RandomStream, severity: float,
                  in_attacking_third: bool = False,
                  team_fouls: int = 0) -> bool:
        """P(foul is actually given) from the severity 0..1 of a challenge."""
        p = 0.30 + severity * 0.45
        p *= 0.6 + 0.8 * self.strictness
        if in_attacking_third:
            p *= 0.9   # refs let stuff go in the box, slightly
        if team_fouls > 24:
            # ref "lets it flow" once a team is drawing blood constantly;
            # this keeps abuse / mismatch blowouts off UFO territory
            p *= max(0.40, 1.0 - (team_fouls - 24) * 0.06)
        return rng.chance(p, "foul_call")

    def sanction(self, rng: RandomStream, severity: float,
                 deliberate: bool = False, desperation: float = 0.0,
                 booked: bool = False) -> str:
        """'none' / 'yellow' / 'red'."""
        if booked:
            # a booked player gets managed with a warning; only a clearly
            # cynical challenge earns a second booking
            if severity >= 0.80 and rng.chance(0.18 + self.strictness * 0.10,
                                               "second_yellow"):
                return "red"
            return "none"
        if severity >= 0.75 and rng.chance(0.04 + severity * 0.02,
                                           "red_chance"):
            # rare straight reds
            return "red"
        p_yellow = 0.03 + severity * 0.60 * (0.5 + self.card_tendency)
        p_yellow += desperation * 0.10
        p_yellow += (0.10 if deliberate else 0.0)
        if rng.chance(p_yellow, "yellow"):
            return "yellow"
        return "none"

    def penalty_bias(self, rng: RandomStream) -> bool:
        return rng.chance(0.25 + self.penalty_tendency * 0.5, "pen_bias")

    def advantage(self, rng: RandomStream) -> bool:
        return rng.chance(self.advantage_tendency, "advantage")


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


# severity of a challenge from the tackler's aggression vs technique
def tackle_severity(rng: RandomStream, tackler: Player, risk_factor: float = 0.5) -> float:
    agg = tackler.effective_attr("aggression")
    dec = tackler.effective_attr("decisions")
    sev = max(0.0, min(1.0, (agg - dec) / 100.0 * 1.6 + 0.25))
    sev += risk_factor * 0.2
    sev += rng.gauss(0.0, 0.1)
    return max(0.0, min(1.0, sev))