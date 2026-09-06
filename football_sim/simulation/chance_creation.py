"""Chance creation (section 12 of the blueprint).

Creating a chance and taking a shot are separate ideas.  A brilliant move
can fail before a shot; a scrappy half-chance can still be rifled in.
This module decides *whether* the attacking team generated a real chance
and with what quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from football_sim.players.player import Player
from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch


@dataclass
class Chance:
    taker: Optional[Player] = None
    zone: int = pitch.zone(pitch.ROW_MID, 1)
    distance: float = 18.0
    angle: float = 8.0
    body_part: str = "foot"
    shot_type: str = "positional"     # positional/counter/through_ball/cross/
                                      # individual/long_shot/set_piece/penalty
    assist_type: str = "none"
    pressure: float = 0.3             # 0..1
    defenders_close: int = 0
    off_balance: float = 0.0          # 0..1 (worse when >=)
    chance_quality: float = 0.5       # 0..1 likelihood a proper shot is produced

    def describe(self) -> str:
        return (f"{self.shot_type}/{self.assist_type} "
                f"d={self.distance:.0f}m a={self.angle:.0f}° "
                f"press={self.pressure:.0%}")


def base_chance_quality_zone(zone: int, shot_type: str) -> float:
    r = pitch.row(zone)
    if shot_type == "counter":
        return 0.62
    if shot_type == "long_shot":
        return 0.18
    if r == pitch.ROW_ATT:
        return 0.42 + (1 if pitch.col(zone) == 1 else 0.6) * 0.12
    return 0.10  # hopeless angles are basically recycles


def build_chance(state: MatchState, team_idx: int, att_team, zone: int,
                 shot_type: str, assist_type: str, taker: Player,
                 pressure: float, defenders_close: int,
                 counter: bool = False) -> Chance:
    d = pitch.distance(zone)
    a = pitch.angle(zone)
    body = "head" if shot_type == "cross" and pitch.col(zone) != 1 else "foot"

    off = 0.0
    if shot_type == "counter":
        off = max(0.0, pressure - 0.5) * 0.3

    q = base_chance_quality_zone(zone, shot_type)
    q += (taker.attr("positioning") - 60) / 100.0 * 0.20
    q -= pressure * 0.12
    q -= min(defenders_close, 4) * 0.025
    q *= (1 - off * 0.6)
    q = max(0.05, min(0.98, q))

    return Chance(taker=taker, zone=zone, distance=d, angle=a,
                  body_part=body, shot_type=shot_type, assist_type=assist_type,
                  pressure=pressure, defenders_close=defenders_close,
                  off_balance=off, chance_quality=q)


def chance_goes_to_shot(state: MatchState, chance: Chance) -> bool:
    """Convert a created chance into an actual shot attempt (timing +
    decision). Compose with ``taker`` composure/decisions vs pressure."""
    p = chance.chance_quality
    if chance.taker is not None:
        dec = chance.taker.effective_attr("decisions")
        comp = chance.taker.effective_attr("composure")
        p += (dec - 60) / 100.0 * 0.12 + (comp - 60) / 100.0 * 0.08
    p -= chance.pressure * 0.05
    if chance.shot_type == "long_shot":
        threshold = 0.15
    elif chance.shot_type == "counter":
        threshold = 0.45   # defenders recover: counters fizzle more often than not
    else:
        threshold = 0.30
    return max(0.02, min(0.98, p)) >= threshold