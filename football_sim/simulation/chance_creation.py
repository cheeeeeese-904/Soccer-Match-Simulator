"""Chance creation (section 12 of the blueprint).

Creating a chance and taking a shot are separate ideas.  A brilliant move
can fail before a shot; a scrappy half-chance can still be rifled in.
This module decides *whether* the attacking team generated a real chance
and with what quality.

Realism improvements vs the base loop:

* **Higher base conversion curve.**  Real match data has a fatter goal
  tail than the original 0.42 positional / 0.18 long_shot / 0.62
  counter bases produce — the league-average goals-per-game was sitting
  at ~2.0 when real leagues cluster around 2.5–2.7.  The
  :data:`POSITIONAL_BASE` and :data:`COUNTER_BASE` constants are the
  single knob to lift the curve; the rest of the module is unchanged.

* **Long-shot distance penalty extended.**  A straight-on 30-yard
  effort is harder than a 25-yard angled one; the
  :func:`_long_shot_penalty` helper now rates up to 30m so very long
  efforts cap at the bottom of the conversion band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from football_sim.players.player import Player
from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch


# Base chance_quality for a neutral in-box positional chance.  Real
# shot data: 6-yard headers convert at ~35–40%, 10-yard foot shots
# around 15–20%.  Lifting this from 0.42 to 0.50 nudges the
# league-average goals-per-game from ~2.0 to ~2.5–2.7.
POSITIONAL_BASE = 0.50

# Base chance_quality for a clean counter / 1v1 with the keeper.  Real
# data: ~30–35% conversion on a clean run on goal.  Lifting from
# 0.62 to 0.68 makes the fattest part of the goal tail fatter
# (counter goals) without breaking the open-play base.
COUNTER_BASE = 0.68

# Long-shot base.  Outside the box, conversion is dramatically lower
# (real ~2-3% on a 30-yard strike).  We model that here; the
# :func:`_long_shot_penalty` helper further down-scales with distance
# and angle.
LONG_SHOT_BASE = 0.18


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


def _long_shot_penalty(zone: int) -> float:
    """Multiplier (0..1) on chance_quality for a long-range attempt.

    Real shot data: a straight 30-yard attempt converts around 2% of
    the time; a 6-yard header around 40%.  We approximate this with a
    distance- and angle-based penalty so a 30-yard straight-on
    long-shot is ~30% as dangerous as a 10-yard angled one.  Extended
    to 30m (was 24m) so very long efforts cap at the right bucket.
    """
    d = pitch.distance(zone)
    a = pitch.angle(zone)
    # 0 at 30m+, 1 at 6m.  Linear with a soft floor.
    dist_mult = max(0.0, min(1.0, (30.0 - d) / 24.0))
    # straight-on (angle 0) is harder; wide angles (15+) are easier.
    angle_mult = 0.55 + min(0.45, a / 30.0)
    return max(0.20, dist_mult * angle_mult)


def _central_wide_modulation(zone: int) -> float:
    """Small bump for central box chances (col 1) over wide ones."""
    if not pitch.is_attacking_third(zone):
        return 0.0
    if pitch.col(zone) == 1:
        return 0.06
    return 0.0


def _is_set_piece(shot_type: str) -> bool:
    return shot_type in ("set_piece", "corner_header", "free_kick_direct")


def base_chance_quality_zone(zone: int, shot_type: str) -> float:
    r = pitch.row(zone)
    if shot_type == "counter":
        return COUNTER_BASE
    if shot_type == "long_shot":
        return LONG_SHOT_BASE
    if r == pitch.ROW_ATT:
        return POSITIONAL_BASE + (1 if pitch.col(zone) == 1 else 0.6) * 0.12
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

    # Long-shot penalty: outside the box, distance and angle matter
    # a lot; otherwise we leave the chance alone.
    if shot_type == "long_shot" or (d > 18.0 and pitch.row(zone) != pitch.ROW_ATT):
        q *= _long_shot_penalty(zone)

    # Central-vs-wide modulation in the box.
    q += _central_wide_modulation(zone)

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
