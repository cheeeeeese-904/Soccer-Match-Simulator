"""xG engine (section 13 of the blueprint).

Expected goals is computed for every shot from its physical (distance,
angle) and situational (body part, assist, pressure, defenders, shot type)
characteristics, plus the striker's finishing ability.  Match xG is simply
the sum of shot xG — it is never generated independently afterwards.
"""

from __future__ import annotations

from football_sim.players.player import Player
from football_sim.simulation.chance_creation import Chance

# central, 0-degree base xG by distance (metres)
_DIST_PROB = [
    (4, 0.58), (6, 0.48), (8, 0.39), (10, 0.32), (12, 0.26), (14, 0.20),
    (16, 0.16), (18, 0.12), (20, 0.090), (22, 0.066), (25, 0.046),
    (28, 0.032), (32, 0.022), (36, 0.014), (40, 0.008),
]


def _base_distance_xg(distance: float) -> float:
    if distance <= _DIST_PROB[0][0]:
        return _DIST_PROB[0][1]
    for i in range(len(_DIST_PROB) - 1):
        d0, p0 = _DIST_PROB[i]
        d1, p1 = _DIST_PROB[i + 1]
        if d0 <= distance <= d1:
            t = (distance - d0) / (d1 - d0) if d1 > d0 else 0.0
            return p0 + (p1 - p0) * t
    return _DIST_PROB[-1][1]


_TYPE_MULT = {
    "positional": 1.0, "counter": 1.06, "through_ball": 1.05,
    "cross": 1.0, "individual": 1.08, "long_shot": 0.82,
    "set_piece": 1.0, "penalty": 1.0,
}

_ASSIST_MULT = {
    "none": 0.92, "through_ball": 1.02, "cross": 0.96,
    "cutback": 1.10, "pass": 0.98, "dribble": 1.10,
    "rebound": 1.12, "set_piece": 1.0,
}


def compute_xg(chance: Chance, finisher: Player = None) -> float:
    import math
    ang_rad = math.radians(chance.angle)
    base = _base_distance_xg(chance.distance)
    # angle: headed centrally is slightly worse from distance
    ang_factor = 0.62 + 0.38 * math.cos(ang_rad)
    xg = base * ang_factor

    xg *= _TYPE_MULT.get(chance.shot_type, 1.0)
    xg *= _ASSIST_MULT.get(chance.assist_type, 1.0)
    if chance.body_part == "head":
        xg *= 0.92

    xg *= (1.0 - chance.pressure * 0.30)
    xg *= (1.0 - min(chance.defenders_close, 4) * 0.05)
    xg *= (1.0 - chance.off_balance * 0.45)

    if finisher is not None:
        fin = finisher.effective_attr("finishing")
        comp = finisher.effective_attr("composure")
        fmod = 0.88 + (fin - 60) / 100.0 * 0.28 + (comp - 60) / 100.0 * 0.08
        xg *= fmod

    xg += 0.005  # even the poorest shot carries a sliver of hope
    xg *= 0.62   # global calibration so match xG ≈ 2.5-3.0 league-wide
    return max(0.0, min(0.95, xg))


def penalty_xg() -> float:
    return 0.76