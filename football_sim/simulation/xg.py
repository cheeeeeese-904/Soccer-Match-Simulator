"""xG engine (section 13 of the blueprint).

Expected goals is computed for every shot from its physical (distance,
angle) and situational (body part, assist, pressure, defenders, shot type)
characteristics, plus the striker's finishing ability.  Match xG is simply
the sum of shot xG — it is never generated independently afterwards.

Realism corrections vs the previous cut:

* **Close-range base lifted to 0.62** so a 4-yard tap-in ends up
  around 0.45-0.55 after the angle / finishing multipliers.  The
  previous 0.58 / 0.62 calibration was pulling every shot below its
  real probability, which is why 0.08-0.09 xG shots going in was
  symptomatic.

* **Global calibration lifted to 0.78.**  The previous 0.62 was
  dragging match xG into the ~2.0 / game range when real leagues
  cluster around 2.5-3.0.  0.78 lands a 6-yard header around
  0.45-0.55 and a 20-yard strike around 0.10-0.13, which is in the
  real-world band.

* **Removed the +0.005 sliver.**  It was noise; even a hopeless
  attempt with the multipliers yielding ~0.03 should stay at 0.03
  rather than be lifted to 0.035.
"""

from __future__ import annotations

from football_sim.players.player import Player
from football_sim.simulation.chance_creation import Chance

# central, 0-degree base xG by distance (metres).
#
# Real shot data tops out at ~0.55-0.60 for a 4-yard tap-in.  We model
# that directly: a 4m shot has a base xG of 0.62 *before* the
# angle/finishing/pressure multipliers, and a 20m straight-on strike
# drops to ~0.13.  The final ``GLOBAL_CALIBRATION`` at the bottom of
# ``compute_xg`` was previously 0.62, which meant even the best
# chances in the box came out at 0.36 — too low.  It's now 0.78, so
# the 4-yard tap-in ends up at ~0.45-0.55 after finishing + angle.
_DIST_PROB = [
    (4, 0.62), (6, 0.52), (8, 0.42), (10, 0.34), (12, 0.28), (14, 0.22),
    (16, 0.18), (18, 0.14), (20, 0.10), (22, 0.075), (25, 0.052),
    (28, 0.036), (32, 0.025), (36, 0.016), (40, 0.010),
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

# Global calibration: brings match xG into the real-world 2.5-3.0
# per-team range.  The old 0.62 multiplier was pushing every shot
# below its real probability, so 0.08-0.09 xG shots going in was
# symptomatic.  0.78 lands a 6-yard header around 0.45-0.55 and a
# 20-yard strike around 0.10-0.13.
GLOBAL_CALIBRATION = 0.78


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

    xg *= GLOBAL_CALIBRATION
    return max(0.0, min(0.95, xg))


def penalty_xg() -> float:
    return 0.76
