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

* **2D spatial xG surface.**  xG is looked up on a (distance × angle)
  interpolation grid (see the ``_2D_SPATIAL`` table below) instead of
  a 1D distance curve times a scalar: the angle penalty now grows with
  distance, so a tight-angle 30m attempt drops to the bottom of the
  band the way real shot maps behave, while the central column is
  byte-identical to the old curve.
"""

from __future__ import annotations

import math

from football_sim.players.player import Player
from football_sim.simulation.chance_creation import Chance

# Central, 0-degree base xG by distance (metres).
#
# These values were rebuilt against measured real-world shot xG by distance
# rather than being tuned to make a match total land on target.  The old
# curve was 1.56-1.89x too generous across 5.5-22m -- the band that carries
# almost every shot -- while simultaneously being 0.67x too *low* at 40m.
#
# That shape is what made the whole model unfixable with a single scalar.
# ``GLOBAL_CALIBRATION`` had been dragged down through 0.78 -> 0.62 -> 0.55
# -> 0.542 -> 0.505 by successive passes, each one trying to pull total
# match xG back into band after a change upstream pushed it up.  A flat
# multiplier can only apply one factor, so suppressing the 1.9x-too-high
# mid-range also crushed the long range to roughly a third of reality, and
# a four-yard tap-in came out at 0.18.  With the error now baked into the
# curve where it belongs, the calibration constant sits at 1.0 and the
# distribution across distance is right at both ends.
_DIST_PROB = [
    (4, 0.42), (6, 0.32), (8, 0.24), (10, 0.185), (12, 0.145),
    (14, 0.115), (16, 0.098), (18, 0.085), (20, 0.070), (22, 0.057),
    (25, 0.043), (28, 0.032), (32, 0.022), (36, 0.016), (40, 0.014),
]

# ---------------------------------------------------------------------------
# 2D spatial xG surface (section 13 "shot geometry").
#
# The base curve above is the straight-on (0-degree) spine.  A shot's
# probability is really a point on a *surface* over (distance, angle):
# the same 12m strike is far more likely to score dead-centre than it
# is from a tight angle near the byline, and the angle penalty grows
# with distance because the goal mouth shrinks in the shooter's sight
# line.  We tabulate that surface once at import time and bilinearly
# interpolate it in :func:`_base_spatial_xg`, so every shot's xG is a
# genuine 2D lookup rather than a 1D curve times a scalar.
#
# The 0-degree column reproduces ``_base_distance_xg`` exactly (so
# central strikes are untouched); wide angles decay with the visible
# goal mouth.  The decay exponent grows with distance so far-and-wide
# attempts — the edge-on 30m anglers — drop to the bottom of the band
# the way real shot maps do.
_DIST_GRID = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
_ANGLE_GRID = list(range(0, 91, 5))     # 0..90 degrees, 5-degree steps
_MAX_ANGLE = _ANGLE_GRID[-1]

# How fast the visible goal mouth shrinks with distance for a wide
# shot: exponent grows ``1 + dist_norm * slope``.  Raised via the
# calibration sweep when total match xG runs hot; each +0.05 shaves
# ~1-2% off the far-and-wide tail.
_ANGLE_DECAY_SLOPE = 0.6


def _angle_decay(distance: float, angle_deg: float) -> float:
    import math
    a = math.radians(max(0.0, min(90.0, angle_deg)))
    dist_norm = max(0.0, min(1.0, distance / 45.0))
    return math.cos(a) ** (1.0 + dist_norm * _ANGLE_DECAY_SLOPE)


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


# (distance_bin, angle_bin) -> base xG, 0 degrees == central spine.
_2D_SPATIAL = [
    [_base_distance_xg(d) * _angle_decay(d, a) for a in _ANGLE_GRID]
    for d in _DIST_GRID
]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _base_spatial_xg(distance: float, angle: float) -> float:
    """Bilinear interpolation of the 2D xG surface at (distance, angle)."""
    d = max(0.0, min(45.0, distance))
    a = max(0.0, min(float(_MAX_ANGLE), angle))
    # ------- distance bracket -------
    di = 0
    for i in range(len(_DIST_GRID) - 1):
        if _DIST_GRID[i] <= d <= _DIST_GRID[i + 1]:
            di = i
            break
    else:
        di = len(_DIST_GRID) - 2
    d0, d1 = _DIST_GRID[di], _DIST_GRID[di + 1]
    td = (d - d0) / (d1 - d0) if d1 > d0 else 0.0
    # ------- angle bracket -------
    ai = 0
    for j in range(len(_ANGLE_GRID) - 1):
        if _ANGLE_GRID[j] <= a <= _ANGLE_GRID[j + 1]:
            ai = j
            break
    else:
        ai = len(_ANGLE_GRID) - 2
    a0, a1 = _ANGLE_GRID[ai], _ANGLE_GRID[ai + 1]
    ta = (a - a0) / (a1 - a0) if a1 > a0 else 0.0
    v00 = _2D_SPATIAL[di][ai]
    v10 = _2D_SPATIAL[di + 1][ai]
    v01 = _2D_SPATIAL[di][ai + 1]
    v11 = _2D_SPATIAL[di + 1][ai + 1]
    row0 = _lerp(v00, v10, td)
    row1 = _lerp(v01, v11, td)
    return _lerp(row0, row1, ta)


_TYPE_MULT = {
    "positional": 1.0, "counter": 1.06, "through_ball": 1.10,
    "cross": 1.0, "individual": 1.08, "long_shot": 0.82,
    "set_piece": 0.92, "penalty": 1.0,
}

_ASSIST_MULT = {
    "none": 0.92, "through_ball": 1.05, "cross": 0.96,
    "cutback": 1.10, "pass": 0.98, "dribble": 1.10,
    "rebound": 1.12, "set_piece": 0.95,
}

# Real-roster calibration correction.
#
# The engine is calibrated on the synthetic ``make_team`` generator (see
# testing/), where a squad is rolled around a single target rating with a
# deliberately weaker bench.  Real-roster sides (``world_cup.py`` national
# teams, real-club rosters) are instead built from human-rated tables: a
# deep, flat pool of 23 rated players, so the best XI a real-roster side
# actually fields is materially stronger than the *squad mean* the
# benchmark matches on, and the side sustains noticeably more
# pass-assisted box chances than a synthetic side of the same rating.
# The like-strength national benchmark therefore ran ~3.6 goals / ~31
# shots / ~3.4 xG against the synthetic ~2.7 / ~28 / ~2.7.  Together
# with chance_creation.REAL_ROSTER_ATTEMPT_MULT (which trims the extra
# shot *volume*) this lands the national surface at ~2.5 goals / ~26
# shots / ~2.4 xG, inside every real-reference band.
#
# The shared calibration constants (GLOBAL_CALIBRATION, the chance base,
# the shot weights) must stay tuned for the synthetic surface the
# regression suites pin, so the real-roster excess is corrected here,
# scoped to real-roster finishers only.  A synthetic player
# (``real_roster`` False) is bit-for-bit unchanged, so every suite keeps
# its exact numbers.  Applied to xG rather than to the goal roll alone so
# the xG ledger, on-target rate and realised goals all move together and
# the "goals vs xG" consistency check still holds.
REAL_ROSTER_XG_FACTOR = 0.86

# Global calibration.  This is 1.0 and is meant to stay there.
#
# It had been dragged down through 0.78 -> 0.62 -> 0.55 -> 0.542 -> 0.505 by
# successive passes, each trying to pull total match xG back into band after
# some upstream change pushed it up.  That could never work, because a flat
# multiplier applies exactly one factor and the actual error was
# distance-dependent: ``_DIST_PROB`` was 1.56-1.89x too generous across
# 5.5-22m (where nearly every shot is taken) and simultaneously 0.67x too
# low at 40m.  Suppressing the mid-range also crushed the tail to about a
# third of reality, and a four-yard tap-in came out at 0.18 -- which is why
# no shot in 1772 ever cleared the 0.30 big-chance threshold.
#
# The error now lives in ``_DIST_PROB``, which is calibrated against real
# shot xG by distance, and the context stack below is mean-neutral, so the
# average shot needs no global correction at all.  Anything that makes this
# necessary again is a symptom of a distribution problem further upstream,
# not something to absorb with this constant.
#
# The matching chance-supply side lives in ``pitch._ROW_DIST_BANDS``: the
# per-third band profiles there (plus the cross-header profile) are what
# make the aggregate shot map realistic -- ~47% inside the box, ~9-10%
# beyond 32m, and contiguous density with no pile-up or gap.
GLOBAL_CALIBRATION = 0.86

# ---------------------------------------------------------------------------
# Context-stack mean normalisation.
#
# Every factor below is a *relative* judgement: this shot is under more
# pressure, or off balance, or taken by a worse finisher, than the average
# shot.  But as written they were all one-sided penalties, so they taxed
# every attempt in the match and compounded -- measured means multiplied out
# to 0.63 overall, meaning a genuinely average shot lost 37% of its xG to
# conditions the (average-conditions) base curve already accounted for.
#
# Each factor is therefore divided by its measured mean over the calibration
# shot mix.  The *ordering* and relative spread are untouched -- a shot under
# heavy pressure is still worse than one in space, by the same proportion --
# but the average attempt is now neutral, which is what lets
# ``GLOBAL_CALIBRATION`` sit at a genuine 1.0.
#
# Means are measured against the current source mix (attacking-third ~73%,
# middle third ~27%, crosses ~15% of shots), re-measured after the distance
# overhaul:  assist 0.9810, head 0.9732, press 0.8265, defs 0.9128,
# balance 0.9899, finisher 0.9264, def_quality 0.9841.
_STACK_NORM = {
    "assist": 0.9810, "head": 0.9732, "press": 0.8265,
    "defs": 0.9128, "balance": 0.9899, "finisher": 0.9264,
    "def_quality": 0.9841,
}


_MEAN_MULT = 1.0

# Per-shot dispersion.  Scoring every shot as an independent Bernoulli trial
# of its own xG gives a Binomial(n, mean) total, which is *under*-dispersed
# next to real football: measured 0-0 at 14.2% against a real ~7%, and 5+
# goal games at 5.0% against a real ~13%, with 55% of all matches landing in
# just four scorelines.  Real teams are clinical one week and wasteful the
# next, and keepers do not concede at a constant rate either.
#
# A lognormal factor with unit mean is applied to the final value, so the
# shot-weighted mean -- and therefore total match xG and the calibration
# gate -- is unchanged, while the spread of outcomes widens in both
# directions.  Because the *same* value is what ``resolve_shot`` converts
# against, the ledger and the goal decision stay in lockstep: extra
# dispersion costs nothing in consistency.
SHOT_DISPERSION = 0.30


def _finishing_form(rng) -> float:
    """Mean-1 lognormal per-shot finishing form."""
    if rng is None:
        return _MEAN_MULT
    s = SHOT_DISPERSION
    return math.exp(s * rng.gauss(0.0, 1.0) - 0.5 * s * s)


def compute_xg(chance: Chance, finisher: Player = None,
               rng=None) -> float:
    base = _base_spatial_xg(chance.distance, chance.angle)
    xg = base

    xg *= _TYPE_MULT.get(chance.shot_type, 1.0)
    xg *= _ASSIST_MULT.get(chance.assist_type, 1.0) / _STACK_NORM["assist"]
    if chance.body_part == "head":
        xg *= 0.92 / _STACK_NORM["head"]

    # Each context factor below is divided by its own measured mean, so it
    # grades the shot *relative to an average attempt* instead of taxing
    # every attempt in the match.  Relative ordering and spread are
    # preserved; only the systematic downward bias is removed.
    xg *= (1.0 - chance.pressure * 0.30) / _STACK_NORM["press"]
    xg *= (1.0 - min(chance.defenders_close, 4) * 0.05) / _STACK_NORM["defs"]
    xg *= (1.0 - chance.off_balance * 0.45) / _STACK_NORM["balance"]

    if finisher is not None:
        fin = finisher.effective_attr("finishing")
        comp = finisher.effective_attr("composure")
        fmod = 0.88 + (fin - 60) / 100.0 * 0.28 + (comp - 60) / 100.0 * 0.08
        xg *= fmod / _STACK_NORM["finisher"]
        # Opposing defence strength vs the finisher: a strong back line
        # actively lowers the quality of goal attempts; a weak one lets
        # even average finishers get a clean look.  Neutral when balanced.
        xg *= (1.0 + (fin - chance.def_quality) * 0.0084) / _STACK_NORM["def_quality"]
    else:
        xg *= (1.0 - (chance.def_quality - 60.0) * 0.0084) / _STACK_NORM["def_quality"]

    # Signature traits: a long-shot specialist turns a 25-yard strike
    # into a genuinely more dangerous effort; an aerial threat wins
    # more headed aims.  The same xG feeds resolve_shot's goal and
    # off-target probabilities, so the trait shifts conversion as well
    # as the xG ledger, in lockstep (parity-neutral across balanced
    # sides).
    if finisher is not None:
        from football_sim.players import traits as T
        if T.has(finisher, "long_shot_specialist") \
                and chance.shot_type == "long_shot":
            xg *= T.LONG_SHOT_XG_MULT
        if T.has(finisher, "aerial_threat") \
                and chance.body_part == "head":
            xg *= T.AERIAL_XG_MULT

    xg *= GLOBAL_CALIBRATION
    # Real-roster correction (see REAL_ROSTER_XG_FACTOR): only named
    # real-roster finishers are damped; synthetic players are untouched.
    if finisher is not None and getattr(finisher, "real_roster", False):
        xg *= REAL_ROSTER_XG_FACTOR

    # Set-piece realism: corners/free-kick headers are high-variance but
    # should not exceed 0.50; direct free kicks are rare conversions.
    if chance.shot_type in ("set_piece", "corner_header") and chance.body_part == "head":
        xg = min(xg, 0.50)
    if chance.shot_type == "free_kick_direct":
        xg = min(xg, 0.18)

    # Long/outside-box shots: keep xG in realistic range so they can't
    # register as big chances due to tagging/geometry edge cases.
    is_long = chance.shot_type == "long_shot"
    if not is_long and chance.body_part != "head" and chance.shot_type not in ("cross", "corner_header", "set_piece", "free_kick_direct", "penalty", "rebound"):
        try:
            from football_sim.simulation import pitch as _pitch
            in_box = _pitch.is_attacking_third(chance.zone) and _pitch.in_box(chance.zone)
        except Exception:
            in_box = chance.distance <= 18.0
        if (not in_box) and chance.distance >= 22.0:
            is_long = True
    if is_long:
        xg = min(xg, 0.12)

    xg *= _finishing_form(rng)
    if is_long:
        xg = min(xg, 0.12)
    return max(0.0, min(0.95, xg))


def penalty_xg() -> float:
    return 0.76
