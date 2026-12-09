"""Pitch / zone model.

The pitch is a 3x3 grid seen from the ATTACKING team's perspective:
rows are thirds (0 defensive, 1 middle, 2 attacking) and columns are
channels (0 left, 1 centre, 2 right).  A zone is ``row*3 + col``.

Shot geometry (distance & angle to goal) is derived from the zone so that
xG is built on real location, not an arbitrary number.
"""

from __future__ import annotations

from typing import Tuple

ROW_DEF, ROW_MID, ROW_ATT = 0, 1, 2


def zone(row: int, col: int) -> int:
    return row * 3 + col


def row(z: int) -> int:
    return z // 3


def col(z: int) -> int:
    return z % 3


def is_attacking_third(z: int) -> bool:
    return row(z) == ROW_ATT


def is_middle_third(z: int) -> bool:
    return row(z) == ROW_MID


def is_defensive_third(z: int) -> bool:
    return row(z) == ROW_DEF


def is_wide(z: int) -> bool:
    return col(z) in (0, 2)


def is_centre(z: int) -> bool:
    return col(z) == 1


# approximate centre distance (metres) of each zone from the goal line
#
# These tables are the *nominal* anchor used for analytics labels and
# set-piece placement.  They are NOT the shot-distance source: actual shot
# distances come from the per-third band profiles in ``_ROW_DIST_BANDS``
# below, which are what produces the aggregate shot map.  Keep these values
# in line with those profiles (final third ~14-20m, middle ~31-36m) so the
# two never disagree about where a zone sits.
_DISTANCE = {
    zone(ROW_ATT, 1): 14.0,
    zone(ROW_ATT, 0): 20.0, zone(ROW_ATT, 2): 20.0,
    zone(ROW_MID, 1): 31.0,
    zone(ROW_MID, 0): 36.0, zone(ROW_MID, 2): 36.0,
    zone(ROW_DEF, 1): 41.0,
    zone(ROW_DEF, 0): 45.0, zone(ROW_DEF, 2): 45.0,
}

# How much a shot taken from a zone may depart from that zone's nominal
# distance, -- kept for backwards compatibility with the nominal table above;
# the per-shot draw itself is handled by the band profiles.
_ZONE_SPREAD = {
    zone(ROW_ATT, 1): 8.0,
    zone(ROW_ATT, 0): 9.0, zone(ROW_ATT, 2): 9.0,
    zone(ROW_MID, 1): 11.0,
    zone(ROW_MID, 0): 11.0, zone(ROW_MID, 2): 11.0,
    zone(ROW_DEF, 1): 9.0,
    zone(ROW_DEF, 0): 9.5, zone(ROW_DEF, 2): 9.5,
}

# angle (degrees from dead centre) of the channel
#
# The centre channel used to sit at 0 degrees with a +/-8 spread while the
# wide channels sat at 26 with +/-9, so the sampled angles formed two
# clumps (2-8 deg and 17-35 deg) with *nothing at all* between them -- 0% of
# shots landed in the 10-15 degree band, and 39% were under 5 degrees.
# Real shot angles are a smooth unimodal curve, so the two clumps are
# widened until they overlap: the centre channel is given a positive modal
# angle and a wider spread, and the wide channels reach further in.
_COL_ANGLE = {0: 25.0, 1: 5.0, 2: 25.0}

# Angular spread per channel, wide enough that the centre and wide
# distributions overlap into a single continuous curve.
_COL_ANGLE_SPREAD = {0: 12.0, 1: 11.0, 2: 12.0}

# Shots are clamped to a plausible range; nothing is taken from the goal
# line or from halfway.
_MIN_SHOT_DISTANCE, _MAX_SHOT_DISTANCE = 3.5, 50.0

# ---------------------------------------------------------------------------
# Shot distance is drawn from a target distribution, not from zone modals.
#
# The previous scheme gave each of the six zone/channel combinations its own
# modal distance plus a triangular spread, so the whole shot map was a
# mixture of six triangles.  That cannot represent a multi-band target:
# tuning the modals just slid the pile-up from one band into the next (48% of
# shots landed in 11-16.5m at one point, then 16.5-23m collapsed to 6.5%),
# because a triangle centred at 14m has nowhere to put mass at 5m and 25m at
# the same time.
#
# Instead each third (and the cross header) has its own band profile -- the
# fraction of that source's shots taken from each distance band -- and the
# distance is drawn by inverse CDF.  The attacking third is a box-heavy
# profile, the middle third is a long-range one, crosses are deliveries into
# the box, and the defensive third is pure long tail.  The overall shot map
# is then the weighted sum of those profiles rather than something that has
# to be retro-fitted with a global scalar.
_ROW_DIST_BANDS = {
    # (low, high, fraction-of-this-source).  Fractions need not sum to 1;
    # missing range simply carries zero mass.
    ROW_ATT: (
        (0.0, 5.5, 0.06),    # six-yard creeps
        (5.5, 11.0, 0.22),   # 6-12 yards
        (11.0, 16.5, 0.38),  # 12-18 yards -- the penalty-spot peak
        (16.5, 23.0, 0.20),  # 18-25 yards
        (23.0, 32.0, 0.10),  # 25-35 yards
        (32.0, 40.0, 0.04),  # occasional long-range from the final third
    ),
    ROW_MID: (
        (0.0, 11.0, 0.005),  # breaks dragged all the way forward
        (11.0, 16.5, 0.10),  # late runners into the box
        (16.5, 23.0, 0.24),  # edge of the area
        (23.0, 32.0, 0.32),  # 25-35 yards
        (32.0, 50.0, 0.30),  # the real long tail lives here
    ),
    ROW_DEF: (
        (23.0, 32.0, 0.20),
        (32.0, 50.0, 0.80),  # a defensive-third effort is almost always a punt
    ),
}

# Cross headers meet the ball close to goal: most in the six-yard box or the
# 6-12 yard strip, a minority floated to the edge of the area.
_CROSS_DIST_BANDS = (
    (0.0, 5.5, 0.08),
    (5.5, 11.0, 0.34),
    (11.0, 16.5, 0.32),
    (16.5, 23.0, 0.22),
    (23.0, 32.0, 0.04),
)

# Bin width for the CDF.  1m is fine enough that the sampled histogram looks
# smooth, and the within-bin uniform draw means there is no point mass at
# either edge -- the failure mode of clamping a sample into range, which
# earlier piled a chunk of a match's shots onto a single value.
_DIST_BIN = 1.0


def _build_distance_cdf(bands):
    """Bin ``bands`` and return (bin lower edges, cumulative weights)."""
    edges = []
    x = 0.0
    while x < _MAX_SHOT_DISTANCE - 1e-9:
        edges.append(x)
        x += _DIST_BIN
    weights = []
    for lo in edges:
        hi = lo + _DIST_BIN
        w = 0.0
        for b0, b1, frac in bands:
            overlap = min(hi, b1) - max(lo, b0)
            if overlap > 0.0:
                w += frac * (overlap / (b1 - b0))
        weights.append(w)
    total = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    return edges, cdf


_ROW_DIST_CDF = {row: _build_distance_cdf(b) for row, b in _ROW_DIST_BANDS.items()}
_CROSS_DIST_CDF = _build_distance_cdf(_CROSS_DIST_BANDS)


def _sample_from_cdf(rng, cdf) -> float:
    edges, cum = cdf
    r = rng.rand()
    idx = len(cum) - 1
    for i, c in enumerate(cum):
        if r <= c:
            idx = i
            break
    return edges[idx] + rng.rand() * _DIST_BIN


def sample_shot_distance(z: int, rng) -> float:
    """Draw a shot distance (metres) for a chance created in zone ``z``."""
    return _sample_from_cdf(rng, _ROW_DIST_CDF[row(z)])


def sample_cross_distance(rng) -> float:
    """Draw the meeting point for a header off a cross."""
    return _sample_from_cdf(rng, _CROSS_DIST_CDF)


def distance(z: int) -> float:
    return _DISTANCE.get(z, 30.0)


def angle(z: int) -> float:
    return _COL_ANGLE.get(col(z), 0.0)


def sample_geometry(z: int, rng) -> Tuple[float, float]:
    """Draw a concrete (distance, angle) for a shot taken from zone ``z``.

    Distance comes from the target shot-distance distribution (see
    :func:`sample_shot_distance`) scaled by which third the chance was
    created in, so the aggregate map matches real football instead of
    clustering on six grid points.  Angle is drawn triangularly around the
    channel's modal angle so the two channel distributions overlap into one
    smooth curve.  ``rng`` is the match's :class:`RandomStream`, so the draw
    is deterministic under a fixed seed.
    """
    d = sample_shot_distance(z, rng)

    modal_a = _COL_ANGLE.get(col(z), 0.0)
    a_spread = _COL_ANGLE_SPREAD.get(col(z), 8.0)
    a = modal_a + (rng.uniform(0.0, 1.0) + rng.uniform(0.0, 1.0) - 1.0) * a_spread
    # centre-channel shots stay central but are never exactly 0 degrees
    a = max(2.0, min(48.0, a))
    return d, a


def zone_label(z: int) -> str:
    r = row(z)
    c = col(z)
    third = ("own third", "middle third", "final third")[r]
    side = ("left", "centre", "right")[c]
    return f"{side}-{third}"


THIRD_NAME = {0: "own third", 1: "middle third", 2: "final third"}
CHANNEL_NAME = {0: "left", 1: "centre", 2: "right"}


def third_entries_zone() -> int:
    return ROW_ATT


def kickoff_zone() -> int:
    return zone(ROW_MID, 1)


def goal_kick_zone() -> int:
    return zone(ROW_DEF, 1)


def throw_in_zone(side: int) -> int:
    """A throw-in on the defender's own side (zone row 1, random col)."""
    return zone(ROW_MID, 0 if side == 0 else 2)


def corner_zone() -> int:
    return zone(ROW_ATT, 0)


def free_kick_zone(row_: int = ROW_MID, col_: int = 1) -> int:
    return zone(row_, col_)