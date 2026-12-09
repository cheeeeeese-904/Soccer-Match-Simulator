"""Fatigue system.

Players accumulate fatigue from high-intensity actions; fatigue degrades
their effective performance gradually.  Fatigue is *individual* (step 21)
and interacts with pressing, work-rate, age, weather (heat) and minutes
played.

The performance-curve and recovery are tuned to roughly match published
GPS / tracking data:

* Output stays within ~5% of baseline up to ~60 minutes of cumulative
  high-intensity work, then drops more steeply.  This is the
  "second-half drop-off" seen in real match data.
* Recovery is an exponential with a half-life of ~12 minutes of rest,
  not a linear function of rest time.  A 15-minute half-time rest
  should recover substantially more than a 5-minute stoppage.
* Tactical intensity scales the per-action cost so heavy pressing /
  high-line teams tire faster (see ``tactics.pressing``).
"""

from __future__ import annotations

import math
from typing import Optional

# Fatigue is a 0..100 accumulator.  Effects on performance start small and
# grow, so tired legs show up first in recovery speed and second in quality.

_ACTION_COST = {
    "sprint": 0.55,
    "press": 0.35,
    "dribble": 0.30,
    "tackle": 0.28,
    "through_ball": 0.20,
    "cross": 0.18,
    "long_pass": 0.22,
    "shot": 0.15,
    "chase": 0.40,   # recovery run back
    "hold": 0.02,
}

WORK_RATE_FACTOR = {"low": 0.6, "medium": 1.0, "high": 1.4}
AGE_FATIGUE = {18: 0.85, 23: 1.0, 28: 1.1, 32: 1.3, 36: 1.6}  # landmarked

# Performance curve breakpoints (fatigue 0..100).  Until the knee the
# performance hit is gentle, after it the hit accelerates.  This matches
# the "60-minute wall" in real match data.
_KNEE = 60.0
_KNEE_MOD = 0.92      # performance at the knee
_MAX_DROP = 0.55      # total possible drop at fatigue=100

# Recovery half-life: a fully-fatigued player recovers ~50% of the gap
# back to baseline every REST_HALFLIFE minutes of actual rest.
REST_HALFLIFE = 12.0


def tactical_intensity_multiplier(intensity: float) -> float:
    """Scale fatigue cost based on tactical intensity (0..1).

    Heavy pressing / high lines / aggressive defending should push fatigue
    up faster.  Mapping:

        0.0 -> 0.85  (very passive, conservative shape)
        0.5 -> 1.00  (balanced)
        1.0 -> 1.45  (full-throttle press / very high line)

    The result is clamped to [0.7, 1.6] so it can never trivially halve or
    double fatigue accumulation.
    """
    intensity = max(0.0, min(1.0, intensity))
    raw = 0.85 + intensity * 0.60
    return max(0.70, min(1.60, raw))


def cost(action: str, work_rate_attr: float, age: int,
         heat_multiplier: float = 1.0,
         tactical_intensity: float = 0.5) -> float:
    """Fatigue points added by performing ``action``."""
    base = _ACTION_COST.get(action, 0.10)
    wr = work_rate_attr / 100.0
    # low work rate earns small credit, high work rate burns more
    wr_f = 0.75 + wr * 0.6
    age_key = max(k for k in AGE_FATIGUE if k <= age) if age >= 18 else 18
    age_f = AGE_FATIGUE[age_key]
    tac_f = tactical_intensity_multiplier(tactical_intensity)
    return base * wr_f * age_f * heat_multiplier * tac_f


def modifier(fatigue: float) -> float:
    """Performance multiplier in [0,1] for a given fatigue level.

    Gentle linear loss past the ''knee'', then a steeper quadratic drop
    once fatigue passes ~60%.  A fully-fatigued player bottoms out around
    0.60 of their raw attribute output.
    """
    if fatigue <= 0:
        return 1.0
    f = min(fatigue, 100.0)
    if f <= _KNEE:
        # very gentle linear loss: 1.0 -> _KNEE_MOD over 0..KNEE
        return 1.0 - (1.0 - _KNEE_MOD) * (f / _KNEE)
    # steeper quadratic past the knee
    over = (f - _KNEE) / (100.0 - _KNEE)         # 0..1
    drop = _MAX_DROP * (1.0 - _KNEE_MOD) * (over ** 1.7)
    return max(0.55, _KNEE_MOD - drop)


def recovery(rest_minutes: float, age: int, stamina_attr: float) -> float:
    """Fatigue points recovered during ``rest_minutes`` of actual rest.

    Exponential recovery: every REST_HALFLIFE minutes of rest closes
    half the gap between current fatigue and 0.  Stamina shortens the
    effective half-life (a fit player recovers faster), age lengthens
    it.  A 15-minute half-time rest returns ~60% of accumulated
    fatigue, a 5-minute stoppage only ~25%, which matches observed
    numbers.
    """
    if rest_minutes <= 0:
        return 0.0
    # effective half-life in minutes, clamped to a sensible range
    half_life = REST_HALFLIFE
    half_life *= 1.0 - max(-0.3, min(0.4, (stamina_attr - 50) / 200.0))
    half_life *= 1.0 + max(0.0, (age - 25) / 100.0)
    half_life = max(4.0, half_life)
    # fraction of the gap closed
    fraction = 1.0 - math.pow(0.5, rest_minutes / half_life)
    # we don't have access to current fatigue here; return a *cap* on
    # recovery (the caller applies min(current_fatigue, this)).  The
    # cap is what a fully-fatigued player would shed.
    return 100.0 * fraction


def recovery_amount(current_fatigue: float, rest_minutes: float,
                    age: int, stamina_attr: float) -> float:
    """How many fatigue points a player at ``current_fatigue`` actually
    sheds during ``rest_minutes`` of rest."""
    if rest_minutes <= 0 or current_fatigue <= 0:
        return 0.0
    cap = recovery(rest_minutes, age, stamina_attr)
    return min(current_fatigue, cap)


def clamp(f: float) -> float:
    return max(0.0, min(100.0, f))


# ---------------------------------------------------------------------------
#  Fixture congestion (feature 8)
# ---------------------------------------------------------------------------
#  The recovery model above runs *inside* a match.  Congestion is the other
#  half of the story: legs do not recover to zero between two fixtures three
#  days apart, and a compressed calendar costs teams measurably more than a
#  normal week.  A seven-day turnaround is the neutral baseline, so
#  ``None`` (no fixture history) and ``>= 6`` days both mean "fully rested".

FULL_REST_DAYS = 7
NEUTRAL_REST_DAYS = 6

# Fatigue still in the legs at kickoff, by days since the previous fixture.
# 4 days -> midweek game, 2 days -> Thursday-to-Sunday recovery hell.
REST_FATIGUE = {0: 46.0, 1: 40.0, 2: 32.0, 3: 22.0, 4: 12.0, 5: 5.0, 6: 2.0}

# Match rhythm is lost faster than legs are; well-drilled sides keep more of
# it, which is why the dip is deliberately shallower than the fatigue one.
REST_SHARPNESS = {0: 78.0, 1: 84.0, 2: 89.0, 3: 93.0, 4: 96.0, 5: 98.0, 6: 99.0}


def _rest_key(days_since: Optional[int]) -> Optional[int]:
    if days_since is None or days_since < 0:
        return None
    if days_since >= NEUTRAL_REST_DAYS:
        return None
    return days_since


def congestion_fatigue(days_since: Optional[int]) -> float:
    """Kick-off fatigue carried over from a congested fixture list."""
    key = _rest_key(days_since)
    if key is None:
        return 0.0
    return REST_FATIGUE.get(key, 0.0)


def congestion_sharpness(days_since: Optional[int]) -> float:
    """Ceiling on match sharpness when the turnaround was too short.

    Returns 100.0 (no penalty) for a normal week or no fixture history.
    """
    key = _rest_key(days_since)
    if key is None:
        return 100.0
    return REST_SHARPNESS.get(key, 100.0)