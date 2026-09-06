"""Fatigue system.

Players accumulate fatigue from high-intensity actions; fatigue degrades
their effective performance gradually.  Fatigue is *individual* (step 21)
and interacts with pressing, work-rate, age, weather (heat) and minutes
played.
"""

from __future__ import annotations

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


def cost(action: str, work_rate_attr: float, age: int,
         heat_multiplier: float = 1.0) -> float:
    """Fatigue points added by performing ``action``."""
    base = _ACTION_COST.get(action, 0.10)
    wr = work_rate_attr / 100.0
    # low work rate earns small credit, high work rate burns more
    wr_f = 0.75 + wr * 0.6
    age_key = max(k for k in AGE_FATIGUE if k <= age) if age >= 18 else 18
    age_f = AGE_FATIGUE[age_key]
    return base * wr_f * age_f * heat_multiplier


def modifier(fatigue: float) -> float:
    """Performance multiplier in [0,1] for a given fatigue level."""
    if fatigue <= 0:
        return 1.0
    f = min(fatigue, 100.0)
    # gentle early, sharp late
    return max(0.60, 1.0 - (f / 100.0) ** 2.2 * 0.55)


def recovery(rest_minutes: float, age: int, stamina_attr: float) -> float:
    """Fatigue points recovered during rest sub-periods / half-time."""

    return rest_minutes * (0.20 + stamina_attr / 100.0 * 0.6) * (1.0 / max(age, 18) * 10) * 0.05


def recovery_amount(current_fatigue: float, rest_minutes: float,
                    age: int, stamina_attr: float) -> float:
    """How many fatigue points a player at ``current_fatigue`` actually
    sheds during ``rest_minutes`` of rest.

    Wraps :func:`recovery` with the current-fatigue cap so the caller
    doesn't subtract more than the player has.  The halftime sweep
    uses this; the underlying :func:`recovery` is a *cap* (what a
    fully-fatigued player would shed), not the absolute amount.
    """
    if rest_minutes <= 0 or current_fatigue <= 0:
        return 0.0
    cap = recovery(rest_minutes, age, stamina_attr)
    return min(current_fatigue, cap)


def clamp(f: float) -> float:
    return max(0.0, min(100.0, f))
