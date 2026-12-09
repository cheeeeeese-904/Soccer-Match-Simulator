"""Weather (section 26 of the blueprint).

Weather is sampled once per match and applies modest, targeted modifiers:
rain affects passing/control, heat accelerates fatigue, wind perturbs
crosses/long balls, cold is nearly neutral.  It is never a giant global
multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from football_sim.core.rng import RandomStream

WEATHER_NAMES = {
    "clear": "Clear",
    "rain": "Rain",
    "heavy_rain": "Heavy rain",
    "wind": "Strong wind",
    "heat": "Heat",
    "cold": "Cold",
    "snow": "Snow",
}

WEATHER_WEIGHTS = {
    "clear": 0.55, "rain": 0.15, "heavy_rain": 0.05, "wind": 0.12,
    "heat": 0.05, "cold": 0.06, "snow": 0.02,
}


@dataclass
class Weather:
    kind: str = "clear"
    modifiers: Dict[str, float] = field(default_factory=dict)

    @staticmethod
    def sample(rng: RandomStream) -> "Weather":
        kinds = list(WEATHER_WEIGHTS.keys())
        kind = kinds[rng.weighted(kinds, list(WEATHER_WEIGHTS.values()), "weather")]
        return Weather(kind=kind, modifiers=_MODIFIERS[kind])

    @property
    def name(self) -> str:
        return WEATHER_NAMES.get(self.kind, self.kind.title())


_MODIFIERS: Dict[str, Dict[str, float]] = {
    "clear": {},
    "rain": {"pass_penalty": 0.05, "control_penalty": 0.06, "cross_penalty": 0.02},
    "heavy_rain": {"pass_penalty": 0.09, "control_penalty": 0.11,
                   "cross_penalty": 0.05, "fatigue_mult": 1.06},
    "wind": {"pass_penalty": 0.02, "cross_penalty": 0.07, "longball_penalty": 0.08,
             "control_penalty": 0.02},
    "heat": {"fatigue_mult": 1.22, "pass_penalty": 0.01},
    "cold": {"pass_penalty": 0.01, "fatigue_mult": 1.02},
    "snow": {"pass_penalty": 0.07, "control_penalty": 0.09, "cross_penalty": 0.06,
             "fatigue_mult": 1.03},
}

DEFAULT_MODIFIERS = {k: 0.0 for k in (
    "pass_penalty", "control_penalty", "cross_penalty",
    "longball_penalty", "fatigue_mult",
    "gc_position_sense", "visibility",
)}
DEFAULT_MODIFIERS.update(_MODIFIERS["clear"])


def build_modifiers(weather: Weather) -> Dict[str, float]:
    m = dict(DEFAULT_MODIFIERS)
    m.update(weather.modifiers)
    return m