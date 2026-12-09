"""Tactical model (section 5 of the blueprint).

A tactic is a vector of continuous settings rather than a single "style"
label.  Styles are *presets* of those settings, so a team can express
"gegenpress" but the settings remain tweakable mid-match by Manager AI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .formation import FORMATIONS

# ---------------------------------------------------------------------------
#  Tactic parameters, each 0..1 unless noted
# ---------------------------------------------------------------------------

DEFAULT_TACTIC = {
    "style": "balanced",
    "formation": "4-3-3",
    "pressing": 0.50,
    "defensive_line": 0.50,
    "width": 0.50,
    "tempo": 0.50,
    "risk": 0.50,
    "passing_length": 0.50,
    "attacking_numbers": 0.50,
    "counter_tendency": 0.35,
    "mentality": 0.50,
    "set_piece_risk": 0.50,
}

# ---------------------------------------------------------------------------
#  Style presets
# ---------------------------------------------------------------------------

STYLE_PRESETS: Dict[str, dict] = {
    "possession": {
        "style": "possession", "formation": "4-3-3",
        "pressing": 0.70, "defensive_line": 0.45, "width": 0.70,
        "tempo": 0.25, "risk": 0.25, "passing_length": 0.25,
        "attacking_numbers": 0.50, "counter_tendency": 0.15,
        "mentality": 0.50, "set_piece_risk": 0.45,
    },
    "direct": {
        "style": "direct", "formation": "4-4-2",
        "pressing": 0.40, "defensive_line": 0.40, "width": 0.60,
        "tempo": 0.80, "risk": 0.60, "passing_length": 0.85,
        "attacking_numbers": 0.55, "counter_tendency": 0.50,
        "mentality": 0.55, "set_piece_risk": 0.55,
    },
    "counterattack": {
        "style": "counterattack", "formation": "5-3-2",
        "pressing": 0.35, "defensive_line": 0.15, "width": 0.40,
        "tempo": 0.90, "risk": 0.75, "passing_length": 0.90,
        "attacking_numbers": 0.35, "counter_tendency": 0.90,
        "mentality": 0.40, "set_piece_risk": 0.35,
    },
    "gegenpress": {
        "style": "gegenpress", "formation": "4-3-3",
        "pressing": 1.00, "defensive_line": 0.85, "width": 0.65,
        "tempo": 0.85, "risk": 0.70, "passing_length": 0.45,
        "attacking_numbers": 0.60, "counter_tendency": 0.65,
        "mentality": 0.65, "set_piece_risk": 0.55,
    },
    "low_block": {
        "style": "low_block", "formation": "5-4-1",
        "pressing": 0.10, "defensive_line": 0.05, "width": 0.35,
        "tempo": 0.30, "risk": 0.10, "passing_length": 0.80,
        "attacking_numbers": 0.20, "counter_tendency": 0.70,
        "mentality": 0.15, "set_piece_risk": 0.30,
    },
    "high_press": {
        "style": "high_press", "formation": "4-2-3-1",
        "pressing": 0.95, "defensive_line": 0.90, "width": 0.60,
        "tempo": 0.75, "risk": 0.70, "passing_length": 0.55,
        "attacking_numbers": 0.55, "counter_tendency": 0.55,
        "mentality": 0.65, "set_piece_risk": 0.55,
    },
    "balanced": {
        # The "neutral" preset.  Pressing was 0.50; the engine's shot
        # volume is strongly pressing-driven (higher press -> lower pass
        # success -> shorter possessions -> fewer shots).  0.65 keeps a
        # neutral side below the possession(0.70) preset and leaves the
        # calibrated possession-vs-gegenpress fixture untouched.  It does
        # *not* by itself tame the like-strength national benchmark: that
        # surface still ran ~3.6 goals / ~31 shots with every side
        # neutral, because a real-roster XI is materially stronger than
        # its squad mean and sustains more pass-assisted box chances than
        # a synthetic side of the same rating.  That residual excess is
        # corrected, scoped to real-roster sides only, in
        # simulation.xg (REAL_ROSTER_XG_FACTOR) and
        # simulation.chance_creation (REAL_ROSTER_ATTEMPT_MULT), so the
        # synthetic regression suites keep their exact numbers.
        "style": "balanced", "formation": "4-2-3-1",
        "pressing": 0.65, "defensive_line": 0.50, "width": 0.50,
        "tempo": 0.50, "risk": 0.50, "passing_length": 0.50,
        "attacking_numbers": 0.50, "counter_tendency": 0.35,
        "mentality": 0.50, "set_piece_risk": 0.50,
    },
    "wing_play": {
        "style": "wing_play", "formation": "4-3-3",
        "pressing": 0.50, "defensive_line": 0.50, "width": 1.00,
        "tempo": 0.60, "risk": 0.60, "passing_length": 0.60,
        "attacking_numbers": 0.60, "counter_tendency": 0.35,
        "mentality": 0.55, "set_piece_risk": 0.60,
    },
    "central_play": {
        "style": "central_play", "formation": "4-3-1-2",
        "pressing": 0.55, "defensive_line": 0.50, "width": 0.15,
        "tempo": 0.50, "risk": 0.55, "passing_length": 0.35,
        "attacking_numbers": 0.55, "counter_tendency": 0.30,
        "mentality": 0.55, "set_piece_risk": 0.45,
    },
    "long_ball": {
        "style": "long_ball", "formation": "4-4-2",
        "pressing": 0.30, "defensive_line": 0.35, "width": 0.55,
        "tempo": 0.85, "risk": 0.75, "passing_length": 1.00,
        "attacking_numbers": 0.50, "counter_tendency": 0.80,
        "mentality": 0.50, "set_piece_risk": 0.55,
    },
}

ALL_STYLES = tuple(sorted(STYLE_PRESETS.keys()))


@dataclass
class Tactic:
    settings: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_TACTIC))

    # ------------------------------------------------------------------
    @classmethod
    def from_style(cls, style: str) -> "Tactic":
        preset = STYLE_PRESETS.get(style, STYLE_PRESETS["balanced"])
        return cls(settings=dict(preset))

    @classmethod
    def custom(cls, **overrides) -> "Tactic":
        t = cls(settings=dict(DEFAULT_TACTIC))
        t.settings.update({k: v for k, v in overrides.items()})
        return t

    @staticmethod
    def style_names() -> tuple:
        return ALL_STYLES

    # ------------------------------------------------------------------
    def set(self, key: str, value: float) -> None:
        if key in self.settings:
            self.settings[key] = clamp01(value)

    def copy(self) -> "Tactic":
        return Tactic(settings=dict(self.settings))

    def __getitem__(self, key):
        return self.settings.get(key, DEFAULT_TACTIC.get(key, 0.5))

    def get(self, key: str, default: float = 0.5):
        return self.settings.get(key, default)

    def formation(self) -> dict:
        name = self.settings.get("formation", "4-3-3")
        if isinstance(name, dict):
            return name
        return FORMATIONS.get(str(name), FORMATIONS["4-3-3"])

    def set_formation(self, name) -> None:
        if isinstance(name, dict):
            self.settings["formation"] = name
        elif name in FORMATIONS:
            self.settings["formation"] = name

    def summary(self, outfielders: Optional[int] = None) -> str:
        from football_sim.teams import formation as FM
        s = self.settings
        frm = s.get("formation")
        # display the shape that matches the bodies on the pitch: if a
        # red card has reduced a team to N outfielders, a nominal
        # "5-4-1" becomes the honest "5-1-1" instead of an impossible
        # ten-man line-up for an eight-man XI.
        if outfielders is not None and outfielders < 10:
            if isinstance(frm, dict):
                base = frm
            else:
                base = FM.FORMATIONS.get(str(frm), FM.FORMATIONS["4-3-3"])
            frm = FM.label(FM.fit_to_pitch(base, outfielders))
        elif isinstance(frm, dict):
            frm = FM.label(frm)
        return (f"{s.get('style')}/{frm} "
                f"press={s['pressing']:.0%} line={s['defensive_line']:.0%} "
                f"temp={s['tempo']:.0%} risk={s['risk']:.0%}")


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))