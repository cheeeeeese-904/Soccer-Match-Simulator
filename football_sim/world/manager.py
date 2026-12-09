"""Manager model (section 37 of the blueprint).

A manager brings tendencies, not fixed numbers.  Those tendencies shape the
starting tactic and how the manager reacts in-match (see tactics/adjustments).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from football_sim.teams.tactics import Tactic, STYLE_PRESETS

STYLES = tuple(sorted(STYLE_PRESETS.keys()))


@dataclass
class Manager:
    name: str
    nationality: str = "International"
    # 0..1 tendencies
    risk_tolerance: float = 0.5
    pressing_pref: float = 0.5
    sub_aggressiveness: float = 0.5
    adaptability: float = 0.5
    formation_pref: list = field(default_factory=list)  # preferred styles
    reputation: float = 0.5
    # in-match behaviours
    substitution_style: str = "balanced"  # balanced / proactive / conservative
    defensive_tendency: float = 0.5       # 0 = loves attack, 1 = parks the bus
    rotation_aggressiveness: float = 0.5  # 0..1 willingness to rotate squad

    def initial_tactic(self, style: Optional[str] = None) -> Tactic:
        """Build the opening tactic from a preferred style, nudged by
        this manager's tendencies."""
        if style is None or style not in STYLE_PRESETS:
            style = self.formation_pref[0] if self.formation_pref else "balanced"
        t = Tactic.from_style(style)
        s = t.settings
        s["pressing"] = clamp01(s["pressing"] * 0.5 + self.pressing_pref * 0.5)
        s["risk"] = clamp01(s["risk"] * 0.5 + self.risk_tolerance * 0.5)
        s["mentality"] = clamp01(s["mentality"] * 0.5 + (1 - self.defensive_tendency) * 0.5)
        return t

    def to_dict(self) -> dict:
        return {
            "name": self.name, "nationality": self.nationality,
            "risk_tolerance": self.risk_tolerance, "pressing_pref": self.pressing_pref,
            "sub_aggressiveness": self.sub_aggressiveness, "adaptability": self.adaptability,
            "formation_pref": list(self.formation_pref), "reputation": self.reputation,
            "substitution_style": self.substitution_style,
            "defensive_tendency": self.defensive_tendency,
            "rotation_aggressiveness": self.rotation_aggressiveness,
        }

    @staticmethod
    def from_dict(d: dict) -> "Manager":
        return Manager(
            name=d["name"], nationality=d.get("nationality", "International"),
            risk_tolerance=d.get("risk_tolerance", 0.5),
            pressing_pref=d.get("pressing_pref", 0.5),
            sub_aggressiveness=d.get("sub_aggressiveness", 0.5),
            adaptability=d.get("adaptability", 0.5),
            formation_pref=list(d.get("formation_pref", [])),
            reputation=d.get("reputation", 0.5),
            substitution_style=d.get("substitution_style", "balanced"),
            defensive_tendency=d.get("defensive_tendency", 0.5),
            rotation_aggressiveness=d.get("rotation_aggressiveness", 0.5),
        )


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))