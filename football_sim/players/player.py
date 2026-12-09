"""The Player model (section 2 of the blueprint).

A player is a vector of attributes plus a small personality, wrapped in a
dataclass with match time-state (fatigue, form, morale, sharpness, injury,
role on the pitch).  Ratings never exist by themselves — they are derived
from the attribute vector via ``player.ability()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from . import attributes as A


@dataclass
class Player:
    name: str
    position: str = "CM"
    attributes: Dict[str, float] = field(default_factory=dict)
    personality: Dict[str, float] = field(default_factory=dict)
    age: int = 23
    foot: str = "R"
    height_cm: int = 180
    weight_kg: int = 75
    player_id: str = ""

    # Deterministically inferred signature traits (see traits.infer).
    # Never stored on disk as a primary source — it is re-derived from
    # the attribute vector, but cached here so engine hooks can read it
    # without recomputing per event.
    traits: Dict[str, bool] = field(default_factory=dict)

    # ---- match / season time-state ----
    form: float = 50.0          # 0..100 short-term performance
    morale: float = 50.0        # 0..100
    fatigue: float = 0.0        # 0..100 accumulator
    sharpness: float = 100.0    # 0..100 match sharpness
    injury_status: str = "ok"   # ok / carrying / injured
    injury_name: str = ""

    # ---- current match bookkeeping ----
    minutes_played: float = 0.0
    current_role: str = ""      # position actually played last half
    on_pitch: bool = False
    yellow_cards: int = 0
    red_card: bool = False

    # ---- match performance counters (stats derive purely from events) ----
    counters: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def __post_init__(self):
        if not self.player_id:
            self.player_id = f"{self.name}::{self.position}".replace(" ", "_")
        if not self.current_role:
            self.current_role = self.position
        if not self.traits:
            from . import traits as T
            self.traits = T.infer(self.attributes, self.position)

    def has_trait(self, trait: str) -> bool:
        return bool(self.traits.get(trait))

    # ------------------------------------------------------------------
    def attr(self, name: str) -> float:
        """Raw attribute value (0..100), 0 if missing."""
        return float(self.attributes.get(name, 0.0))

    def ability(self) -> float:
        """Overall for the player's position."""
        return A.overall(self.attributes, self.position)

    def effective_attr(self, name: str) -> float:
        """Attribute *after* fatigue/fatigue-form degradation."""
        from . import fatigue
        base = self.attr(name)
        fmod = fatigue.modifier(self.fatigue)
        smod = 0.85 + 0.15 * (self.sharpness / 100.0)
        return base * fmod * smod

    def is_goalkeeper(self) -> bool:
        return self.position == "GK"

    def work_rate_level(self) -> str:
        wr = self.attr("work_rate")
        if wr >= 75:
            return "high"
        if wr >= 50:
            return "medium"
        return "low"

    def reset_match_state(self) -> None:
        self.minutes_played = 0.0
        self.fatigue = 0.0
        # match sharpness, not a season trait: the congestion model lowers it
        # at kick-off (see teams.Team._apply_congestion) and it has to come
        # back for the next fixture
        self.sharpness = 100.0
        self.current_role = self.position
        self.on_pitch = True
        self.yellow_cards = 0
        self.red_card = False
        self.injury_status = "ok"
        self.injury_name = ""
        self.counters = {}

    def take_fatigue(self, points: float) -> None:
        from . import fatigue as F
        self.fatigue = F.clamp(self.fatigue + points)

    def recover(self, points: float) -> None:
        from . import fatigue as F
        self.fatigue = F.clamp(self.fatigue - points)

    # ------------------------------------------------------------------
    def count(self, stat: str, value: float = 1.0) -> None:
        self.counters[stat] = self.counters.get(stat, 0.0) + value

    def get_count(self, stat: str) -> float:
        return self.counters.get(stat, 0.0)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "id": self.player_id, "name": self.name, "position": self.position,
            "attributes": dict(self.attributes), "personality": dict(self.personality),
            "age": self.age, "foot": self.foot, "height_cm": self.height_cm,
            "weight_kg": self.weight_kg, "form": self.form, "morale": self.morale,
            "sharpness": self.sharpness, "traits": dict(self.traits),
        }

    @staticmethod
    def from_dict(d: dict) -> "Player":
        p = Player(name=d["name"], position=d["position"],
                   attributes=d["attributes"], personality=d.get("personality", {}),
                   age=d["age"], foot=d.get("foot", "R"),
                   height_cm=d.get("height_cm", 180), weight_kg=d.get("weight_kg", 75),
                   player_id=d["id"], form=d.get("form", 50.0),
                   morale=d.get("morale", 50.0), sharpness=d.get("sharpness", 100.0))
        p.traits = d.get("traits", {}) or {}
        return p


# Characteristic names used to generate players with different body shapes.
def physique_for(position: str) -> dict:
    if position == "ST":
        return {"height_cm": (178, 192), "weight_kg": (74, 88)}
    if position == "CB":
        return {"height_cm": (185, 196), "weight_kg": (79, 90)}
    if position == "GK":
        return {"height_cm": (186, 198), "weight_kg": (80, 94)}
    if position in ("DM",):
        return {"height_cm": (178, 190), "weight_kg": (76, 88)}
    if position == "W":
        return {"height_cm": (168, 182), "weight_kg": (62, 76)}
    if position == "FB":
        return {"height_cm": (170, 184), "weight_kg": (66, 80)}
    return {"height_cm": (172, 186), "weight_kg": (66, 82)}