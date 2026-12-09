"""Player attribute catalogue.

Attributes are 0..100 ratings.  A position defines which attributes matter
and with what weight.  Players are never a single "94" — they are a full
vector of attributes, and everything the engine does reads actual attributes
(project rule 1/2, player-model section 2).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
#  Physical          Technical (outfield)     Mental
# ---------------------------------------------------------------------------

PHYSICAL = (
    "pace", "acceleration", "stamina", "strength", "agility",
    "balance", "jumping",
)

TECHNICAL = (
    "finishing", "shot_power", "long_shots", "volleys", "heading",
    "passing", "vision", "crossing", "long_passing", "short_passing",
    "ball_control", "dribbling",
)

MENTAL = (
    "positioning", "tackling", "interceptions", "marking", "anticipation",
    "defensive_awareness", "composure", "concentration", "decisions",
    "aggression", "work_rate",
)

GK_TECH = (
    "gk_positioning", "gk_reflexes", "gk_handling", "gk_kicking",
    "gk_rushing", "gk_throwing",
)

OUTFIELD_ATTRIBUTES = PHYSICAL + TECHNICAL + MENTAL
GK_ATTRIBUTES = (
    PHYSICAL + MENTAL + GK_TECH
    + ("short_passing", "long_passing", "ball_control", "decisions")
)

ALL_ATTRIBUTES = sorted(set(OUTFIELD_ATTRIBUTES) | set(GK_ATTRIBUTES))

POSITIONS = ("GK", "CB", "FB", "DM", "CM", "AM", "W", "ST")


def is_outfield(position: str) -> bool:
    return position != "GK"


# ---------------------------------------------------------------------------
#  Position relevance map  (attribute -> weight for that position)
# ---------------------------------------------------------------------------

_PHYS_BASE = ("pace", "acceleration", "stamina", "strength", "agility",
              "balance", "jumping")
_MENT_BASE = ("composure", "concentration", "decisions", "work_rate",
              "anticipation", "positioning")


def _rel(weights: dict) -> dict:
    return {k: float(v) for k, v in weights.items() if v > 0}


POSITION_WEIGHTS = {
    "GK": _rel({
        "gk_positioning": 1.6, "gk_reflexes": 1.6, "gk_handling": 1.5,
        "gk_rushing": 1.1, "gk_kicking": 0.9, "gk_throwing": 0.7,
        "positioning": 0.8, "anticipation": 1.0, "concentration": 1.0,
        "composure": 0.9, "decisions": 0.9, "agility": 0.9, "jumping": 0.8,
        "strength": 0.5, "balance": 0.5, "short_passing": 0.5,
        "long_passing": 0.6, "ball_control": 0.4, "work_rate": 0.3,
        "pace": 0.2, "acceleration": 0.2, "stamina": 0.2,
    }),
    "CB": _rel({
        "tackling": 1.5, "interceptions": 1.5, "marking": 1.4,
        "defensive_awareness": 1.4, "positioning": 1.1, "anticipation": 1.1,
        "heading": 1.2, "strength": 1.0, "jumping": 0.9, "aggression": 0.8,
        "composure": 0.8, "concentration": 1.0, "decisions": 0.9,
        "pace": 0.7, "acceleration": 0.6, "balance": 0.5, "agility": 0.4,
        "short_passing": 0.6, "long_passing": 0.6, "ball_control": 0.4,
        "work_rate": 0.4, "stamina": 0.5,
    }),
    "FB": _rel({
        "pace": 1.4, "acceleration": 1.3, "stamina": 1.4, "tackling": 1.1,
        "interceptions": 1.0, "marking": 1.0, "positioning": 1.0,
        "defensive_awareness": 1.0, "anticipation": 0.9, "crossing": 1.3,
        "dribbling": 0.8, "ball_control": 0.8, "short_passing": 0.8,
        "long_passing": 0.7, "agility": 0.9, "balance": 0.6,
        "composure": 0.7, "decisions": 0.8, "work_rate": 1.0,
        "aggression": 0.7, "heading": 0.6, "strength": 0.6,
    }),
    "DM": _rel({
        "tackling": 1.3, "interceptions": 1.4, "positioning": 1.2,
        "defensive_awareness": 1.3, "anticipation": 1.2, "marking": 1.0,
        "passing": 1.2, "short_passing": 1.2, "long_passing": 1.1,
        "ball_control": 1.1, "vision": 1.0, "strength": 1.0,
        "stamina": 1.2, "work_rate": 1.3, "composure": 0.9,
        "decisions": 1.1, "aggression": 0.9, "concentration": 1.0,
        "pace": 0.6, "acceleration": 0.6, "heading": 0.7,
    }),
    "CM": _rel({
        "passing": 1.5, "short_passing": 1.5, "long_passing": 1.3,
        "vision": 1.4, "ball_control": 1.4, "dribbling": 1.1,
        "composure": 1.2, "decisions": 1.2, "anticipation": 1.0,
        "positioning": 1.1, "work_rate": 1.2, "stamina": 1.2,
        "tackling": 0.7, "interceptions": 0.8, "concentration": 1.0,
        "agility": 0.8, "pace": 0.7, "acceleration": 0.7, "long_shots": 0.8,
        "aggression": 0.6, "strength": 0.6,
    }),
    "AM": _rel({
        "vision": 1.5, "passing": 1.4, "short_passing": 1.2,
        "long_passing": 1.1, "ball_control": 1.4, "dribbling": 1.3,
        "composure": 1.2, "decisions": 1.1, "long_shots": 1.2,
        "finishing": 0.9, "positioning": 1.0, "anticipation": 0.9,
        "agility": 1.0, "pace": 0.9, "acceleration": 0.9,
        "work_rate": 0.8, "stamina": 0.8, "concentration": 1.0,
    }),
    "W": _rel({
        "pace": 1.5, "acceleration": 1.5, "dribbling": 1.5,
        "ball_control": 1.3, "crossing": 1.3, "passing": 1.0,
        "vision": 0.9, "finishing": 1.1, "composure": 0.9,
        "decisions": 0.9, "agility": 1.3, "balance": 0.9,
        "work_rate": 0.9, "stamina": 1.0, "long_shots": 0.8,
        "positioning": 0.9, "anticipation": 0.7, "strength": 0.4,
    }),
    "ST": _rel({
        "finishing": 1.7, "composure": 1.3, "positioning": 1.4,
        "heading": 1.1, "shot_power": 1.1, "volleys": 1.1,
        "anticipation": 1.2, "ball_control": 1.1, "dribbling": 0.9,
        "pace": 1.0, "acceleration": 1.0, "agility": 0.9,
        "decisions": 1.0, "concentration": 0.9, "strength": 0.9,
        "jumping": 0.8, "long_shots": 0.6, "passing": 0.6,
        "short_passing": 0.6, "work_rate": 0.5, "balance": 0.7,
    }),
}

POSITION_ORDER = {"GK": 0, "CB": 1, "FB": 2, "DM": 3, "CM": 4, "AM": 5,
                  "W": 6, "ST": 7}


def relevance(position: str) -> dict:
    """Attribute->weight map for the given position."""
    return POSITION_WEIGHTS.get(position, POSITION_WEIGHTS["CM"])


def overall(player_attributes, position: str) -> float:
    """Modern-style 0..100 overall from a raw attribute dict."""
    rel = relevance(position)
    num = 0.0
    den = 0.0
    for attr, w in rel.items():
        if attr in player_attributes:
            num += float(player_attributes[attr]) * w
            den += w
    return num / den if den > 0 else 0.0