"""Formations (basic tactical shapes).

A formation is a dict ``{role: count}`` where roles come from
POSITIONS.  Formations always total 11.  Selection assigns each squad
player to the most compatible slot.
"""

from __future__ import annotations

from typing import Dict

POSITIONS = ("GK", "CB", "FB", "DM", "CM", "AM", "W", "ST")

# name -> {role: count}
_FORMATIONS: Dict[str, Dict[str, int]] = {
    "4-4-2": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 4, "AM": 0, "W": 0, "ST": 2},
    "4-3-3": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 3, "AM": 0, "W": 2, "ST": 1},
    "4-2-3-1": {"GK": 1, "CB": 2, "FB": 2, "DM": 2, "CM": 0, "AM": 1, "W": 2, "ST": 1},
    "4-2-2-2": {"GK": 1, "CB": 2, "FB": 2, "DM": 2, "CM": 0, "AM": 2, "W": 0, "ST": 2},
    "4-3-1-2": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 3, "AM": 1, "W": 0, "ST": 2},
    "4-3-2-1": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 3, "AM": 2, "W": 0, "ST": 1},
    "4-4-1-1": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 4, "AM": 1, "W": 0, "ST": 1},
    "4-5-1": {"GK": 1, "CB": 2, "FB": 2, "DM": 0, "CM": 5, "AM": 0, "W": 0, "ST": 1},
    "4-1-4-1": {"GK": 1, "CB": 2, "FB": 2, "DM": 1, "CM": 4, "AM": 0, "W": 0, "ST": 1},
    "4-1-2-3": {"GK": 1, "CB": 2, "FB": 2, "DM": 1, "CM": 2, "AM": 0, "W": 2, "ST": 1},
    "4-2-4": {"GK": 1, "CB": 2, "FB": 2, "DM": 2, "CM": 0, "AM": 0, "W": 2, "ST": 2},
    "5-3-2": {"GK": 1, "CB": 3, "FB": 2, "DM": 0, "CM": 3, "AM": 0, "W": 0, "ST": 2},
    "5-4-1": {"GK": 1, "CB": 3, "FB": 2, "DM": 0, "CM": 4, "AM": 0, "W": 0, "ST": 1},
    "5-2-3": {"GK": 1, "CB": 3, "FB": 2, "DM": 2, "CM": 0, "AM": 0, "W": 2, "ST": 1},
    "3-5-2": {"GK": 1, "CB": 3, "FB": 2, "DM": 0, "CM": 3, "AM": 1, "W": 0, "ST": 2},
    "3-4-3": {"GK": 1, "CB": 3, "FB": 2, "DM": 0, "CM": 2, "AM": 0, "W": 2, "ST": 1},
    "3-6-1": {"GK": 1, "CB": 3, "FB": 0, "DM": 0, "CM": 6, "AM": 0, "W": 0, "ST": 1},
    "3-2-4-1": {"GK": 1, "CB": 3, "FB": 0, "DM": 2, "CM": 4, "AM": 0, "W": 0, "ST": 1},
    "3-3-3-1": {"GK": 1, "CB": 3, "FB": 0, "DM": 0, "CM": 3, "AM": 3, "W": 0, "ST": 1},
}

FORMATIONS: Dict[str, Dict[str, int]] = dict(_FORMATIONS)

# role list used for lineup display, ordered back-to-front
OUTFIELD_ORDER = ("CB", "FB", "DM", "CM", "AM", "W", "ST")

# canonical string -> counts map used by tactics presets
FORMATION_MAP = {name: dict(counts) for name, counts in _FORMATIONS.items()}


def count(formation: Dict[str, int]) -> int:
    return sum(formation.get(p, 0) for p in POSITIONS)


def validate(formation: Dict[str, int]) -> bool:
    return count(formation) == 11


def display_name(formation: Dict[str, int]) -> str:
    for name, f in _FORMATIONS.items():
        if f == formation:
            return name
    return "custom"


# Reduction order when a team is a man (or two) down: sacrifice the
# wide / attacking-midfield slots first, then spare midfield bodies and
# the second striker, keeping the back line and a lone out-ball striker.
_REDUCE_ORDER = ("W", "AM", "CM", "DM", "ST", "FB", "CB")


def fit_to_pitch(formation: Dict[str, int],
                 outfielders_on_pitch: int) -> Dict[str, int]:
    """Reduce ``formation`` to fit ``outfielders_on_pitch`` non-GK bodies.

    A red card already removes the player from the pitch; this shrinks the
    *shape* to match reality so a team down to eight men is labelled
    ``5-1-1`` rather than an impossible ``5-4-1``.  The GK is always kept
    and at least two centre-backs / one striker survive when possible.
    """
    f = dict(formation)
    f["GK"] = 1
    have = sum(f.get(p, 0) for p in POSITIONS if p != "GK")
    excess = max(0, have - max(0, outfielders_on_pitch))
    for role in _REDUCE_ORDER:
        while excess > 0 and f.get(role, 0) > 0:
            f[role] = max(0, f[role] - 1)
            excess -= 1
    return f


def label(formation: Dict[str, int]) -> str:
    """Human-readable shape for display.

    Known eleven-man shapes keep their conventional name (``5-4-1``);
    reduced short-handed dicts fall back to a back-mid-front count
    (``5-1-1 = 3 CB + 2 FB / 1 CM / 1 ST``) so the label always matches
    the real headcount on the pitch.
    """
    name = display_name(formation)
    if name != "custom":
        return name
    backs = formation.get("CB", 0) + formation.get("FB", 0)
    mids = (formation.get("DM", 0) + formation.get("CM", 0)
            + formation.get("AM", 0) + formation.get("W", 0))
    front = formation.get("ST", 0)
    return f"{backs}-{mids}-{front}"


# position compatibility: player's position -> how well they fit each slot
_COMPAT = {
    "GK": {"GK": 1.0},
    "CB": {"CB": 1.0, "DM": 0.55, "FB": 0.6},
    "FB": {"FB": 1.0, "W": 0.7, "CM": 0.45, "CB": 0.6},
    "DM": {"DM": 1.0, "CM": 0.8, "CB": 0.45},
    "CM": {"CM": 1.0, "DM": 0.8, "AM": 0.75, "W": 0.4, "FB": 0.35, "ST": 0.3},
    "AM": {"AM": 1.0, "CM": 0.7, "W": 0.7, "ST": 0.45},
    "W": {"W": 1.0, "FB": 0.65, "AM": 0.75, "ST": 0.5, "CM": 0.35},
    "ST": {"ST": 1.0, "AM": 0.6, "W": 0.7},
}


def compatibility(player_pos: str, role: str) -> float:
    return _COMPAT.get(player_pos, {}).get(role, 0.15)


def slots(formation: Dict[str, int]):
    """Ordered list of (role, index) back-to-front for lineup building."""
    out = []
    if formation.get("GK"):
        out.append(("GK", 1))
    for role in OUTFIELD_ORDER:
        n = formation.get(role, 0)
        for i in range(1, n + 1):
            out.append((role, i))
    return out


ALL_NAMES = tuple(sorted(_FORMATIONS.keys()))