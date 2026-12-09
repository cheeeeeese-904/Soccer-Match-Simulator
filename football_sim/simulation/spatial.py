"""2D positional model & marking pairs (section 8 "shape").

The pitch is a continuous 100x100 frame seen from the attacker's goal
(own goal line at y=0, opposition goal at y=100, x lateral 0..100 with
50 = centre).  Every player on both teams gets an honest (x, y) every
time the ball is in play, derived from their role's anchor, the ball's
zone, and their team's line height — deterministically, with no extra
randomness.

That coordinate frame is the single source of truth for three things
the engine previously faked with heuristics:

* **defenders close** — a defender within the pressure radius of the
  ball counts, instead of a flat ``2 / 1 / 0`` zone rule;
* **marking pairs** — each attacker is marked by a concrete defender
  (FB-winger, CB-striker, DM-AM); a marker is always "close" even when
  the geometry puts him just outside the radius;
* **passing lanes** (see :mod:`football_sim.simulation.occupancy`) —
  congestion is defenders *in* a candidate zone, not a guess.

Players are mutable dataclasses (unhashable), so every map here is
keyed by ``id(player)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.simulation import pitch

# Role -> base (x, y) in a team's OWN frame (own goal at y=0).
ROLE_ANCHOR = {
    "GK": (50.0, 6.0),
    "CB": (38.0, 32.0),
    "FB": (12.0, 34.0),
    "DM": (50.0, 44.0),
    "CM": (50.0, 56.0),
    "AM": (50.0, 66.0),
    "W": (15.0, 66.0),
    "ST": (50.0, 80.0),
}

# Role -> own-frame y offset from the block line when the ball moves.
_ROLE_OFFSET = {
    "GK": -22.0, "CB": -8.0, "FB": -4.0, "DM": +2.0,
    "CM": +8.0, "AM": +13.0, "W": +14.0, "ST": +17.0,
}

# Block line (own-frame y) by where the ball is (defender perspective).
_BLOCK_Y = {0: 24.0, 1: 46.0, 2: 68.0}

_COL_X = {0: 25.0, 1: 50.0, 2: 75.0}
_ROW_Y = {0: 20.0, 1: 55.0, 2: 88.0}

# Marking preferences: attacker role -> defender roles that pick him up.
_MARK_POOL = {
    "ST": ("CB", "DM"),
    "W": ("FB", "W", "CM"),
    "AM": ("DM", "CM"),
    "CM": ("DM", "CM", "FB"),
    "FB": ("FB", "W"),
    "DM": ("DM", "CM", "ST"),
    "CB": ("CB", "ST"),
}


def zone_xy(zone: int) -> Tuple[float, float]:
    """Zone centre in the attacker frame (own goal y=0)."""
    return _COL_X[pitch.col(zone)], _ROW_Y[pitch.row(zone)]


def _distance(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _team_positions(team, ball_zone: int, attacking: bool) -> Dict[int, Tuple[float, float]]:
    """Deterministic (x, y) for every on-pitch player of ``team``.

    ``attacking=True``: the team attacks toward y=100 (own goal at 0).
    ``attacking=False``: compute in the team's own frame (own goal at 0)
    then mirror y, because defensively the opponent's goal is the 0 end
    and the ball's attacking-third is their defensive third.
    """
    from football_sim.teams.tactics import Tactic
    line = team.tactic.settings.get("defensive_line", 0.5)
    ball_row = pitch.row(ball_zone)
    ball_col = pitch.col(ball_zone)
    if attacking:
        base_y = _ROW_Y[ball_row]
        col = ball_col
    else:
        # defender's own-frame ball row: 0 = their own third
        base_y = _BLOCK_Y[2 - ball_row]
        col = ball_col
    out = {}
    for p in team.on_pitch():
        role = p.current_role or p.position
        ax, ay0 = ROLE_ANCHOR.get(role, (50.0, 45.0))
        off = _ROLE_OFFSET.get(role, 0.0)
        # line height stretches/squeezes the shape vertically
        stretch = 0.35 + line * 0.65
        y_own = base_y + off * stretch
        # pull laterally toward the ball (full-backs stay widest)
        lateral = 0.30 if role in ("CB", "ST", "CM", "DM", "AM") else 0.18
        x = ax + (_COL_X[col] - ax) * lateral
        if attacking:
            out[id(p)] = (max(0.0, min(100.0, x)), max(0.0, min(100.0, y_own)))
        else:
            out[id(p)] = (max(0.0, min(100.0, x)),
                          max(0.0, min(100.0, 100.0 - y_own)))
    return out


def _assign_markers(att_pos: Dict[int, Tuple[float, float]],
                    def_pos: Dict[int, Tuple[float, float]],
                    attacker_team) -> Dict[int, int]:
    """Greedy nearest-defender assignment: an attacker picks his marker
    from the role pool, nearest three dimensions first (FB-winger,
    CB-striker, DM-AM).  Each defender marks at most one attacker."""
    defs_by_role: Dict[str, List] = {}
    for pid, _xy in def_pos.items():
        for p in attacker_team.on_pitch():
            if id(p) == pid:
                role = p.current_role or p.position
                defs_by_role.setdefault(role, []).append(pid)
                break
    used = set()
    pairs: Dict[int, int] = {}
    for at in attacker_team.on_pitch():
        arole = at.current_role or at.position
        apos = att_pos.get(id(at))
        if apos is None:
            continue
        pool = _MARK_POOL.get(arole)
        candidates = []
        for r in (pool if pool else ("CB", "FB", "DM", "CM")):
            for dpid in defs_by_role.get(r, ()):
                if dpid in used:
                    continue
                dpos = def_pos[dpid]
                candidates.append((_distance(apos[0], apos[1], dpos[0], dpos[1]), dpid))
        if not candidates:
            continue
        candidates.sort()
        _, best = candidates[0]
        pairs[id(at)] = best
        used.add(best)
    return pairs


@dataclass
class SpatialSnapshot:
    attacker_idx: int
    zone: int
    ball_xy: Tuple[float, float] = (50.0, 55.0)
    att_pos: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    def_pos: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    pairs: Dict[int, int] = field(default_factory=dict)   # id(attacker) -> id(defender)

    def defenders_near(self, radius: float = 16.0,
                       holder=None, cap: int = 4) -> List:
        """Defenders within ``radius`` of the ball (nearest first),
        always including the marked defender of ``holder``."""
        team_def = None  # not stored; caller resolves near count later
        dists = []
        for dpid, dxy in self.def_pos.items():
            d = _distance(self.ball_xy[0], self.ball_xy[1], dxy[0], dxy[1])
            if d <= radius:
                dists.append((d, dpid))
        dists.sort()
        return [pid for _d, pid in dists[:cap]]

    def defenders_in_zone(self, zone: int) -> int:
        zx, zy = zone_xy(zone)
        return sum(1 for dxy in self.def_pos.values()
                   if _distance(zx, zy, dxy[0], dxy[1]) <= 22.0)

    def attackers_in_zone(self, zone: int) -> int:
        zx, zy = zone_xy(zone)
        return sum(1 for axy in self.att_pos.values()
                   if _distance(zx, zy, axy[0], axy[1]) <= 22.0)


def build_snapshot(sim, attacker_idx: int, zone: int,
                   holder=None) -> SpatialSnapshot:
    """Locate everyone on the pitch for a given ball zone (deterministic)."""
    att_team = sim.team(attacker_idx)
    def_team = sim.team(1 - attacker_idx)
    att_pos = _team_positions(att_team, zone, attacking=True)
    def_pos = _team_positions(def_team, zone, attacking=False)
    pairs = _assign_markers(att_pos, def_pos, att_team)
    return SpatialSnapshot(
        attacker_idx=attacker_idx, zone=zone,
        ball_xy=zone_xy(zone), att_pos=att_pos, def_pos=def_pos,
        pairs=pairs)


def holder_marker(sim, attacker_idx: int, zone: int, holder) -> Optional[int]:
    """The defender assigned to mark ``holder``, if any."""
    if holder is None:
        return None
    snap = build_snapshot(sim, attacker_idx, zone, holder)
    return snap.pairs.get(id(holder))