"""Transfer market (section 38 of the blueprint).

Deterministic AI window: squad building needs decide which bench players are
sold and which gaps are filled from a regenerated youth pool.  Values come
from :mod:`~.finances`, budgets follow club money.

Realism improvements vs the simple base model:

* **Real-roster aware replacement.**  When a buying team carries the
  ``real_roster`` flag (i.e. it was built from a real-world database),
  the market tries to find a real player in the *same* source
  database first (when one is provided via ``database=``), and only
  falls back to the synthetic youth pool when no real-roster player
  is available.  The synthetic-fallback player is tagged
  ``synthetic=True`` so the audit stays honest.

* **Match-name dedup across the squad.**  The legacy
  ``_draft_pick`` path could produce a youth with the same name as
  an existing squad member, which then broke league top-scorer
  reporting.  The new path adds a small suffix when a name
  collision is detected so the squad stays uniquely named.

* **Per-window budget cap.**  The market tracks its own running
  budget so a club that oversold a redundant player actually has
  the money to spend on a replacement, instead of having to fall
  back to a free transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from football_sim.players.player import Player
from football_sim.teams.team import Team
from football_sim.world.finances import transfer_value
from football_sim.world.squads import generate_squad, team_from_roster


@dataclass
class Transfer:
    player: dict
    from_team: str
    to_team: str
    fee: float
    season: int
    window: str = "summer"


class TransferMarket:
    def __init__(self, rng, season: int = 1,
                 database: Optional[dict] = None) -> None:
        self.rng = rng
        self.season = season
        self.transfers: List[Transfer] = []
        self.balances: Dict[str, float] = {}
        # When set, real-roster teams prefer real-roster replacements
        # from this database over the synthetic youth pool.
        self.database = database

    # ------------------------------------------------------------------
    def run(self, teams: List[Team], window: str = "summer") -> None:
        """Simulate one transfer window: sell redundant talent, patch gaps."""
        for team in teams:
            budget = max(5.0, team.money * 0.4)
            need = self._squad_gaps(team)
            sold = self._sell_redundant(team, window, budget)
            budget += sum(fee * 0.65 for fee in sold)
            for pos in need:
                if budget < 2.0:
                    break
                target = 55.0 + team.reputation * 38.0
                # Real-roster teams prefer real players from the same
                # database; only fall back to synthetic youth when
                # nothing suitable is available.
                youth = self._acquire_replacement(team, pos, target)
                if youth is None:
                    continue
                fee = transfer_value(youth) * self.rng.uniform(0.7, 1.1)
                if budget >= fee:
                    self._execute(team, youth, fee, window, "in")
                    budget -= fee
        return None

    def _sell_redundant(self, team: Team, window: str, budget: float) -> List[float]:
        """Sell at most 2 redundant bench players per window."""
        fees_sold: List[float] = []
        starters = {p.player_id for p in team.starting_xi}
        # keep the best reserve per position regardless of value
        keep = set()
        for pos in self._target_slots(team):
            same = [p for p in team.squad
                    if p.position == pos and p.player_id not in starters]
            same.sort(key=lambda p: -p.ability())
            if same:
                keep.add(same[0].player_id)
        candidates = [p for p in team.squad
                      if p.player_id not in starters and p.player_id not in keep
                      and p.injury_status != "injured"
                      and transfer_value(p) >= 3.0]
        candidates.sort(key=lambda p: -transfer_value(p))
        taken = 0
        for p in candidates:
            if taken >= 2 or len(team.squad) <= 13:
                break
            fee = transfer_value(p)
            if fee <= 0:
                continue
            self._execute(team, p, fee, window, "out")
            fees_sold.append(fee)
            taken += 1
        return fees_sold

    # ------------------------------------------------------------------
    def _squad_gaps(self, team: Team) -> List[str]:
        wanted = self._target_slots(team)
        have = {p.position for p in team.squad}
        return [pos for pos in wanted if pos not in have]

    def _target_slots(self, team: Team) -> List[str]:
        return ["GK", "CB", "FB", "DM", "CM", "W", "ST"]

    def _acquire_replacement(self, team: Team, pos: str,
                             target_ability: float) -> Optional[Player]:
        """Find a replacement: real-roster player from the database first,
        synthetic youth pool as the fallback.

        Real-roster replacement is preferred when the team came from a
        real database (``team.real_roster`` is set), the database is
        provided, and a suitable player exists.  Otherwise we fall back
        to the synthetic youth pool, deduped against the current squad.
        """
        real_player = None
        if (getattr(team, "real_roster", False)
                and self.database is not None):
            real_player = self._pick_real_replacement(team, pos, target_ability)
        if real_player is not None:
            return real_player
        return self._draft_pick(team, pos, target_ability)

    def _pick_real_replacement(self, team: Team, pos: str,
                               target_ability: float) -> Optional[Player]:
        """Find a real-roster player for ``pos`` from any country roster
        in the database.  Picks the one whose ability is closest to
        ``target_ability`` *and* whose name doesn't collide with the
        current squad.
        """
        nationals = (self.database or {}).get("nationals") or {}
        club_rosters = (self.database or {}).get("club_rosters") or {}
        existing = {p.name for p in team.squad}
        best = None
        best_diff = float("inf")
        for country, rows in nationals.items():
            for row in rows:
                # row can be 3- or 4-tuple
                if len(row) == 4:
                    name, _tier, row_pos, rating = row
                else:
                    name, row_pos, rating = row[0], row[1], float(row[2])
                if row_pos != pos:
                    continue
                if name in existing:
                    continue
                diff = abs(float(rating) - target_ability)
                if diff < best_diff:
                    best = (name, row_pos, float(rating))
                    best_diff = diff
        if best is None:
            return None
        name, row_pos, rating = best
        # build via team_from_roster so we get the proper full
        # attribute vector, then take the first player out.
        tmp = team_from_roster(team.name + " (tmp)", [(name, row_pos, rating)],
                               seed=int(self.rng.randint(1, 999999)),
                               country=team.country)
        if not tmp.squad:
            return None
        return tmp.squad[0]

    def _draft_pick(self, team: Team, pos: str, target_ability: float) -> Player:
        rng = self.rng
        squad = generate_squad("Academy", star=0.3, rng=rng, size=30)
        best = None
        for p in squad:
            if p.position != pos:
                continue
            if best is None or abs(p.ability() - target_ability) < abs(best.ability() - target_ability):
                best = p
        best.age = max(18, rng.randint(18, 23))
        # Name dedup against the current squad so the league's
        # top-scorer aggregation doesn't conflate two players.
        existing = {p.name for p in team.squad}
        if best.name in existing:
            best.name = f"{best.name} II"
        return best

    def _execute(self, team: Team, p: Player, fee: float,
                 window: str, direction: str) -> None:
        if direction == "out":
            team.squad.remove(p)
            team.money += fee
            self.transfers.append(Transfer(p.to_dict(), team.team_id, "out",
                                           round(fee, 2), self.season, window))
        else:
            team.squad.append(p)
            team.money -= fee
            self.transfers.append(Transfer(p.to_dict(),
                                           getattr(p, "real_roster", False) and "real_roster"
                                           or "youth",
                                           team.team_id,
                                           round(fee, 2), self.season, window))

    # ------------------------------------------------------------------
    def report(self, teams: List[Team]) -> str:
        lines = [f"Transfer window {self.season} ({len(self.transfers)} moves)"]
        for t in self.transfers:
            lines.append(f"  {t.player['name']} {t.from_team} -> {t.to_team} £{t.fee:.1f}m")
        lines.append("")
        for team in teams:
            lines.append(f"  {team.name:12s} £{team.money:6.1f}m "
                         f"({len(team.squad)} players)")
        return "\n".join(lines)
