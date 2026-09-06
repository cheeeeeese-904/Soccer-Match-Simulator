"""Transfer market (section 38 of the blueprint).

Deterministic AI window: squad building needs decide which bench players are
sold and which gaps are filled from a regenerated youth pool.  Values come
from :mod:`~.finances`, budgets follow club money.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from football_sim.players.player import Player
from football_sim.teams.team import Team
from football_sim.world.finances import transfer_value
from football_sim.world.squads import generate_squad


@dataclass
class Transfer:
    player: dict
    from_team: str
    to_team: str
    fee: float
    season: int
    window: str = "summer"


class TransferMarket:
    def __init__(self, rng, season: int = 1):
        self.rng = rng
        self.season = season
        self.transfers: List[Transfer] = []
        self.balances: Dict[str, float] = {}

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
                youth = self._draft_pick(pos, target)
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

    def _draft_pick(self, pos: str, target_ability: float) -> Player:
        rng = self.rng
        squad = generate_squad("Academy", star=0.3, rng=rng, size=30)
        best = None
        for p in squad:
            if p.position != pos:
                continue
            if best is None or abs(p.ability() - target_ability) < abs(best.ability() - target_ability):
                best = p
        best.age = max(18, rng.randint(18, 23))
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
            self.transfers.append(Transfer(p.to_dict(), "youth", team.team_id,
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