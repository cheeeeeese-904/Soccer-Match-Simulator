"""Multiseason world simulation (section 41 of the blueprint).

Owns teams, competitions and history; each season runs the league plus an
optional cup, then rolls finances, aging, a transfer window and records the
results.  Everything is deterministic from a top-level seed.

Realism improvements vs the simple base model:

* **Real-roster support.**  When ``roster_files`` is passed at
  construction, the world builder records the source roster files
  on ``self.roster_files`` so downstream code (transfer market,
  commentary) can detect that the world came from real data.

* **Robust fallback to the synthetic generator.**  If the
  ``roster_files`` is None, the world keeps working — it just
  generates the squads synthetically.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

from football_sim.core.rng import RandomStream
from football_sim.teams.team import Team
from football_sim.tournaments.cup import Cup
from football_sim.tournaments.league import League
from football_sim.tournaments import scheduling
from football_sim.world import finances
from football_sim.world.history import SeasonRecord, WorldHistory
from football_sim.world.transfers import TransferMarket


def _season_seed(base: int, season: int) -> int:
    return int(hashlib.md5(f"{base}:{season}".encode()).hexdigest()[:8], 16)


class WorldSim:
    def __init__(self, teams: List[Team], seed: int = 1234,
                 league_name: str = "Premier",
                 cup_name: Optional[str] = "Champions Cup",
                 season: int = 1,
                 roster_files: Optional[List[str]] = None) -> None:
        self.teams = teams
        self.base_seed = seed
        self.league_name = league_name
        self.cup_name = cup_name
        self.season = season
        self.history = WorldHistory()
        self.transfers: List = []
        # When set, records that the world was built from real-roster
        # files.  Downstream code (transfer market, audit) can use
        # this to prefer real names for replacements.
        self.roster_files = list(roster_files) if roster_files else []

    # ------------------------------------------------------------------
    def _league(self) -> League:
        return League(self.league_name, self.teams, season=self.season,
                      competition=self.league_name,
                      seed=_season_seed(self.base_seed, self.season))

    def _cup(self, start_day: int = 0) -> Optional[Cup]:
        if not self.cup_name or len(self.teams) < 4:
            return None
        return Cup(self.cup_name, self.teams, season=self.season,
                   seed=_season_seed(self.base_seed, self.season) ^ 0xC0FFEE,
                   with_group_stage=len(self.teams) >= 12,
                   start_day=start_day)

    # ------------------------------------------------------------------
    def play_season(self) -> dict:
        for t in self.teams:
            # A season boundary: drop the previous season's fixture history so
            # the opener is a fresh, fully-rested fixture (no phantom 0-day
            # turnaround inherited from the final matchday of last season).
            # The cup later re-uses *this* season's accumulated history.
            t.begin_season()
            t.reset_match_state()
        league = self._league()
        league.simulate()
        # the cup carries on where the league calendar left off, so the
        # turnaround a team gets between the two is a real one
        cup = self._cup(scheduling.league_end(len(league.fixtures)))
        if cup:
            cup.run()
        self._apply_finances(league)
        standings = self._records_from_league(league)
        champions = [league.teams[league.standings[0].idx].name]
        ts = league.top_scorers(1)
        top_scorer = (ts[0][0], ts[0][1]) if ts else None
        if cup and cup.champion is not None:
            champions.append(cup.champion.name)
            self.history.join_trophy(cup.champion.team_id, self.season, cup.name)
        self.history.record_season(self.season, standings, champions, top_scorer)
        self._aging()
        market = TransferMarket(rng=RandomStream(_season_seed(self.base_seed, self.season) ^ 0xBADF00D),
                                season=self.season)
        market.run(self.teams, window="summer")
        self.transfers.extend(market.transfers)
        summary = {"season": self.season,
                   "champion": league.teams[league.table()[0].idx].name
                   if league.table() else None,
                   "cup_winner": cup.champion.name if cup and cup.champion else None,
                   "top_scorer": top_scorer,
                   "transfers": len(market.transfers)}
        self.season += 1
        return summary

    # ------------------------------------------------------------------
    def _apply_finances(self, league: League) -> None:
        n = len(league.standings)
        for i, row in enumerate(sorted(league.standings, key=lambda s: s.idx)):
            team = league.teams[row.idx]
            home_games = round(row.played / 2)
            team.money += finances.matchday_income(team) * home_games
            team.money += finances.prize_money(i + 1, n)
            team.money -= finances.annual_wage_bill(team)

    def _records_from_league(self, league: League) -> List[SeasonRecord]:
        rows = []
        n = len(league.standings)
        for i, row in enumerate(league.table()):
            team = league.teams[row.idx]
            rec = SeasonRecord(team=team.name, season=self.season, league_pos=i + 1,
                               league_teams=n, won=row.won, drawn=row.drawn, lost=row.lost,
                               goals_for=row.gf, goals_against=row.ga, points=row.pts)
            rows.append(rec)
        return rows

    # ------------------------------------------------------------------
    def _aging(self) -> None:
        """Age curve: young improve until ~26, then slowly decline; retirements."""
        for team in self.teams:
            for p in team.squad:
                p.age += 1
                if p.age <= 26:
                    delta = 0.6
                elif p.age <= 30:
                    delta = -0.3
                else:
                    delta = -0.8
                if p.age >= 37:
                    team.squad.remove(p)
                    continue
                for k, v in p.attributes.items():
                    p.attributes[k] = round(max(1.0, min(99.0, v + delta * 0.4)), 1)

    # ------------------------------------------------------------------
    def season_report(self) -> str:
        season = self.season - 1 if self.seasons_played() else self.season
        line = []
        row = self.history.seasons[-1] if self.history.seasons else None
        if row:
            line.append(f"Season {row['season']}")
            line.append(f"  Champions: {', '.join(row['champions']) or '-'}")
            if row["top_scorer"]:
                name, goals = row["top_scorer"]
                line.append(f"  Top scorer: {name} ({goals})")
        line.append(f"Currently in season {self.season}")
        return "\n".join(line)

    def seasons_played(self) -> int:
        return len(self.history.seasons)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "teams": [t.to_dict() for t in self.teams],
            "seed": self.base_seed, "league_name": self.league_name,
            "cup_name": self.cup_name, "season": self.season,
            "history": self.history.to_dict(),
            "transfers": [t.__dict__ for t in self.transfers],
            "roster_files": list(self.roster_files),
        }

    @staticmethod
    def from_dict(d: dict) -> "WorldSim":
        teams = [Team.from_dict(td) for td in d["teams"]]
        ws = WorldSim(teams, seed=d["seed"], league_name=d.get("league_name", "Premier"),
                      cup_name=d.get("cup_name"), season=d["season"],
                      roster_files=d.get("roster_files", []))
        ws.history = WorldHistory.from_dict(d["history"])
        ws.transfers = d.get("transfers", [])
        return ws
