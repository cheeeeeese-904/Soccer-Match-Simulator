"""World history & club records (section 39 of the blueprint).

One line per (team, season): where they finished, what silverware arrived,
plus league-level champions and golden boot archives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.teams.team import Team


@dataclass
class SeasonRecord:
    team: str
    season: int
    league_pos: int = 0
    league_teams: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0
    cup_wins: int = 0
    trophies: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"team": self.team, "season": self.season,
                "league_pos": self.league_pos, "league_teams": self.league_teams,
                "won": self.won, "drawn": self.drawn, "lost": self.lost,
                "goals_for": self.goals_for, "goals_against": self.goals_against,
                "points": self.points, "cup_wins": self.cup_wins,
                "trophies": list(self.trophies)}

    @staticmethod
    def from_dict(d: dict) -> "SeasonRecord":
        return SeasonRecord(**d)


class WorldHistory:
    def __init__(self) -> None:
        self.records: Dict[Tuple[str, int], SeasonRecord] = {}
        self.seasons: List[dict] = []          # per season: champions, golden boot

    # ------------------------------------------------------------------
    def record_season(self, season: int, league_standings: List[SeasonRecord],
                      champions: List[str], top_scorer: Optional[Tuple[str, int]]) -> None:
        for rec in league_standings:
            self.records[(rec.team, rec.season)] = rec
        self.seasons.append({
            "season": season,
            "champions": list(champions),
            "top_scorer": list(top_scorer) if top_scorer else None,
        })

    def join_trophy(self, team_id: str, season: int, trophy: str) -> None:
        rec = self.records.get((team_id, season))
        if rec is None:
            rec = SeasonRecord(team=team_id, season=season)
            self.records[(team_id, season)] = rec
        rec.cup_wins += 1
        rec.trophies.append(trophy)

    # ------------------------------------------------------------------
    def club_line(self, team_id: str, season: int) -> Optional[SeasonRecord]:
        return self.records.get((team_id, season))

    def club_history(self, team_id: str, n: Optional[int] = None) -> List[SeasonRecord]:
        rows = [r for (tid, _s), r in self.records.items() if tid == team_id]
        rows.sort(key=lambda r: r.season)
        return rows[-n:] if n else rows

    def champions(self) -> List[str]:
        return [t for row in self.seasons for t in row["champions"]]

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "records": [r.to_dict() for r in self.records.values()],
            "seasons": self.seasons,
        }

    @staticmethod
    def from_dict(d: dict) -> "WorldHistory":
        wh = WorldHistory()
        for rd in d.get("records", []):
            rec = SeasonRecord.from_dict(rd)
            wh.records[(rec.team, rec.season)] = rec
        wh.seasons = [dict(s) for s in d.get("seasons", [])]
        return wh