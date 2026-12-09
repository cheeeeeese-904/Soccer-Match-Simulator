"""Group stage (section 42 of the blueprint).

Teams are drawn into groups (seeded pots), each group plays a single
round-robin, and the top teams advance to the knockout rounds that follow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.teams.team import Team
from football_sim.tournaments import scheduling
from football_sim.tournaments.league import League, LeagueStanding


class Group:

    def __init__(self, idx: int, teams: List[Team], season: int = 1,
                 competition: str = "", start_day: int = 0) -> None:
        self.idx = idx
        self.name = f"Group {chr(65 + idx)}"
        self.teams = teams
        self.league = League(self.name, teams, season=season,
                             competition=competition, two_legs=False,
                             start_day=start_day)

    def play(self) -> None:
        self.league.simulate()

    def table(self) -> str:
        return self.league.standings_table()


class GroupStage:

    def __init__(self, teams: List[Team], groups: int = 2,
                 qualify_per_group: int = 2, season: int = 1,
                 competition: str = "", seed: int = 0,
                 start_day: int = 0) -> None:
        if len(teams) % groups != 0:
            raise ValueError("Teams must split evenly into groups.")
        self.teams = teams
        self.competition = competition
        self.seed = seed
        self.start_day = start_day
        # Stored, not ignored: callers used to pass a qualify count that the
        # engine silently dropped back to the hard-coded default of 2.
        self.qualify_per_group = qualify_per_group
        self.groups: List[Group] = []
        drawn = scheduling.group_pots(list(range(len(teams))), groups, seed)
        for g in range(groups):
            grp = [teams[i] for i in sorted(drawn[g])]
            self.groups.append(Group(g, grp, season=season,
                                     competition=competition, start_day=start_day))

    def play(self) -> None:
        for g in self.groups:
            g.play()

    def advance(self, qualify: Optional[int] = None) -> List[Team]:
        """Return qualified teams in seeded order (group winners first)."""
        q = qualify if qualify is not None else self.qualify_per_group
        out: List[Team] = []
        for g in self.groups:
            table = g.league.table()
            out.extend(g.teams[s.idx] for s in table[:q])
        return out

    def tables(self) -> str:
        return "\n\n".join(g.table() for g in self.groups)