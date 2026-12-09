"""Cup tournament (section 42 of the blueprint).

Optional group stage feeding a knockout bracket, used for continental-style
competitions or standalone domestic cups.  Wires :mod:`~.groups` and
:mod:`~.knockout` together and keeps the result history.
"""

from __future__ import annotations

from typing import List, Optional

from football_sim.teams.team import Team
from football_sim.tournaments import scheduling
from football_sim.tournaments import groups as groups_mod
from football_sim.tournaments.knockout import KnockoutBracket


class Cup:
    def __init__(self, name: str, teams: List[Team], season: int = 1,
                 seed: int = 0, with_group_stage: bool = False,
                 groups: int = 2, start_day: int = 0) -> None:
        self.name = name
        self.teams = teams
        self.season = season
        self.seed = seed
        self.with_group_stage = with_group_stage
        self.start_day = start_day
        self.group_stage: Optional[groups_mod.GroupStage] = None
        self.bracket: Optional[KnockoutBracket] = None
        self.champion: Optional[Team] = None

    def run(self) -> "Cup":
        field = self.teams
        # every phase starts a short midweek-style turnaround after the one
        # before it, so no club is ever asked to play two games in a week
        group_start = self.start_day + scheduling.CUP_ROUND_DAYS
        start_day = group_start + scheduling.CUP_ROUND_DAYS
        if self.with_group_stage:
            self.group_stage = groups_mod.GroupStage(
                self.teams, groups=self._group_count(),
                competition=self.name, season=self.season, seed=self.seed,
                start_day=group_start)
            self.group_stage.play()
            field = self.group_stage.advance()
            start_day = (scheduling.league_end(self._group_matchdays(), group_start)
                         + scheduling.CUP_ROUND_DAYS)
        self.bracket = KnockoutBracket(field, competition=self.name,
                                       season=self.season, seed=self.seed,
                                       start_day=start_day)
        self.bracket.run()
        self.champion = self.bracket.champion
        return self

    def _group_matchdays(self) -> int:
        """Matchdays the longest group needed (byes make this uneven)."""
        if self.group_stage is None:
            return 0
        return max((len(g.league.fixtures) for g in self.group_stage.groups),
                   default=0)

    def _group_count(self) -> int:
        n = len(self.teams)
        # prefer compact 4-team groups so big fields get a real group stage
        for g in (8, 6, 4, 2):
            if n % g == 0 and 3 <= n // g <= 5:
                return g
        for g in (4, 2):
            if n % g == 0:
                return g
        return 2

    def report(self) -> str:
        lines = []
        if self.group_stage:
            lines.append(self.group_stage.tables())
            lines.append("")
            qualified = "  ".join(t.name for t in self.group_stage.advance())
            lines.append(f"Advanced: {qualified}")
            lines.append("")
        if self.bracket:
            lines.append(self.bracket.report())
        return "\n".join(lines)