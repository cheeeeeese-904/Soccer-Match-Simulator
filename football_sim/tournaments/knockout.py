"""Knockout bracket (section 42 of the blueprint).

Single-elimination tie simulation: each tie is a real match with extra time
and penalties when level (the engine handles that via ``MatchContext``).
Winners advance in bracket order; losers are eliminated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext
from football_sim.core.rng import RandomStream
from football_sim.teams import rotation
from football_sim.teams.team import Team
from football_sim.tournaments import scheduling


@dataclass
class Tie:
    round_no: int
    home: Optional[Team]
    away: Optional[Team]
    stage: str = ""

    def is_bye(self) -> bool:
        return self.home is None or self.away is None

    def play(self, season: int, competition: str, seed: int,
             importance: float = 1.0, day: Optional[int] = None) -> "MatchResult":
        if self.is_bye():
            return MatchResult(tie=self, state=None)
        home, away = self.home, self.away
        ctx = MatchContext(competition=competition, stage=self.stage,
                           is_knockout=True, importance=importance,
                           tournament_rule="penalties", season=season)
        # Knockout ties never rotate, but the rest the team carries into the
        # tie from its league schedule still applies.
        rotation.prepare_fixture(home, ctx.importance, ctx.is_knockout,
                                 RandomStream(seed ^ 0x51A7), day)
        rotation.prepare_fixture(away, ctx.importance, ctx.is_knockout,
                                 RandomStream(seed ^ (0x51A7 + 1)), day)
        match = Match(home, away, seed=seed, context=ctx)
        st = match.simulate(validate=False)
        rotation.release_fixture(home, day)
        rotation.release_fixture(away, day)
        return MatchResult(tie=self, state=st)


@dataclass
class MatchResult:
    tie: Tie
    state: object

    @property
    def winner(self) -> Optional[Team]:
        if self.tie.is_bye():
            return self.tie.home or self.tie.away
        team0 = self.tie.home
        w = self.state.winner
        if w is None:
            return None
        return team0 if w == 0 else self.tie.away

    @property
    def score(self) -> str:
        if self.tie.is_bye():
            return "w/o"
        s = self.state
        sc = f"{s.score[0]}-{s.score[1]}"
        if s.shootout_score is not None:
            sc += f" (pens {s.shootout_score[0]}-{s.shootout_score[1]})"
        elif s.extra_time_played:
            sc += " aet"
        return sc


class KnockoutBracket:

    def __init__(self, teams: List[Team], competition: str = "Cup",
                 season: int = 1, seed: int = 0, start_day: int = 0) -> None:
        if len(teams) < 2:
            raise ValueError("Knockout needs at least two teams.")
        self.teams = list(teams)
        self.competition = competition
        self.season = season
        self.seed = seed
        self.start_day = start_day
        self.rounds: List[List[MatchResult]] = []
        self.stages = ("Round of 32", "Round of 16", "Quarter-finals",
                       "Semi-finals", "Final")
        self.champion: Optional[Team] = None
        self._losers: List[Team] = []

    @staticmethod
    def _power_of_two(n: int) -> int:
        p = 1
        while p < n:
            p *= 2
        return p

    def run(self) -> "KnockoutBracket":
        order = scheduling.knockout_seeds(len(self.teams), self.seed)
        ordered = [self.teams[i] for i in order]
        p = self._power_of_two(len(ordered))
        byes = p - len(ordered)
        pool: List[Optional[Team]] = []
        it = iter(ordered)
        for k in range(p):
            if k < 2 * byes and k % 2 == 1:
                pool.append(None)           # top seeds draw the byes
            else:
                pool.append(next(it))
        rnd = 1
        while len([t for t in pool if t is not None]) >= 2:
            alive = len([t for t in pool if t is not None])
            stage = self._stage_label(alive)
            results: List[MatchResult] = []
            winners: List[Team] = []
            for i in range(0, len(pool), 2):
                home, away = pool[i], pool[i + 1]
                tie = Tie(rnd, home, away, stage=stage)
                seed = self._tie_seed(rnd, i)
                res = tie.play(self.season, self.competition, seed,
                               day=scheduling.cup_day(rnd, self.start_day))
                results.append(res)
                w = res.winner
                if w is None:
                    w = home if home is not None else away
                if home is not None and away is not None:
                    self._losers.append(away if w is home else home)
                winners.append(w)
                if alive == 2:
                    self.champion = w
            self.rounds.append(results)
            pool = winners
            rnd += 1
        return self

    def _stage_index(self, n: int) -> int:
        # n power of 2 -> index from final backwards
        idx = 0
        while n > 2:
            n //= 2
            idx += 1
        return len(self.stages) - 1 - idx

    @staticmethod
    def _stage_label(alive: int) -> str:
        """Human label for the round with ``alive`` teams left.

        Computed from the field size rather than a fixed five-entry list, so
        a 64- or 128-team bracket no longer collapses every early round into
        "Round of 32".
        """
        if alive <= 2:
            return "Final"
        if alive == 4:
            return "Semi-finals"
        if alive == 8:
            return "Quarter-finals"
        return f"Round of {alive}"

    def _tie_seed(self, rnd: int, i: int) -> int:
        base = scheduling.match_seed(self.season, rnd * 100 + i, i, i + 1,
                                     self.competition)
        return (base + self.seed) & 0x7FFFFFFF

    # ------------------------------------------------------------------
    def report(self) -> str:
        lines = [f"{self.competition} {self.season}"]
        for results in self.rounds:
            stage = results[0].tie.stage if results else ""
            lines.append("")
            lines.append(stage)
            for r in results:
                def nm(t):
                    return t.name if t is not None else "(bye)"
                h = nm(r.tie.home)
                away = nm(r.tie.away)
                line = f"  {h} {r.score} {away}"
                if r.winner is not None:
                    line += f"   ({r.winner.name} advance)"
                lines.append(line)
        champ = self.champion.name if self.champion else "?"
        lines.append("")
        lines.append(f"Champions: {champ}")
        return "\n".join(lines)