"""League engine (section 42 of the blueprint).

A deterministic league season: double round-robin, simulated match by match
with stable seeds.  Standings, form, top scorers and a season report are all
derived from real played matches — nothing is injected.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext
from football_sim.core.rng import RandomStream
from football_sim.teams import rotation
from football_sim.teams.team import Team
from football_sim.tournaments import scheduling


@dataclass
class LeagueStanding:
    idx: int
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    gf: int = 0
    ga: int = 0
    pts: int = 0
    form: List[int] = field(default_factory=list)

    def register(self, gf: int, ga: int) -> None:
        self.played += 1
        self.gf += gf
        self.ga += ga
        if gf > ga:
            self.won += 1
            self.pts += 3
            self.form.append(1)
        elif gf == ga:
            self.drawn += 1
            self.pts += 1
            self.form.append(0)
        else:
            self.lost += 1
            self.form.append(-1)
        if len(self.form) > 6:
            self.form.pop(0)


@dataclass
class MatchRecord:
    matchday: int
    home: int
    away: int
    score: Tuple[int, int]
    xg: Tuple[float, float]
    possession: Tuple[float, float]
    shots: Tuple[int, int]
    shots_on_target: Tuple[int, int]
    corners: Tuple[int, int]
    cards: Tuple[Tuple[int, int], Tuple[int, int]]     # (yellows, reds) per side
    goals_detail: List[Tuple[float, int, str, Optional[str]]]  # minute, team, scorer, assist


class League:
    def __init__(self, name: str, teams: List[Team], season: int = 1,
                 competition: str = "", two_legs: bool = True,
                 seed: int = 0, start_day: int = 0) -> None:
        if len(teams) % 2 != 0 and len(teams) not in (1, 2, 3):
            raise ValueError("League needs an even team count.")
        self.name = name
        self.teams = teams
        self.season = season
        self.competition = competition or name
        n = len(teams)
        self.fixtures = (scheduling.double_round_robin(n) if two_legs
                         else scheduling.round_robin_fixtures(n))
        self.standings = [LeagueStanding(i) for i in range(n)]
        self.results: Dict[str, MatchRecord] = {}
        self.matchday = 0
        self.start_day = start_day
        self._goals_detail: List[Tuple[float, int, str, Optional[str]]] = []
        # Clubs with continental commitments play the designated midweek
        # rounds, which is what compresses their turnarounds and feeds the
        # fixture-congestion model (see scheduling.fixture_day).
        ranked = sorted(range(n), key=lambda i: (-self.teams[i].reputation, i))
        self.european = set(ranked[:max(2, n // 4)])

    # ------------------------------------------------------------------
    def _fixture_day(self, md: int, team_idx: int) -> int:
        return scheduling.fixture_day(md, team_idx in self.european,
                                      self.start_day)

    # ------------------------------------------------------------------
    def play_matchday(self, md: int) -> List[MatchRecord]:
        recs: List[MatchRecord] = []
        for home, away in self.fixtures[md]:
            rec = self._play(home, away, md)
            recs.append(rec)
        self.matchday = md + 1
        for rec in recs:
            self.standings[rec.home].register(rec.score[0], rec.score[1])
            self.standings[rec.away].register(rec.score[1], rec.score[0])
            self.results[f"{rec.matchday}:{rec.home}-{rec.away}"] = rec
            self._goals_detail.extend(rec.goals_detail)
        return recs

    def _play(self, home_idx: int, away_idx: int, md: int) -> MatchRecord:
        home, away = self.teams[home_idx], self.teams[away_idx]
        seed = scheduling.match_seed(self.season, md, home_idx,
                                     away_idx, self.competition)
        ctx = MatchContext(competition=self.competition,
                           stage=f"Matchday {md + 1}",
                           importance=0.6, season=self.season)
        day = self._fixture_day(md, home_idx)
        rotation.prepare_fixture(home, ctx.importance, ctx.is_knockout,
                                 RandomStream(seed ^ (0x51A7 + home_idx)), day)
        rotation.prepare_fixture(away, ctx.importance, ctx.is_knockout,
                                 RandomStream(seed ^ (0x51A7 + away_idx)), day)
        match = Match(home, away, seed=seed, context=ctx)
        st = match.simulate(validate=False)
        rotation.release_fixture(home, day)
        rotation.release_fixture(away, day)

        cards_h = (st.yellows[0], st.reds[0])
        cards_a = (st.yellows[1], st.reds[1])
        goals: List[Tuple[float, int, str, Optional[str]]] = []
        for e in st.events:
            if e.type in ("GOAL", "PENALTY_GOAL"):
                goals.append((e.minute, e.team or 0, e.player or "?", e.secondary))

        return MatchRecord(
            matchday=md + 1, home=home_idx, away=away_idx,
            score=(st.score[0], st.score[1]),
            xg=(st.xg[0], st.xg[1]),
            possession=tuple(st.possession_percentage()),
            shots=(st.shots[0], st.shots[1]),
            shots_on_target=(st.shots_on_target[0], st.shots_on_target[1]),
            corners=(st.corners[0], st.corners[1]),
            cards=(cards_h, cards_a),
            goals_detail=goals)

    # ------------------------------------------------------------------
    def simulate(self, progress: Optional[callable] = None) -> None:
        for md in range(len(self.fixtures)):
            self.play_matchday(md)
            if progress:
                progress(md + 1, len(self.fixtures))

    # ------------------------------------------------------------------
    def table(self) -> List[LeagueStanding]:
        return sorted(self.standings,
                      key=lambda s: (-s.pts, -(s.gf - s.ga), -s.gf, s.idx))

    def standings_table(self) -> str:
        lines = [f"{self.name} {self.season}",
                 f"{'#':<3}{'Team':<16}{'P':>3}{'W':>4}{'D':>4}{'L':>4}"
                 f"{'GF':>5}{'GA':>5}{'GD':>5}{'Pts':>5}",
                 "-" * 50]
        for pos, s in enumerate(self.table(), 1):
            name = self.teams[s.idx].name or f"Team {s.idx + 1}"
            gd = s.gf - s.ga
            lines.append(f"{pos:<3}{name:<16}{s.played:>3}{s.won:>4}{s.drawn:>4}"
                         f"{s.lost:>4}{s.gf:>5}{s.ga:>5}{gd:>5}{s.pts:>5}")
        return "\n".join(lines)

    def top_scorers(self, n: int = 10) -> List[Tuple[str, int, str]]:
        tallies: Dict[Tuple[str, int], int] = {}
        for minute, team, player, _assist in self._goals_detail:
            key = (player, team)
            tallies[key] = tallies.get(key, 0) + 1
        rows = sorted(tallies.items(), key=lambda kv: -kv[1])
        return [(p, v, self.teams[t].name or "?")
                for (p, t), v in rows[:n]]

    def season_report(self) -> str:
        lines = [self.standings_table()]
        top = self.top_scorers(5)
        if top:
            lines.append("")
            lines.append("Top scorers:")
            for player, goals, team in top:
                lines.append(f"  {player:<24}{goals:>3}  ({team})")
        # survival / drama summary from actual results
        gs = [r.score for r in self.results.values()]
        if gs:
            total = sum(g[0] + g[1] for g in gs)
            avg = total / (len(gs) * 2)
            wins = sum(1 for g in gs if g[0] != g[1])
            draws = len(gs) - wins
            lines.append("")
            lines.append(f"Season: {len(gs) * 2:.0f} goals in {len(gs)} games "
                         f"({avg:.2f}/team/game), {wins} decided, {draws} draws.")
        return "\n".join(lines)

    def matchday_report(self) -> str:
        lines = [f"{self.name} - Matchday {self.matchday}"]
        for rec in sorted(self.results.values(),
                          key=lambda r: r.matchday, reverse=True)[:max(1, len(self.teams) // 2)]:
            hn = self.teams[rec.home].name or "?"
            an = self.teams[rec.away].name or "?"
            lines.append(f"  MD{rec.matchday:>2}  {hn} {rec.score[0]}-{rec.score[1]} {an}")
        return "\n".join(lines)