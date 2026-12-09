"""Shared helpers for the testing suite."""

from __future__ import annotations

from typing import List, Optional, Tuple

from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext
from football_sim.teams.team import Team
from football_sim.world.squads import make_team

STYLES = ["gegenpress", "possession", "counter_attacking", "tiki_taka", "direct"]


def make_pair(seed: int = 1, home_star: float = 0.65, away_star: float = 0.65,
              home_style: str = "possession", away_style: str = "gegenpress") -> Tuple[Team, Team]:
    return (make_team("Alpha United", star=home_star, style=home_style, seed=seed * 3 + 1),
            make_team("Beta Rovers", star=away_star, style=away_style, seed=seed * 3 + 2))


def play(seed: int, home: Team, away: Team,
         knockout: bool = False, validate: bool = True,
         finalize: bool = True) -> Match:
    ctx = MatchContext(competition="Test League", importance=0.6)
    if knockout:
        ctx = MatchContext(competition="Test Cup", importance=0.9,
                           is_knockout=True, tournament_rule="penalties")
    m = Match(home, away, context=ctx, seed=seed * 7 + 13)
    m.simulate(validate=validate, finalize=finalize)
    return m


def play_many(count: int, seed_base: int = 100,
              home_reputation: float = 0.65, away_reputation: float = 0.65,
              validate: bool = True, finalize: bool = False,
              knockout: bool = False) -> List[Match]:
    out = []
    for i in range(count):
        h, a = make_pair(seed_base + i,
                         home_star=home_reputation, away_star=away_reputation,
                         home_style=STYLES[i % len(STYLES)],
                         away_style=STYLES[(i + 1) % len(STYLES)])
        out.append(play(seed_base + i, h, a, knockout=knockout,
                        validate=validate, finalize=finalize))
    return out


def summary(matches: List[Match]) -> dict:
    n = len(matches)
    agg = {"goals": 0, "shots": 0, "sot": 0, "xg": 0.0, "corners": 0,
           "fouls": 0, "offsides": 0, "pens": 0, "saves": 0, "home_goals": 0,
           "draws": 0}
    for m in matches:
        st = m.state
        g = st.score[0] + st.score[1]
        agg["goals"] += g
        agg["shots"] += st.shots[0] + st.shots[1]
        agg["sot"] += st.shots_on_target[0] + st.shots_on_target[1]
        agg["xg"] += st.xg[0] + st.xg[1]
        agg["corners"] += st.corners[0] + st.corners[1]
        agg["fouls"] += st.fouls[0] + st.fouls[1]
        agg["offsides"] += st.offsides[0] + st.offsides[1]
        agg["pens"] += sum(1 for e in st.events.events()
                           if e.type == "PENALTY_AWARD")
        agg["saves"] += sum(st.saves)
        agg["home_goals"] += st.score[0]
        if st.score[0] == st.score[1]:
            agg["draws"] += 1
    return {k: v / n if k != "draws" else v for k, v in agg.items()}


def band(mean: float, center: float, slack: float = 0.30) -> Tuple[float, float]:
    lo = center * (1 - slack)
    hi = center * (1 + slack)
    return lo, hi


def check(label: str, ok: bool, detail: str = "") -> int:
    print(f"  {'ok' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    return 0 if ok else 1


def run_suite(name: str, f) -> int:
    print(f"== {name} ==")
    return f()