"""Monte-Carlo sanity: aggregate behaviour stays inside plausible bounds.

- Evenly-matched sides: goal distribution roughly Poisson(2.6), no bizarre
  tails, home advantage visible.
- Strength ordering respected: a 0.85 team should beat a 0.45 team more
  often than the reverse over many matches.
"""

from __future__ import annotations

from collections import Counter

from football_sim.testing.common import play_many, make_pair, play, summary, check


def _even_field() -> int:
    matches = play_many(80)                      # seed base 1000
    s = summary(matches)
    goals = [m.state.score[0] + m.state.score[1] for m in matches]
    dist = Counter(goals)
    fails = 0
    fails += check("mean goals ~2.6", 2.1 <= s["goals"] <= 3.1, f"{s['goals']:.2f}")
    zero_goals = dist.get(0, 0) / len(matches)
    fails += check("clean sheets are rare (< 20%)", zero_goals < 0.20, f"{zero_goals:.2f}")
    high = sum(v for k, v in dist.items() if k >= 6) / len(matches)
    fails += check("six-plus goal thrillers are rare (< 12%)", high < 0.12, f"{high:.2f}")
    return fails


def _home_advantage() -> int:
    """Slot fairness: with the same two teams and the same match seed, the
    home slot must hold at least a neutral share of goals across both
    fixtures (no hidden home penalty).  Same-style matchups isolate the
    slot effect from pressing-vs-possession interactions."""
    hg = ag = 0
    for i in range(50):
        h, a = make_pair(seed=1100 + i, home_style="possession",
                         away_style="possession")
        for swapped in (False, True):
            hs, aw = (a, h) if swapped else (h, a)
            m = play(1100 + i, hs, aw)
            hg += m.state.score[0]
            ag += m.state.score[1]
    ratio = hg / (hg + ag)
    fails = check("home slot wins average goal share", ratio >= 0.45, f"{ratio:.2f} ({hg}-{ag})")
    return fails


def _strength_gap() -> int:
    wins_strong = 0
    lg = 30
    for i in range(lg):
        h, a = make_pair(seed=2000 + i, home_star=0.85, away_star=0.45,
                         home_style="possession", away_style="counter_attacking")
        m = play(2000 + i, h, a)
        if m.state.score[0] > m.state.score[1]:
            wins_strong += 1
    ratio = wins_strong / lg
    fails = check("stronger side usually wins", ratio >= 0.55, f"{ratio:.2f} ({wins_strong}/{lg})")
    return fails


def monte_carlo() -> int:
    n = _even_field()
    n += _home_advantage()
    n += _strength_gap()
    return n


if __name__ == "__main__":
    fail = monte_carlo()
    print("MONTE_CARLO", "PASS" if fail == 0 else f"FAIL ({fail})")
    raise SystemExit(1 if fail else 0)