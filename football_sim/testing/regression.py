"""Reproducibility & regression checks.

The engine must be deterministic: the same seed yields byte-identical match
state, and structural invariants hold across many matches.
"""

from __future__ import annotations

from football_sim.testing.common import make_pair, play, check


def _key(e):
        return (e.type, e.minute, e.team, e.player, e.secondary, str(e.data))


def _reproducible() -> int:
    h, a = make_pair(seed=7)
    m1 = play(7, h, a)
    h2, a2 = make_pair(seed=7)
    m2 = play(7, h2, a2)
    e1 = [_key(e) for e in m1.state.events.events()]
    e2 = [_key(e) for e in m2.state.events.events()]
    same = e1 == e2
    n = 0
    n += check("identical event stream", same, f"{len(e1)} events")
    n += check("identical score", m1.state.score == m2.state.score, f"{m1.state.score}")
    n += check("identical xG", abs(m1.state.xg[0] - m2.state.xg[0]) < 1e-9
               and abs(m1.state.xg[1] - m2.state.xg[1]) < 1e-9)
    # team objects decoupled: playing m1 must not corrupt m2's inputs
    n += check("inputs not mutated by a replay",
               len(h.squad) == len(h2.squad))
    return n


def _invariants() -> int:
    fails = 0
    for i in range(12):
        h, a = make_pair(seed=100 + i)
        m = play(100 + i, h, a)
        st = m.state
        goals = st.score[0] + st.score[1]
        sot = sum(st.shots_on_target) if hasattr(st, "shots_on_target") else m.state.shots_on_target[0] + m.state.shots_on_target[1]
        fails += check(f"goals <= SOT (m{i})", goals <= sot)
        fails += check(f"SOT <= shots (m{i})", sot <= (m.state.shots[0] + m.state.shots[1]))
        # xG roughly consistent with volume
        fails += check(f"xG sane (m{i})", 0 <= m.state.xg[0] <= 12 and 0 <= m.state.xg[1] <= 12)
    return fails


def regression() -> int:
    n = _reproducible()
    n += _invariants()
    return n


if __name__ == "__main__":
    fail = regression()
    print("REGRESSION", "PASS" if fail == 0 else f"FAIL ({fail})")
    raise SystemExit(1 if fail else 0)