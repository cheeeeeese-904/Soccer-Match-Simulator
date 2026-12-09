"""Stress: many full matches across tactics with validation enabled.

Guards against crashes, hangs and structural degeneracy under load.
"""

from __future__ import annotations

import time

from football_sim.testing.common import play_many, make_pair, play, STYLES, check


def stress() -> int:
    t0 = time.time()
    matches = play_many(60, validate=True, knockout=True)
    elapsed = time.time() - t0
    fails = 0
    fails += check("60 matches incl. penalties completed", len(matches) == 60)
    for i, m in enumerate(matches):
        st = m.state
        if st.shootout_score is not None:
            so = st.shootout_score
            fails += check(f"shootout resolved (m{i})",
                           so[0] != so[1], f"{st.score} pens {so}")
        fails += check(f"winner consistent (m{i})",
                       st.winner in (0, 1, None))
        if st.winner is not None:
            w = st.winner
            went_to_pens = st.shootout_score is not None
            won = st.score[w] > st.score[1 - w] or went_to_pens
            fails += check(f"winner actually won (m{i})", won,
                           f"{st.score} pens {st.shootout_score}")
    # all four blue-print styles must complete a full match without error
    for style in STYLES:
        h, a = make_pair(home_style=style, away_style="possession")
        play(1, h, a)
    fails += check("all styles playable", True)
    fails += check("performance", elapsed < 120, f"{elapsed:.1f}s total")
    print(f"  (60 matches in {elapsed:.1f}s = {elapsed / 60:.2f}s/match)")
    return fails


if __name__ == "__main__":
    fail = stress()
    print("STRESS", "PASS" if fail == 0 else f"FAIL ({fail})")
    raise SystemExit(1 if fail else 0)