"""Batch realism audit runner.

Simulates a matrix of fixtures (even games, moderate mismatches, extreme
mismatches, frantic style pairings, and a knockout cell for ET/pens) and
checks *every* match against :mod:`football_sim.testing.realism_check`.

 * HARD checks must fail ZERO times across the whole audit — any hard
   failure is a bug to fix.
 * SOFT envelope breaches are reported as *rates* so we can see which
   realism bands get overstretched.

Run:  python -m football_sim.testing.realism_audit  [games-per-cell]
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter

sys.path.insert(0, r"C:\SFML-3.0.2")

from football_sim.core.engine import Match                          # noqa: E402
from football_sim.core.match_state import MatchContext             # noqa: E402
from football_sim.core import validation as core_valid             # noqa: E402
from football_sim.testing import realism_check as rc               # noqa: E402
from football_sim.world.squads import make_team                    # noqa: E402

# (home_star, away_star, home_style, away_style, knockout, label)
CELLS = [
    (0.72, 0.70, "balanced", "balanced", False, "even/balanced"),
    (0.72, 0.70, "high_press", "low_block", False, "even/press-v-bus"),
    (0.74, 0.60, "possession", "counterattack", False, "gap6"),
    (0.75, 0.52, "long_ball", "wing_play", False, "gap12"),
    (0.78, 0.35, "high_press", "wing_play", False, "gap20"),
    (0.80, 0.28, "high_press", "low_block", False, "gap24"),
    (0.84, 0.08, "possession", "low_block", False, "gap38-bus"),
    (0.80, 0.10, "kick_and_rush", "counterattack", False, "chaos-cell"),
    (0.74, 0.70, "balanced", "balanced", True, "even-knockout"),
    (0.78, 0.40, "possession", "long_ball", True, "gap20-knockout"),
]

LEVEL = rc.LEVELS  # noqa: F841 (kept for reference / future reuse)


def _ctx(knockout: bool) -> MatchContext:
    if knockout:
        return MatchContext(competition="C", importance=0.75,
                            is_knockout=True, tournament_rule="extra_time")
    return MatchContext(competition="L", importance=0.6)


def main(games: int = 30) -> int:
    hard = Counter()        # label -> # matches that failed (HARD)
    soft = Counter()        # label -> # matches that breached (SOFT)
    env_buckets = Counter() # individual envelope band violations
    examples = {}           # label -> first few failure details
    core_fails = Counter()
    played = 0
    rows = []

    for hs, as_, hst, ast, ko, label in CELLS:
        ctx = _ctx(ko)
        # Remake teams for every match: Match.simulate mutates players
        # (form, fatigue, on_pitch, cards, counters), so reusing one Team
        # object across the cell leaks per-match state into later games
        # and skews the envelope statistics (e.g. inflated SOT% from a
        # fatigued keeper's inflated form).
        gap = 0.0  # recomputed from the first freshly-made pair below
        cell = {"label": label, "gap": gap, "games": 0, "hard": 0, "soft": 0,
                "0_0": 0, "six_plus": 0, "score": Counter()}
        for sd in range(games):
            H = make_team("H", star=hs, style=hst, seed=101)
            A = make_team("A", star=as_, style=ast, seed=202)
            if sd == 0:
                cell["gap"] = H.mean_ability() - A.mean_ability()
            m = Match(H, A, context=ctx, seed=50000 + sd)
            m.simulate(validate=False, finalize=True)
            st = m.state
            played += 1
            played_cell = cell["games"] + 1

            core_problems = core_valid.validate(st)
            for _, msg in core_problems:
                core_fails[msg] += 1
            if core_problems:
                cell["hard"] += 1

            for level, ok, label_, detail in rc.run(st):
                if not ok:
                    if level == "HARD":
                        hard[label_] += 1
                        if label_ not in examples:
                            examples[label_] = f"[{label}] {detail}"
                        cell["hard"] += 1
                    else:
                        soft[label_] += 1
                        if label_ not in examples:
                            examples[label_] = f"[{label}] {detail}"
                        cell["soft"] += 1
                        if label_ == "statistical envelope":
                            for piece in detail.split(";"):
                                piece = piece.strip()
                                if not piece or piece == "ok":
                                    continue
                                pts = piece.split()
                                if pts[0].startswith("T") and len(pts) > 1:
                                    key = f"T-side {pts[1]}"
                                elif piece.startswith("possession"):
                                    key = "possession"
                                elif piece.startswith("only"):
                                    key = "event volume"
                                else:
                                    key = "match totals"
                                env_buckets[key] += 1

            sc = tuple(st.score)
            cell["score"][sc] += 1
            if sc == (0, 0):
                cell["0_0"] += 1
            if sum(sc) >= 6:
                cell["six_plus"] += 1
            cell["games"] = played_cell
        rows.append(cell)

    print(f"audited {played} matches across {len(rows)} fixture cells\n")
    print("fixture              gap   n   hard soft  0-0  6+   top scorelines")
    for c in rows:
        top = ", ".join(f"{sc}×{n}" for sc, n in c["score"].most_common(3))
        print(f"{c['label']:<22} {c['gap']:>4.1f} {c['games']:>3}  "
              f"{c['hard']:>4} {c['soft']:>4} "
              f"{c['0_0'] / c['games']:>4.0%} {c['six_plus'] / c['games']:>4.0%}  {top}")

    print("\nHARD failures (must be 0):")
    total_hard = 0
    for k, n in sorted(hard.items()):
        total_hard += n
        print(f"  FAIL  {k}  x{n}   e.g. {examples.get(k, '')}")
    if not hard:
        print("  none — all HARD realism checks passed")
    for k, n in sorted(core_fails.items()):
        total_hard += 1
        print(f"  CORE  {k}  x{n}")
    print(f"  (hard failures total: {total_hard})")

    print("\nSOFT envelope breach rates (per match):")
    for k, n in sorted(soft.items()):
        print(f"  {k:<28} {n / played if False else n:>4} / {played} "
              f"({n / played:>5.1%})   e.g. {examples.get(k, '')}")
    if not soft:
        print("  none")

    print("\nSOFT envelope band breaches (top):")
    if env_buckets:
        for k, n in env_buckets.most_common(12):
            print(f"  {k:<18} {n:>4}")
    else:
        print("  none")
    return 1 if (hard or core_fails) else 0


if __name__ == "__main__":
    g = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    sys.exit(main(g))