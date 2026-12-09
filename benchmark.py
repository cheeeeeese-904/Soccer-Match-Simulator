"""
Reality Benchmark Test for World Cup Simulator v6.2
Runs large match batches and checks against real football metrics.
"""
import sys, os, time, random
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_src = open(os.path.join(os.path.dirname(__file__), 'world_cup.py'), encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

def benchmark(matches=100000):
    team_names = list(ALL_NATIONAL_ROSTERS.keys())
    totals = {"goals": 0, "shots": 0, "sot": 0, "fouls": 0, "cards": 0,
              "home_wins": 0, "draws": 0, "away_wins": 0, "corners": 0,
              "reds": 0, "home_sot": 0, "away_sot": 0,
              "home_poss": [], "away_poss": []}
    t0 = time.time()
    for i in range(matches):
        t1 = _build_national_team(random.choice(team_names))
        t2 = _build_national_team(random.choice(team_names))
        engine = RealisticMatchEngine()
        r = engine.simulate_match(t1, t2)
        totals["goals"] += r["goals1"] + r["goals2"]
        totals["shots"] += r["shots1"] + r["shots2"]
        totals["sot"] += r["sot1"] + r["sot2"]
        totals["fouls"] += r["fouls1"] + r["fouls2"]
        totals["cards"] += r["cards1"] + r["cards2"]
        totals["corners"] += r["corners1"] + r["corners2"]
        totals["reds"] += r["red1"] + r["red2"]
        totals["home_sot"] += r["sot1"]
        totals["away_sot"] += r["sot2"]
        totals["home_poss"].append(r["poss1"])
        totals["away_poss"].append(r["poss2"])
        if r["goals1"] > r["goals2"]:
            totals["home_wins"] += 1
        elif r["goals1"] == r["goals2"]:
            totals["draws"] += 1
        else:
            totals["away_wins"] += 1
        if (i+1) % max(1, matches // 20) == 0:
            elapsed = time.time() - t0
            rate = (i+1) / elapsed if elapsed > 0 else 0
            print(f"  ...{i+1}/{matches} ({rate:.0f}/s, {elapsed:.0f}s)")
    elapsed = time.time() - t0
    m = max(1, matches)
    print(f"\n{'='*60}")
    print(f"  REALITY BENCHMARK — {matches} matches in {elapsed:.0f}s")
    print(f"{'='*60}")
    print(f"  Metric               Result    Target Range    Pass?")
    print(f"  {'-'*50}")
    def check(val, lo, hi, label):
        ok = lo <= val <= hi
        print(f"  {label:<20s} {val:<8.2f} {lo:<.2f}-{hi:<.2f} {'PASS' if ok else 'FAIL'}")
        return ok
    goals = totals["goals"] / m
    shots = totals["shots"] / m
    sot = totals["sot"] / m
    fouls = totals["fouls"] / m
    yellows = totals["cards"] / m
    reds = totals["reds"] / m
    corners = totals["corners"] / m
    hw = totals["home_wins"] / m * 100
    dr = totals["draws"] / m * 100
    aw = totals["away_wins"] / m * 100
    sot_conv = totals["goals"] / max(1, totals["sot"]) * 100
    avg_home_poss = np.mean(totals["home_poss"]) if totals["home_poss"] else 50
    avg_away_poss = np.mean(totals["away_poss"]) if totals["away_poss"] else 50
    poss_spread = np.std(totals["home_poss"] + totals["away_poss"]) if totals["home_poss"] else 0
    all_pass = True
    all_pass &= check(goals, 2.2, 3.2, "Goals/game")
    all_pass &= check(shots, 22, 32, "Shots/game")
    all_pass &= check(sot, 8, 13, "SoT/game")
    all_pass &= check(sot_conv, 20, 40, "SoT conversion %")
    all_pass &= check(fouls, 18, 28, "Fouls/game")
    all_pass &= check(yellows, 2.0, 5.0, "Yellows/game")
    all_pass &= check(reds, 0.05, 0.25, "Reds/game")
    all_pass &= check(corners, 7, 12, "Corners/game")
    all_pass &= check(hw, 38, 52, "Home win %")
    all_pass &= check(dr, 18, 30, "Draw %")
    all_pass &= check(aw, 20, 40, "Away win %")
    all_pass &= check(poss_spread, 5, 20, "Possession spread")
    print(f"\n  Overall: {'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'}")
    return totals

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    print(f"Starting {n}-match benchmark...", flush=True)
    benchmark(n)
