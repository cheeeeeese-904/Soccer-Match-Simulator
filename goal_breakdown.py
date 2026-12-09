"""
Goal-type breakdown tool for the set-piece engine.
Shows how goals are scored: open play vs corner vs free kick vs penalty,
and the shot types behind them.
"""
import sys, io, os, time, random, collections
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

_src = open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
pool = list(NATIONAL_TEAMS_DB.keys())[:80]
random.seed(7)
random.shuffle(pool)

routes = collections.Counter()
shot_types = collections.Counter()
route_xg = collections.Counter()
route_by_team = collections.Counter()
total_goals = 0
total_xg = 0.0
pens = corner_kicks = fk_taken = 0

t0 = time.time()
for i in range(N):
    n1 = pool[i % len(pool)]; n2 = pool[(i+1) % len(pool)]
    if n1 == n2:
        n2 = pool[(i+2) % len(pool)]
    t1 = _build_national_team(n1); t2 = _build_national_team(n2)
    e = RealisticMatchEngine()
    r = e.simulate_match(t1, t2, 'Group Stage')
    for g in e.goal_details:
        routes[g.get("route", "open_play")] += 1
        shot_types[g["shot_type"]] += 1
        route_xg[g.get("route", "open_play")] += g["xg"]
        total_goals += 1
        total_xg += g["xg"]
    pens += r["pens1"] + r["pens2"]
    corner_kicks += r["corners1"] + r["corners2"]
    fk_taken += r["fk_shots1"] + r["fk_shots2"]

print(f"{N} matches in {time.time()-t0:.0f}s — {total_goals} goals, {total_xg:.1f} total xG")
print("=" * 60)
print(f"{'ROUTE':<12}{'Goals':>8}{'%':>8}{'xG':>8}{'xG/shot':>9}")
print("-" * 60)
for rt in ("open_play", "corner", "free_kick", "penalty"):
    g = routes[rt]
    xg = route_xg[rt]
    print(f"{rt:<12}{g:>8}{g/total_goals*100:>7.1f}%{xg:>8.2f}{xg/max(1,g):>9.3f}")
print("-" * 60)
print(f"{'TOTAL':<12}{total_goals:>8}{100.0:>7.1f}%{total_xg:>8.2f}{total_xg/max(1,total_goals):>9.3f}")
print()
print("SHOT TYPE BREAKDOWN (all goals):")
for st, c in shot_types.most_common():
    print(f"  {st:<16} {c:>5}  {c/total_goals*100:>5.1f}%")
print()
print(f"Set-piece volume: {corner_kicks/N:.1f} corners, {pens/N:.2f} penalties, "
      f"{fk_taken/N:.2f} FK shots per match")
print(f"Set-piece goal share: {(routes['corner']+routes['free_kick']+routes['penalty'])/total_goals*100:.1f}%")
print("Reference: real football ~22-25% set-piece goal share "
      "(pens ~12%, corners ~8%, FKs ~4%).")
