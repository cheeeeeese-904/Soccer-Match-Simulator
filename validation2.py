import sys, io, os, time, collections
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

print("Starting...", flush=True)

_src = open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

print("Loaded OK", flush=True)

t0 = time.time()
t1 = _build_national_team('Brazil')
t2 = _build_national_team('Argentina')
engine = RealisticMatchEngine()
r = engine.simulate_match(t1, t2, 'Group Stage')
elapsed = time.time() - t0
print(f"1 match: {elapsed:.3f}s goals={r['goals1']}-{r['goals2']} shots={r['shots1']}-{r['shots2']} xg={r['xg1']:.2f}-{r['xg2']:.2f}", flush=True)

print("Running 500 matches...", flush=True)
t0 = time.time()
total_g = 0
total_xg = 0
total_shots = 0
total_sot = 0
total_corners = 0
total_f = 0
total_y = 0
home_wins = 0
draws = 0
import random
teams_pool = list(NATIONAL_TEAMS_DB.keys())[:80]
random.shuffle(teams_pool)
for i in range(500):
    t1n = teams_pool[i % len(teams_pool)]
    t2n = teams_pool[(i+1) % len(teams_pool)]
    if t1n == t2n:
        t2n = teams_pool[(i+2) % len(teams_pool)]
    t1 = _build_national_team(t1n)
    t2 = _build_national_team(t2n)
    e = RealisticMatchEngine()
    r = e.simulate_match(t1, t2, 'Group Stage')
    total_g += r['goals1'] + r['goals2']
    total_xg += r['xg1'] + r['xg2']
    total_shots += r['shots1'] + r['shots2']
    total_sot += r['sot1'] + r['sot2']
    total_corners += r['corners1'] + r['corners2']
    total_f += r['fouls1'] + r['fouls2']
    total_y += r['cards1'] + r['cards2']
    if r['goals1'] > r['goals2']:
        home_wins += 1
    elif r['goals1'] == r['goals2']:
        draws += 1

elapsed = time.time() - t0
print(f"500 matches in {elapsed:.0f}s ({500/elapsed:.0f}/s)", flush=True)
n = 500
print(f"Goals/game: {total_g/n:.2f}", flush=True)
print(f"xG/game: {total_xg/n:.2f}", flush=True)
print(f"Shots/game: {total_shots/n:.1f}", flush=True)
print(f"SoT/game: {total_sot/n:.1f}", flush=True)
print(f"Avg xG/shot: {total_xg/total_shots:.4f}", flush=True)
print(f"Corners/game: {total_corners/n:.1f}", flush=True)
print(f"Fouls/game: {total_f/n:.1f}", flush=True)
print(f"Yellow/game: {total_y/n:.1f}", flush=True)
print(f"Home win %: {home_wins/n*100:.1f}%", flush=True)
print(f"Draw %: {draws/n*100:.1f}%", flush=True)
