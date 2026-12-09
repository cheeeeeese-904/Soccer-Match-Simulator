import sys, io, os
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

src = open('world_cup.py', encoding='utf-8').read()
src = src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(src, 'world_cup.py', 'exec'))

t1 = _build_national_team('Brazil')
t2 = _build_national_team('Argentina')
engine = RealisticMatchEngine()
r = engine.simulate_match(t1, t2, 'Group Stage')
print(f"Goals: {r['goals1']}-{r['goals2']}")
print(f"Shots: {r['shots1']}-{r['shots2']}")
print(f"xG: {r['xg1']:.3f}-{r['xg2']:.3f}")
print(f"SoT: {r['sot1']}-{r['sot2']}")
print(f"Corners: {r['corners1']}-{r['corners2']}")
print(f"Fouls: {r['fouls1']}-{r['fouls2']}")
print(f"Cards: {r['cards1']}-{r['cards2']}")
print()

# Check xG per shot
if r['shots1'] + r['shots2'] > 0:
    avg_xg = (r['xg1'] + r['xg2']) / (r['shots1'] + r['shots2'])
    print(f"Avg xG per shot: {avg_xg:.4f}")

# Test finisher quality for a striker
p = t1.players[8]
fq = (p.base_attrs['finishing'] * 0.45 + p.base_attrs['composure'] * 0.35 + p.base_attrs['long_shots'] * 0.2) / 100.0
mb = (p.base_attrs['decisions'] * 0.3 + p.base_attrs['anticipation'] * 0.2) / 100.0
print(f"\nStriker: {p.name} (fin={p.base_attrs['finishing']}, comp={p.base_attrs['composure']}, ls={p.base_attrs['long_shots']})")
print(f"  finisher_quality = {fq:.4f}")
print(f"  mental_factor = {0.7 + 0.3 * mb:.4f}")
for st, bxg in sorted(RealisticMatchEngine.SHOT_BASE_XG.items(), key=lambda x: -x[1]):
    final = bxg * fq * 1.0 * 0.95 * (0.7 + 0.3 * mb)
    clipped = max(0.01, min(0.85, final))
    print(f"  {st:20s} base={bxg:.2f} -> final={final:.4f} clipped={clipped:.4f}")

# Run 100 matches and collect xG distribution
print("\n\n--- 100 match batch ---")
total_goals = 0
total_xg = 0
total_shots = 0
total_sot = 0
total_corners = 0
for i in range(100):
    t1 = _build_national_team('Brazil')
    t2 = _build_national_team('Argentina')
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, 'Group Stage')
    total_goals += r['goals1'] + r['goals2']
    total_xg += r['xg1'] + r['xg2']
    total_shots += r['shots1'] + r['shots2']
    total_sot += r['sot1'] + r['sot2']
    total_corners += r['corners1'] + r['corners2']

print(f"Goals/game: {total_goals/100:.2f}")
print(f"xG/game: {total_xg/100:.2f}")
print(f"Shots/game: {total_shots/100:.1f}")
print(f"SoT/game: {total_sot/100:.1f}")
print(f"Avg xG/shot: {total_xg/total_shots:.4f}" if total_shots > 0 else "N/A")
print(f"Corners/game: {total_corners/100:.1f}")
