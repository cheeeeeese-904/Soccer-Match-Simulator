import sys, io, os
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

_src = open('world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

t1 = _build_national_team('Brazil')
t2 = _build_national_team('Argentina')
e = RealisticMatchEngine()
r = e.simulate_match(t1, t2, 'Group Stage')
print(f"Loop iters: {e._dbg_loop_iters}, no_carrier: {e._dbg_no_carrier}, poss: {e._dbg_poss_count}")
print(f"Fouls: {r['fouls1']}-{r['fouls2']}")
print(f"Cards: {r['cards1']}-{r['cards2']}")
print(f"Shots: {r['shots1']}-{r['shots2']}")

e2 = RealisticMatchEngine()
r2 = e2.simulate_match(t1, t2, 'Group Stage')
print(f"Match 2 - Loop iters: {e2._dbg_loop_iters}, no_carrier: {e2._dbg_no_carrier}, poss: {e2._dbg_poss_count}, fouls: {r2['fouls1']}-{r2['fouls2']}")
