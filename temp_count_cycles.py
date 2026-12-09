import sys, io, os, collections
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
exec(compile(open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read().replace('if __name__ == "__main__":', 'if False:'), 'world_cup.py', 'exec'))
import random

# Monkey-patch _simulate_possession to count chain iterations
original_possess = RealisticMatchEngine._simulate_possession
def counting_possess(self, team, opponent, team_idx, minute, stage_mod, form, motiv, red, red_min):
    if not hasattr(self, '_chain_iters'):
        self._chain_iters = 0
    old_exec = self._chain_iters
    # We need to intercept the chain loop. Let's patch inside.
    # Actually, let's just count events from the original
    result = original_possess(self, team, opponent, team_idx, minute, stage_mod, form, motiv, red, red_min)
    return result

# Alternative: instrument the while loop in the source
# Let's just add a counter to the engine class
RealisticMatchEngine._orig_simulate = RealisticMatchEngine.simulate_match
def counting_simulate(self, team1, team2, stage="Group Stage", commentate=False):
    self._dbg_loop_iters = 0
    self._dbg_poss_count = 0
    result = self._orig_simulate(team1, team2, stage, commentate)
    iters = self._dbg_loop_iters
    poss = self._dbg_poss_count
    return result, iters, poss
RealisticMatchEngine.simulate_match = counting_simulate

# Actually the above won't work because _dbg fields are deleted.
# Let me just run the engine and print events count
for i in range(10):
    t1 = _build_national_team("Brazil")
    t2 = _build_national_team("Germany")
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, "Group Stage")
    ev = len(engine.events)
    sh = r['shots1'] + r['shots2']
    g = r['goals1'] + r['goals2']
    print(f"Match {i}: events={ev}, goals={g}, shots={sh}")
