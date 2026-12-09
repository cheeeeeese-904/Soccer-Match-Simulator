import sys, io, os
os.chdir(r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
print("start", flush=True)
import time
t0 = time.time()
_src = open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))
print(f"loaded in {time.time()-t0:.1f}s", flush=True)

total_events = 0
for i in range(5):
    import random
    t1 = _build_national_team("Brazil")
    t2 = _build_national_team("Germany")
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, "Group Stage")
    ev = len(engine.events)
    total_events += ev
    print(f"  m{i}: {ev} events, goals={r['goals1']+r['goals2']}, shots={r['shots1']+r['shots2']}", flush=True)
print(f"avg events: {total_events/5:.0f}", flush=True)
