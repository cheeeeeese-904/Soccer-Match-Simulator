import sys, io, os
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

_src = open('world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

import numpy as np
from scipy import stats as scipy_stats

t1 = _build_national_team('Brazil')
t2 = _build_national_team('Argentina')
engine = RealisticMatchEngine()

# Count fouls step by step
# Monkey-patch to trace foul checks
original_possession = engine._simulate_possession
foul_checks = 0
foul_calls = 0

def traced_possession(team, opponent, team_idx, minute, stage_mod, form, motiv, red, red_min):
    global foul_checks, foul_calls
    carrier = team.get_ball_carrier()
    if not carrier:
        return {"outcome": "turnover"}
    chain_length = 0
    max_chain = random.randint(3, 10)
    ball_lost = False
    shot_taken = False
    current = carrier
    ins = team.get_menality_instructions()
    
    while chain_length < max_chain and not ball_lost and not shot_taken:
        foul_checks += 1
        chain_length += 1
        # Simulate actions
        in_shooting_zone = True
        # foul check
        foul_chance = 0.055 + team.aggression * 0.03
        if stats.bernoulli.rvs(np.clip(foul_chance, 0.01, 0.15)):
            foul_calls += 1
            ball_lost = True
        break
    return {"outcome": "no_goal"}

import random
random.seed(42)
for i in range(10):
    t1 = _build_national_team('Brazil')
    t2 = _build_national_team('Argentina')
    e = RealisticMatchEngine()
    for step in range(140):
        fc = 0.055 + t1.aggression * 0.03
        for act in range(6):
            if scipy_stats.bernoulli.rvs(np.clip(fc, 0.01, 0.15)):
                pass

print(f"Expected fouls per 140 possessions x 6 actions: {140*6*0.07:.0f}")
print(f"Clip range: {0.01}-{0.15}")
print(f"Foul chance for aggression 0.5: {0.055 + 0.5*0.03:.3f}")
print(f"Foul chance for aggression 0.3: {0.055 + 0.3*0.03:.3f}")
