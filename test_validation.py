import sys
sys.path.insert(0, r'C:\SFML-3.0.2')
import world_cup as wc
import numpy as np

goals = []
xg = []
offsides = []
draws = 0
home_wins = 0
away_wins = 0

for _ in range(50):
    import world_cup as wc
    t1 = wc._build_national_team('Brazil')
    t2 = wc._build_national_team('Portugal')
    t1.reset_match_stats(tournament_mode=False, rest_days=2)
    t2.reset_match_stats(tournament_mode=False, rest_days=2)
    eng = wc.RealisticMatchEngine()
    r = wc.RealisticMatchEngine().simulate_match(t1, t2, 'Group Stage')
    g1, g2 = r['goals1'], r['goals2']
    xg1, xg2 = r['xg1'], r['xg2']
    offs = r.get('offsides', [0, 0])
    
    goals.append(g1 + g2)
    xg.append(xg1 + xg2)
    offsides.append(offs[0] + offs[1])
    if r['goals1'] == r['goals2']:
        draws += 1
    elif r['goals1'] > r['goals2']:
        home_wins += 1
    else:
        away_wins += 1

import numpy as np
print('Avg goals/match:', round(np.mean([r['goals1'] + r['goals2'] for r in results]), 2))