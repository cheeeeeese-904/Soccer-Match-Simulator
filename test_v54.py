import sys
sys.path.insert(0, '.')
from world_cup import *

print('=== TEST: SoT with goals ===')
for i in range(5):
    t1 = BUILT_TEAMS['Argentina']()
    t2 = BUILT_TEAMS['France']()
    r = RealisticMatchEngine()
    result = r._simulate_blocks(t1, t2, "Group Stage")
    print(f'  Match {i+1}: Goals {result["goals1"]}-{result["goals2"]}, Shots {result["shots1"]}-{result["shots2"]}, SoT {result["sot1"]}-{result["sot2"]}, xG {result["xg1"]:.2f}-{result["xg2"]:.2f}')

print('\n=== TEST: Red card keeps player in roster ===')
t1 = BUILT_TEAMS['Japan']()
t2 = BUILT_TEAMS['Uruguay']()
names_before = [p.name for p in t1.players]
w = simulate_match(t1, t2, commentate=True, tournament_mode=False)
names_after = [p.name for p in t1.players]
print(f'\n  Players before: {len(names_before)}')
print(f'  Players after: {len(names_after)}')
print(f'  Same roster: {names_before == names_after}')
print(f'  Unavailable: {t1.unavailable}')
