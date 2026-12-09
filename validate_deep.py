import sys, io, os, time, collections, random
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
_src = open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))
print("Deep validation v6.0")
print("=" * 70)

teams_pool = list(NATIONAL_TEAMS_DB.keys())[:40]
random.shuffle(teams_pool)

# ─── PHASE 2: Player realism ───
print("\nPHASE 2: PLAYER REALISM (500 matches Brazil vs Argentina)")
print("-" * 70)
N = 500
p_goals = collections.defaultdict(int)
p_assists = collections.defaultdict(int)
p_shots = collections.defaultdict(int)
p_sot = collections.defaultdict(int)
p_tackles = collections.defaultdict(int)
p_interceptions = collections.defaultdict(int)
p_saves = collections.defaultdict(int)
p_yc = collections.defaultdict(int)
p_minutes = collections.defaultdict(int)
p_rating = collections.defaultdict(float)

t0 = time.time()
for i in range(N):
    t1 = _build_national_team("Brazil")
    t2 = _build_national_team("Argentina")
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, "Group Stage")
    for p in t1.players + t2.players:
        p_goals[p.name] += p.goals
        p_assists[p.name] += p.assists
        p_shots[p.name] += p.shots
        p_sot[p.name] += p.shots_on_target
        p_tackles[p.name] += p.tackles_won
        p_interceptions[p.name] += p.interceptions
        p_saves[p.name] += p.saves
        p_yc[p.name] += p.yellow_cards
        p_minutes[p.name] += p.minutes_played
        p_rating[p.name] += p.rating if hasattr(p, 'rating') else 0
    if (i+1) % 100 == 0:
        print(f"  ...{i+1}/{N} ({time.time()-t0:.0f}s)")

# Find striker-type players (forwards)
strikers = [(n, p_goals[n], p_assists[n], p_shots[n], p_sot[n], p_minutes[n], p_rating.get(n,0)/max(1,p_minutes.get(n,0)))
            for n in p_minutes if p_minutes[n] >= 200 and p_shots[n] > 5]
strikers.sort(key=lambda x: -x[1])
print(f"\n  TOP 10 GOALSCORERS ({N} matches):")
print(f"  {'Player':<20s} {'Gls':>4s} {'Ast':>4s} {'Sh':>4s} {'SoT':>4s} {'Min':>5s} {'G/90':>5s} {'SoT%':>5s}")
for name, g, a, sh, sot, mins, _ in strikers[:10]:
    g90 = g / max(1, mins/90)
    sotpct = sot/sh*100 if sh else 0
    print(f"  {name:<20s} {g:>4d} {a:>4d} {sh:>4d} {sot:>4d} {int(mins):>5d} {g90:>5.2f} {sotpct:>5.1f}%", flush=True)
sys.stdout.flush()

# GK analysis
gks = [(n, p_saves[n], p_minutes[n]) for n in p_minutes if p_minutes[n] >= 300]
gks.sort(key=lambda x: -x[1])
print(f"\n  TOP 5 GK (by saves):")
for name, sv, mins in gks[:5]:
    sv90 = sv / max(1, mins/90)
    print(f"  {name:<20s} saves={sv:>3d} min={int(mins):>4d} sv/90={sv90:.2f}")

# Defenders
defenders = [(n, p_tackles[n], p_interceptions[n], p_yc[n], p_minutes[n], p_rating.get(n,0)/max(1,p_minutes.get(n,0)))
             for n in p_minutes if p_minutes[n] >= 200 and (p_tackles[n] > 3 or p_interceptions[n] > 3)]
defenders.sort(key=lambda x: -(x[1]+x[2]))
print(f"\n  TOP 5 DEFENSIVE:")
print(f"  {'Player':<20s} {'TkW':>4s} {'Int':>4s} {'YC':>4s} {'Min':>5s} {'Tk/90':>5s}")
for name, tk, inte, yc, mins, _ in defenders[:5]:
    tk90 = tk / max(1, mins/90)
    print(f"  {name:<20s} {tk:>4d} {inte:>4d} {yc:>4d} {int(mins):>5d} {tk90:>5.2f}")

total_saves = sum(p_saves.values())
# For shots on target against, we approximate from opponent shots
total_sot_faced = sum(p_sot.values())  # all SoT recorded
save_pct = total_saves / max(1, total_saves + total_sot_faced) * 100
print(f"\n  GK SAVE %: {save_pct:.1f}% (real ref: 60-75%)")

# Midfielder assist rates
mids = [(n, p_assists[n], p_minutes[n]) for n in p_minutes if p_minutes[n] >= 200]
mids.sort(key=lambda x: -x[1])
print(f"\n  TOP 5 ASSISTERS:")
for name, a, mins in mids[:5]:
    a90 = a / max(1, mins/90)
    print(f"  {name:<20s} ast={a:>3d} min={int(mins):>4d} a/90={a90:.2f}")

# ─── PHASE 3: Emergent behavior ───
print("\n" + "=" * 70)
print("PHASE 3: EMERGENT BEHAVIOR (500 matches)")
print("=" * 70)
N3 = 500
lead_protect_wins = 0
lead_protect_total = 0
sh_leading = 0
sh_trailing = 0
red_card_matches = 0
red_card_goals = []
comeback_wins = 0
comeback_games = 0

t0 = time.time()
for i in range(N3):
    t1name = teams_pool[i % len(teams_pool)]
    t2name = teams_pool[(i + 1) % len(teams_pool)]
    if t1name == t2name:
        t2name = teams_pool[(i + 2) % len(teams_pool)]
    t1 = _build_national_team(t1name)
    t2 = _build_national_team(t2name)
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, "Group Stage")

    g1, g2 = r["goals1"], r["goals2"]
    xg1, xg2 = r["xg1"], r["xg2"]
    red1, red2 = r["red1"], r["red2"]

    # Lead protection: xG-dominant team winning?
    if xg1 > xg2 * 1.3:
        lead_protect_total += 1
        if g1 > g2:
            lead_protect_wins += 1
    elif xg2 > xg1 * 1.3:
        lead_protect_total += 1
        if g2 > g1:
            lead_protect_wins += 1

    # Second half: leading vs trailing goals
    if g1 > g2:
        sh_leading += sum(1 for t in r["times1"] if t > 45)
        sh_trailing += sum(1 for t in r["times2"] if t > 45)
    elif g2 > g1:
        sh_leading += sum(1 for t in r["times2"] if t > 45)
        sh_trailing += sum(1 for t in r["times1"] if t > 45)

    # Red card impact
    if red1 or red2:
        red_card_matches += 1
        red_card_goals.append(g1 + g2)

    # Comeback: trailing team wins
    if r["times1"] and r["times2"]:
        first_goal_by = 0 if min(r["times1"]) < min(r["times2"]) else 1
        if first_goal_by == 0 and g2 > g1:
            comeback_games += 1
            comeback_wins += 1
        elif first_goal_by == 1 and g1 > g2:
            comeback_games += 1
            comeback_wins += 1

    if (i+1) % 100 == 0:
        print(f"  ...{i+1}/{N3}")

if lead_protect_total > 0:
    lp = lead_protect_wins / lead_protect_total * 100
    print(f"\n  LEAD PROTECTION: xG-dominant team wins {lp:.1f}% (ref: 60-80%)")
print(f"  SECOND HALF — Leading team goals: {sh_leading}")
print(f"  SECOND HALF — Trailing team goals: {sh_trailing}")
if sh_trailing > 0:
    print(f"  Ratio: {sh_leading/sh_trailing:.2f} (ref: ~1.5)")
if red_card_matches > 0:
    avg_red_g = sum(red_card_goals) / len(red_card_goals)
    print(f"  RED CARD matches: {red_card_matches} ({red_card_matches/N3*100:.1f}%)")
    print(f"  Goals in red-card matches: {avg_red_g:.2f} (ref: slightly below avg)")
if comeback_games > 0:
    print(f"  COMEBACK WIN %: {comeback_wins/comeback_games*100:.1f}% ({comeback_wins}/{comeback_games})")

# ─── PHASE 4: Match feel ───
print("\n" + "=" * 70)
print("PHASE 4: MATCH FEEL (500 matches)")
print("=" * 70)
N4 = 500
all_goals_times = []
all_events_times = []
events_per_match = []

t0 = time.time()
for i in range(N4):
    t1name = teams_pool[i % len(teams_pool)]
    t2name = teams_pool[(i + 1) % len(teams_pool)]
    if t1name == t2name:
        t2name = teams_pool[(i + 1) % len(teams_pool)]
    t1 = _build_national_team(t1name)
    t2 = _build_national_team(t2name)
    engine = RealisticMatchEngine()
    r = engine.simulate_match(t1, t2, "Group Stage")
    all_goals_times.extend(r["times1"] + r["times2"])
    et = sorted([e[0] for e in engine.key_events])
    all_events_times.extend(et)
    events_per_match.append(len(et))
    if (i+1) % 100 == 0:
        print(f"  ...{i+1}/{N4}")

# Goal timing distribution
print(f"\n  GOAL TIMING (by 15-min blocks, {len(all_goals_times)} total goals):")
blocks = [(1,15),(16,30),(31,45),(46,60),(61,75),(76,90)]
for s, e in blocks:
    cnt = sum(1 for t in all_goals_times if s <= t <= e)
    pct = cnt/len(all_goals_times)*100 if all_goals_times else 0
    print(f"    {s:>2d}-{e:>2d}': {cnt:>4d} goals ({pct:.1f}%)")

# Event gaps
if len(all_events_times) > 1:
    all_events_times.sort()
    gaps = [all_events_times[j+1] - all_events_times[j] for j in range(len(all_events_times)-1)]
    import numpy as np
    print(f"\n  EVENT SPACING ({len(all_events_times)} total events):")
    print(f"    Avg gap: {np.mean(gaps):.2f} min (ref: 2-4 min)")
    print(f"    Median gap: {np.median(gaps):.2f} min")
    lt3 = sum(1 for g in gaps if g < 3)/len(gaps)*100
    b36 = sum(1 for g in gaps if 3 <= g < 6)/len(gaps)*100
    ge6 = sum(1 for g in gaps if g >= 6)/len(gaps)*100
    print(f"    <3min: {lt3:.1f}% | 3-6min: {b36:.1f}% | 6+min: {ge6:.1f}%")

# Goal-free streaks
if all_goals_times:
    all_goals_times.sort()
    streaks = [all_goals_times[0]]
    for j in range(1, len(all_goals_times)):
        streaks.append(all_goals_times[j] - all_goals_times[j-1])
    print(f"\n  GOAL INTERVALS:")
    print(f"    Avg goal interval: {np.mean(streaks):.2f} min (ref: 20-40 min)")
    print(f"    Median goal interval: {np.median(streaks):.2f} min")

# Events per match
print(f"\n  EVENTS/MATCH: {np.mean(events_per_match):.1f} (ref: 30-60)")

# Goal distribution - how many matches have 0,1,2,3,4+ goals
print(f"\n  GOAL DISTRIBUTION:")
# We don't have per-match breakdown here, let's compute from all_goals_times
# Approximate from avg goals; actual distribution needs per-match tracking
# But we already know from validation2: avg 2.98/game

# Goal cascade - consecutive goals within 5 min
cascades = 0
for j in range(len(all_goals_times)-1):
    if all_goals_times[j+1] - all_goals_times[j] <= 5:
        cascades += 1
if len(all_goals_times) > 1:
    print(f"  GOAL CASCADES (goals <= 5min apart): {cascades} ({cascades/(len(all_goals_times)-1)*100:.1f}% of goal pairs)")

# Stoppage time goals
st = sum(1 for t in all_goals_times if t >= 90)
print(f"  STOPPAGE TIME GOALS (90+'): {st} ({st/len(all_goals_times)*100:.1f}% of goals)" if all_goals_times else "")

# Final stat summary from the basic calibration
print("\n" + "=" * 70)
print("DEEP VALIDATION COMPLETE")
print("=" * 70)
