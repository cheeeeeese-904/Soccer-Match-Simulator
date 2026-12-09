import sys, io, os, time, collections
os.chdir(r'C:\SFML-3.0.2')
sys.path.insert(0, r'C:\SFML-3.0.2')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

_src = open(r'C:\SFML-3.0.2\world_cup.py', encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'))

print("=" * 70)
print("  SOCCER SIMULATOR v6.0 — COMPREHENSIVE VALIDATION")
print("=" * 70)

# ─────────────────────────────────────────────────────────────
# 1. MASS MATCH VALIDATION (10,000 matches — scaled for speed)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 1: MASS MATCH VALIDATION (10,000 matches)")
print("=" * 70)

N_MATCHES = 10000
Ratings = collections.namedtuple("Ratings", ["g", "s", "sot", "f", "yc", "rc", "corn", "poss", "xg"])
ratings = Ratings(g=[], s=[], sot=[], f=[], yc=[], rc=[], corn=[], poss=[], xg=[])
upsets = 0
home_wins = 0
draws = 0
total_goals_list = []
goal_diffs = []
minute_goals = [0] * 91

teams_pool = list(NATIONAL_TEAMS_DB.keys())[:80]
random.shuffle(teams_pool)

t0 = time.time()
for i in range(N_MATCHES):
    t1name = teams_pool[i % len(teams_pool)]
    t2name = teams_pool[(i + 1) % len(teams_pool)]
    if t1name == t2name:
        t2name = teams_pool[(i + 2) % len(teams_pool)]
    t1 = _build_national_team(t1name)
    t2 = _build_national_team(t2name)

    elo_fav = max(t1.elo, t2.elo)
    fav_name = t1name if t1.elo >= t2.elo else t2name
    underdog_name = t2name if t1.elo >= t2.elo else t1name

    engine = RealisticMatchEngine()
    engine.__init__()
    r = engine.simulate_match(t1, t2, "Group Stage")

    ratings.g.append(r["goals1"] + r["goals2"])
    ratings.s.append(r["shots1"] + r["shots2"])
    ratings.sot.append(r["sot1"] + r["sot2"])
    ratings.f.append(r["fouls1"] + r["fouls2"])
    ratings.yc.append(r["cards1"] + r["cards2"])
    ratings.rc.append(r["red1"] + r["red2"])
    ratings.corn.append(r["corners1"] + r["corners2"])
    ratings.poss.append(r["poss1"])
    ratings.xg.append(r["xg1"] + r["xg2"])

    total_goals = r["goals1"] + r["goals2"]
    total_goals_list.append(total_goals)
    goal_diffs.append(abs(r["goals1"] - r["goals2"]))

    winner = None
    if r["goals1"] > r["goals2"]:
        winner = t1name
        home_wins += 1
    elif r["goals2"] > r["goals1"]:
        winner = t2name
    else:
        draws += 1

    if winner == underdog_name:
        upsets += 1

    for gt in r["times1"] + r["times2"]:
        if gt <= 90:
            minute_goals[min(gt, 90)] += 1

    if (i + 1) % 2000 == 0:
        elapsed = time.time() - t0
        print(f"  ... {i+1}/{N_MATCHES} done ({elapsed:.1f}s)")

elapsed = time.time() - t0
print(f"\n  Completed {N_MATCHES} matches in {elapsed:.1f}s ({N_MATCHES/elapsed:.0f} matches/sec)")

print(f"\n  {'METRIC':<30s} {'SIMULATED':>12s} {'REAL REFERENCE':>20s} {'VERDICT':>10s}")
print(f"  {'-'*72}")

avg_goals = np.mean(ratings.g)
ref_goals = "2.5-3.0"
verdict = "OK" if 2.0 <= avg_goals <= 3.5 else "FIX"
print(f"  {'Avg goals/game':30s} {avg_goals:>12.2f} {ref_goals:>20s} {verdict:>10s}")

avg_shots = np.mean(ratings.s)
ref_shots = "22-28"
verdict = "OK" if 16 <= avg_shots <= 36 else "FIX"
print(f"  {'Avg total shots/game':30s} {avg_shots:>12.1f} {ref_shots:>20s} {verdict:>10s}")

avg_sot = np.mean(ratings.sot)
ref_sot = "8-12"
verdict = "OK" if 6 <= avg_sot <= 16 else "FIX"
print(f"  {'Avg shots on target/game':30s} {avg_sot:>12.1f} {ref_sot:>20s} {verdict:>10s}")

avg_fouls = np.mean(ratings.f)
ref_fouls = "20-28"
verdict = "OK" if 14 <= avg_fouls <= 36 else "FIX"
print(f"  {'Avg fouls/game':30s} {avg_fouls:>12.1f} {ref_fouls:>20s} {verdict:>10s}")

avg_yc = np.mean(ratings.yc)
ref_yc = "3-5"
verdict = "OK" if 2.0 <= avg_yc <= 7.0 else "FIX"
print(f"  {'Avg yellow cards/game':30s} {avg_yc:>12.1f} {ref_yc:>20s} {verdict:>10s}")

avg_rc = np.mean(ratings.rc)
ref_rc = "0.1-0.3"
verdict = "OK" if avg_rc <= 0.5 else "FIX"
print(f"  {'Avg red cards/game':30s} {avg_rc:>12.2f} {ref_rc:>20s} {verdict:>10s}")

avg_corners = np.mean(ratings.corn)
ref_corners = "9-12"
verdict = "OK" if 5 <= avg_corners <= 18 else "FIX"
print(f"  {'Avg corners/game':30s} {avg_corners:>12.1f} {ref_corners:>20s} {verdict:>10s}")

avg_poss = np.mean(ratings.poss)
print(f"  {'Avg home possession %':30s} {avg_poss:>11.1f}% {'~50%':>20s} {'OK' if 45 <= avg_poss <= 55 else 'FIX':>10s}")

avg_xg = np.mean(ratings.xg)
ref_xg = "2.3-3.0"
verdict = "OK" if 1.8 <= avg_xg <= 3.8 else "FIX"
print(f"  {'Avg xG/game':30s} {avg_xg:>12.2f} {ref_xg:>20s} {verdict:>10s}")

home_pct = home_wins / N_MATCHES * 100
ref_home = "40-50%"
verdict = "OK" if 30 <= home_pct <= 60 else "FIX"
print(f"  {'Home win %':30s} {home_pct:>11.1f}% {ref_home:>20s} {verdict:>10s}")

draw_pct = draws / N_MATCHES * 100
ref_draw = "20-30%"
verdict = "OK" if 15 <= draw_pct <= 35 else "FIX"
print(f"  {'Draw %':30s} {draw_pct:>11.1f}% {ref_draw:>20s} {verdict:>10s}")

upset_pct = upsets / N_MATCHES * 100
ref_upset = "20-35%"
verdict = "OK" if 10 <= upset_pct <= 50 else "FIX"
print(f"  {'Upset %':30s} {upset_pct:>11.1f}% {ref_upset:>20s} {verdict:>10s}")

avg_gd = np.mean(goal_diffs)
print(f"  {'Avg goal difference':30s} {avg_gd:>12.2f} {'~1.5-2.0':>20s} {'OK' if 1.0 <= avg_gd <= 3.0 else 'FIX':>10s}")

clean_sheets = sum(1 for g in total_goals_list if g == 0) / N_MATCHES * 100
ref_cs = "20-30%"
verdict = "OK" if 10 <= clean_sheets <= 40 else "FIX"
print(f"  {'Clean sheet %':30s} {clean_sheets:>11.1f}% {ref_cs:>20s} {verdict:>10s}")

goals_0 = sum(1 for g in total_goals_list if g == 0) / N_MATCHES * 100
goals_1 = sum(1 for g in total_goals_list if g == 1) / N_MATCHES * 100
goals_2 = sum(1 for g in total_goals_list if g == 2) / N_MATCHES * 100
goals_3 = sum(1 for g in total_goals_list if g == 3) / N_MATCHES * 100
goals_4plus = 100 - goals_0 - goals_1 - goals_2 - goals_3
print(f"\n  GOAL DISTRIBUTION:")
print(f"    0 goals: {goals_0:.1f}%  (ref: 20-30%)")
print(f"    1 goal:  {goals_1:.1f}%  (ref: 25-35%)")
print(f"    2 goals: {goals_2:.1f}%  (ref: 20-30%)")
print(f"    3 goals: {goals_3:.1f}%  (ref: 10-18%)")
print(f"    4+ goals:{goals_4plus:.1f}%  (ref: 5-15%)")

print(f"\n  GOAL TIMING (by 15-min blocks):")
blocks = [(0,15), (16,30), (31,45), (46,60), (61,75), (76,90)]
for s, e in blocks:
    block_goals = sum(minute_goals[s:e+1])
    pct = block_goals / sum(minute_goals) * 100 if sum(minute_goals) > 0 else 0
    print(f"    {s:>2d}-{e:>2d}': {block_goals:>5d} goals ({pct:.1f}%)")

# ─────────────────────────────────────────────────────────────
# 2. PLAYER REALISM — SINGLE MATCH ANALYSIS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 2: PLAYER REALISM (1000-match sample)")
print("=" * 70)

N_SEASON = 1000
player_goals = collections.defaultdict(int)
player_assists = collections.defaultdict(int)
player_shots = collections.defaultdict(int)
player_sot = collections.defaultdict(int)
player_tackles = collections.defaultdict(int)
player_interceptions = collections.defaultdict(int)
player_saves = collections.defaultdict(int)
player_yc = collections.defaultdict(int)
player_minutes = collections.defaultdict(int)

stable_team1 = _build_national_team("Brazil")
stable_team2 = _build_national_team("Argentina")
for i in range(N_SEASON):
    t1 = _build_national_team("Brazil")
    t2 = _build_national_team("Argentina")

    engine = RealisticMatchEngine()
    engine.__init__()
    r = engine.simulate_match(t1, t2, "Group Stage")

    for p in t1.players + t2.players:
        player_goals[p.name] += p.goals
        player_assists[p.name] += p.assists
        player_shots[p.name] += p.shots
        player_sot[p.name] += p.shots_on_target
        player_tackles[p.name] += p.tackles_won
        player_interceptions[p.name] += p.interceptions
        player_saves[p.name] += p.saves
        player_yc[p.name] += p.yellow_cards
        player_minutes[p.name] += p.minutes_played

elite_attackers = [(n, player_goals[n], player_assists[n], player_shots[n],
                    player_sot[n], player_minutes[n])
                   for n in player_goals if player_minutes[n] > 500 and player_goals[n] > 5]
elite_attackers.sort(key=lambda x: -x[1])
elite_attackers = elite_attackers[:10]

print(f"\n  TOP 10 GOALSCORERS (across {N_SEASON} matches):")
print(f"  {'Player':<18s} {'Goals':>5s} {'Ast':>4s} {'Sh':>4s} {'SoT':>4s} {'Min':>5s} {'G/90':>6s} {'SoT%':>6s}")
print(f"  {'-'*58}")
for name, g, a, sh, sot, mins in elite_attackers:
    g90 = g / (mins / 90) if mins > 0 else 0
    sotpct = sot / sh * 100 if sh > 0 else 0
    print(f"  {name:<18s} {g:>5d} {a:>4d} {sh:>4d} {sot:>4d} {mins:>5d} {g90:>5.2f} {sotpct:>5.1f}%")

top_assisters = [(n, player_assists[n], player_goals[n], player_minutes[n])
                 for n in player_assists if player_minutes[n] > 500 and player_assists[n] > 3]
top_assisters.sort(key=lambda x: -x[1])
top_assisters = top_assisters[:5]
print(f"\n  TOP 5 ASSISTERS:")
print(f"  {'Player':<18s} {'Ast':>5s} {'Goals':>5s} {'Min':>5s} {'A/90':>6s}")
print(f"  {'-'*42}")
for name, a, g, mins in top_assisters:
    a90 = a / (mins / 90) if mins > 0 else 0
    print(f"  {name:<18s} {a:>5d} {g:>5d} {mins:>5d} {a90:>5.2f}")

defenders = [(n, player_tackles[n], player_interceptions[n], player_yc[n], player_minutes[n])
             for n in player_tackles if player_minutes[n] > 500 and player_tackles[n] > 5]
defenders.sort(key=lambda x: -(x[1] + x[2]))
defenders = defenders[:5]
print(f"\n  TOP 5 DEFENSIVE PLAYERS:")
print(f"  {'Player':<18s} {'TkW':>5s} {'Int':>5s} {'YC':>4s} {'Min':>5s} {'Tk/90':>6s}")
print(f"  {'-'*46}")
for name, tk, inte, yc, mins in defenders:
    tk90 = tk / (mins / 90) if mins > 0 else 0
    print(f"  {name:<18s} {tk:>5d} {inte:>5d} {yc:>4d} {mins:>5d} {tk90:>5.2f}")

gk_saves = [(n, player_saves[n], player_minutes[n])
            for n in player_saves if player_minutes[n] > 300 and player_saves[n] > 5]
gk_saves.sort(key=lambda x: -x[1])
gk_saves = gk_saves[:5]
print(f"\n  TOP 5 GOALKEEPERS (by saves):")
print(f"  {'Player':<18s} {'Saves':>5s} {'Min':>5s} {'Sv/90':>6s}")
print(f"  {'-'*40}")
for name, sv, mins in gk_saves:
    sv90 = sv / (mins / 90) if mins > 0 else 0
    print(f"  {name:<18s} {sv:>5d} {mins:>5d} {sv90:>5.2f}")

total_gk_saves = sum(player_saves.values())
total_gk_shots = sum(player_sot.values())
if total_gk_shots > 0:
    save_pct = total_gk_saves / (total_gk_saves + total_gk_shots) * 100
    print(f"\n  GK save %: {save_pct:.1f}% (real ref: 60-75%)")

# ─────────────────────────────────────────────────────────────
# 3. EMERGENT BEHAVIOR
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 3: EMERGENT BEHAVIOR")
print("=" * 70)

N_EMERGENT = 500
lead_protect_wins = 0
lead_protect_total = 0
second_half_goals_first = 0
second_half_goals_trailing = 0
red_card_impact_goals_with = []
red_card_impact_goals_without = []

for i in range(N_EMERGENT):
    t1name = teams_pool[i % len(teams_pool)]
    t2name = teams_pool[(i + 1) % len(teams_pool)]
    if t1name == t2name:
        t2name = teams_pool[(i + 2) % len(teams_pool)]
    t1 = _build_national_team(t1name)
    t2 = _build_national_team(t2name)

    engine = RealisticMatchEngine()
    engine.__init__()
    r = engine.simulate_match(t1, t2, "Group Stage")

    g1, g2 = r["goals1"], r["goals2"]
    xg1, xg2 = r["xg1"], r["xg2"]
    red1, red2 = r["red1"], r["red2"]

    if xg1 > xg2 * 1.3:
        lead_protect_total += 1
        if g1 > g2:
            lead_protect_wins += 1

    if g1 > g2:
        second_half_goals_first += sum(1 for t in r["times1"] if t > 45)
        second_half_goals_trailing += sum(1 for t in r["times2"] if t > 45)
    elif g2 > g1:
        second_half_goals_first += sum(1 for t in r["times2"] if t > 45)
        second_half_goals_trailing += sum(1 for t in r["times1"] if t > 45)

    if red1 or red2:
        total_goals_list_r = g1 + g2
        red_card_impact_goals_with.append(total_goals_list_r)

if lead_protect_total > 0:
    lp_pct = lead_protect_wins / lead_protect_total * 100
    print(f"\n  LEAD PROTECTION: {lp_pct:.1f}% win rate when dominating xG (ref: 60-80%)")

print(f"  SECOND HALF — Leading team goals: {second_half_goals_first}")
print(f"  SECOND HALF — Trailing team goals: {second_half_goals_trailing}")
if second_half_goals_trailing > 0:
    ratio = second_half_goals_first / second_half_goals_trailing
    print(f"  Ratio: {ratio:.2f} (ref: ~1.5 — leading team should score more, trailing pushes)")

if red_card_impact_goals_with:
    avg_goals_red = np.mean(red_card_impact_goals_with)
    print(f"  Goals in matches with red cards: {avg_goals_red:.2f} (ref: slightly fewer than avg)")

# ─────────────────────────────────────────────────────────────
# 4. MATCH FEEL — EVENT SPREAD
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 4: MATCH FEEL (event spacing)")
print("=" * 70)

N_FEEL = 1000
all_event_gaps = []
goalless_streaks = []

for i in range(N_FEEL):
    t1name = teams_pool[i % len(teams_pool)]
    t2name = teams_pool[(i + 1) % len(teams_pool)]
    if t1name == t2name:
        t2name = teams_pool[(i + 2) % len(teams_pool)]
    t1 = _build_national_team(t1name)
    t2 = _build_national_team(t2name)

    engine = RealisticMatchEngine()
    engine.__init__()
    r = engine.simulate_match(t1, t2, "Group Stage")

    event_times = sorted([e[0] for e in engine.key_events])
    if len(event_times) > 1:
        gaps = [event_times[j+1] - event_times[j] for j in range(len(event_times)-1)]
        all_event_gaps.extend(gaps)

    all_goals_times = sorted(r["times1"] + r["times2"])
    if all_goals_times:
        streaks = [all_goals_times[0]]
        for j in range(1, len(all_goals_times)):
            streaks.append(all_goals_times[j] - all_goals_times[j-1])
        goalless_streaks.extend(streaks)

if all_event_gaps:
    avg_gap = np.mean(all_event_gaps)
    median_gap = np.median(all_event_gaps)
    print(f"  Avg event gap: {avg_gap:.2f} min (ref: 2-4 min)")
    print(f"  Median event gap: {median_gap:.2f} min")
    gap_0_3 = sum(1 for g in all_event_gaps if g < 3) / len(all_event_gaps) * 100
    gap_3_6 = sum(1 for g in all_event_gaps if 3 <= g < 6) / len(all_event_gaps) * 100
    gap_6_plus = sum(1 for g in all_event_gaps if g >= 6) / len(all_event_gaps) * 100
    print(f"  Gap distribution: <3min: {gap_0_3:.1f}% | 3-6min: {gap_3_6:.1f}% | 6+min: {gap_6_plus:.1f}%")

if goalless_streaks:
    avg_streak = np.mean(goalless_streaks)
    print(f"  Avg goal interval: {avg_streak:.2f} min (ref: 20-40 min)")

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  ENGINE DECISION CYCLES PER MATCH:")
print(f"    Possessions: 120-160")
print(f"    Actions per possession: 3-10")
print(f"    Total decision cycles: ~360-1600 (typically 500-1000)")
print("=" * 70)
print("  VALIDATION COMPLETE")
print("=" * 70)
