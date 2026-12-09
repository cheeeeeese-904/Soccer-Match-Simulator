"""
"Impossible Football" Detector — v6.2
Looks for unrealistic patterns across large match samples.
"""
import sys, os, time, random, collections
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_src = open(os.path.join(os.path.dirname(__file__), 'world_cup.py'), encoding='utf-8').read()
_src = _src.replace('if __name__ == "__main__":', 'if False:')
exec(compile(_src, 'world_cup.py', 'exec'), globals())

def detect_anomalies(matches=10000):
    team_names = list(ALL_NATIONAL_ROSTERS.keys())
    print(f"Running {matches} matches for anomaly detection...\n", flush=True)

    # Collect per-match and per-player stats
    scorelines = collections.Counter()
    top_scorer_by_match = {}
    defender_goals = collections.defaultdict(int)
    player_goals = collections.defaultdict(int)
    player_positions = {}
    big_wins = 0
    total_goals = 0
    match_types = collections.Counter()
    dominant_upsets = 0
    underdog_shots = 0
    underdog_matches = 0
    p_goals_all = collections.defaultdict(int)
    p_shots_all = collections.defaultdict(int)
    p_positions = {}

    t0 = time.time()
    for i in range(matches):
        t1 = _build_national_team(random.choice(team_names))
        t2 = _build_national_team(random.choice(team_names))
        for p in t1.players + t2.players:
            p_positions[p.name] = p.position
        engine = RealisticMatchEngine()
        r = engine.simulate_match(t1, t2)
        g1, g2 = r["goals1"], r["goals2"]
        total_goals += g1 + g2
        scorelines[(g1, g2)] += 1
        if max(g1, g2) >= 5:
            big_wins += 1
        if g1 + g2 == 0:
            match_types["0-0"] += 1
        elif g1 + g2 >= 6:
            match_types["6+ goals"] += 1
        elif g1 + g2 >= 4:
            match_types["4-5 goals"] += 1
        else:
            match_types["1-3 goals"] += 1
        for p in t1.players + t2.players:
            p_goals_all[p.name] += p.goals
            p_shots_all[p.name] += p.shots
            if p.position in ("CB", "LB", "RB"):
                defender_goals[p.name] += p.goals
        elo1, elo2 = t1.elo, t2.elo
        favorite = t1 if elo1 >= elo2 else t2
        underdog = t2 if elo1 >= elo2 else t1
        favorite_goals = r["goals1"] if favorite == t1 else r["goals2"]
        underdog_goals = r["goals2"] if favorite == t1 else r["goals1"]
        if underdog_goals > favorite_goals:
            dominant_upsets += 1
        underdog_shots += r["shots2"] if favorite == t1 else r["shots1"]
        underdog_matches += 1
        if (i+1) % (matches // 20) == 0:
            print(f"  ...{i+1}/{matches} ({time.time()-t0:.0f}s)")

    elapsed = time.time() - t0
    m = max(1, matches)
    print(f"\n{'='*60}")
    print(f"  ANOMALY REPORT ({matches} matches, {elapsed:.0f}s)")
    print(f"{'='*60}")

    print(f"\n  --- Scoreline Distribution ---")
    top_scores = scorelines.most_common(20)
    for (g1, g2), count in top_scores:
        pct = count / m * 100
        print(f"    {g1}-{g2}: {count} ({pct:.1f}%)")

    print(f"\n  --- Match Type Breakdown ---")
    for t, count in match_types.most_common(5):
        print(f"    {t}: {count} ({count/m*100:.1f}%)")

    print(f"\n  --- Anomaly Checks ---")
    flags = []

    # 1. Defender Golden Boot
    top_def_goals = sorted(defender_goals.items(), key=lambda x: -x[1])[:5]
    if top_def_goals:
        top_def_name, top_def_g = top_def_goals[0]
        top_def_g_p90 = top_def_g / m * 90
        if top_def_g_p90 > 0.15:
            flags.append(f"🚩 High defender scoring: {top_def_name} ({top_def_g} goals, {top_def_g_p90:.2f} G/90)")
        else:
            print(f"    ✓ Defender scoring normal ({top_def_name}: {top_def_g} total, {top_def_g_p90:.3f} G/90)")

    # 2. Big wins (5+ goal margin)
    big_win_pct = big_wins / m * 100
    if big_win_pct > 3:
        flags.append(f"🚩 Too many blowouts: {big_wins} matches with 5+ goal margin ({big_win_pct:.1f}%)")
    else:
        print(f"    ✓ Blowout rate normal ({big_win_pct:.1f}% of matches)")

    # 3. Favorite win rate
    favorite_win_pct = (m - dominant_upsets) / m * 100
    if favorite_win_pct > 90:
        flags.append(f"🚩 Favorites win too often: {favorite_win_pct:.1f}%")
    elif favorite_win_pct < 50:
        flags.append(f"🚩 Favorites win too rarely: {favorite_win_pct:.1f}%")
    else:
        print(f"    ✓ Favorite win rate normal ({favorite_win_pct:.1f}%)")

    # 4. Underdog shot creation
    avg_underdog_shots = underdog_shots / max(1, underdog_matches)
    if avg_underdog_shots < 5:
        flags.append(f"🚩 Underdogs create too few chances: {avg_underdog_shots:.1f} shots/game")
    else:
        print(f"    ✓ Underdog shot creation normal ({avg_underdog_shots:.1f} shots/game)")

    # 5. 0-0 rate
    zero_zero_pct = match_types.get("0-0", 0) / m * 100
    if zero_zero_pct > 15:
        flags.append(f"🚩 Too many 0-0 draws: {zero_zero_pct:.1f}%")
    elif zero_zero_pct < 1:
        flags.append(f"🚩 Too few 0-0 draws: {zero_zero_pct:.1f}%")
    else:
        print(f"    ✓ 0-0 rate normal ({zero_zero_pct:.1f}%)")

    # 6. High-scoring chaos
    high_pct = match_types.get("6+ goals", 0) / m * 100
    if high_pct > 15:
        flags.append(f"🚩 Too many high-scoring games: {high_pct:.1f}% with 6+ goals")
    else:
        print(f"    ✓ High-scoring game rate normal ({high_pct:.1f}%)")

    # 7. Same scoreline repetition
    top_score = top_scores[0] if top_scores else ((0,0), 0)
    top_pct = top_score[1] / m * 100
    if top_pct > 15:
        flags.append(f"🚩 Same scoreline too common: {top_score[0][0]}-{top_score[0][1]} in {top_pct:.1f}% of matches")
    else:
        print(f"    ✓ Scoreline diversity normal (top: {top_score[0][0]}-{top_score[0][1]} in {top_pct:.1f}%)")

    # 8. Goals per game
    gpg = total_goals / m
    if gpg < 1.5:
        flags.append(f"🚩 Too few goals per game: {gpg:.2f}")
    elif gpg > 4.5:
        flags.append(f"🚩 Too many goals per game: {gpg:.2f}")
    else:
        print(f"    ✓ Goals per game normal ({gpg:.2f})")

    print(f"\n  --- Results ---")
    if flags:
        print(f"  Found {len(flags)} anomalies:")
        for f in flags:
            print(f"    {f}")
    else:
        print(f"  ✓ No anomalies detected — engine behavior is realistic")

    return flags

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    detect_anomalies(n)
