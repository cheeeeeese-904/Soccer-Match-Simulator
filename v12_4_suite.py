"""V12.4 test suite for world_cup.py.

Two steps, so a long run can be split into short seeded batches:

    .venv/bin/python v12_4_suite.py collect --exp baseline --start 0 --count 600
    .venv/bin/python v12_4_suite.py analyze

`collect` plays seeded matches and writes one JSON line per match into
`v124_data/`. `analyze` reads every line and prints the six sections:

  1  scorelines          shape of the final scores, tails and outliers
  2  shot quality        do high-xG chances become goals more often?
  3  finishing           elite v average attackers
  4  goalkeepers         do better keepers concede less?
  5  home advantage      paired fixture, home and away
  6  match events        cards, penalties, corners, offsides, injuries
  7  strength reporting  fixed perspective, stronger side's W-D-L

Every match keeps its seed and its arm, so any outlier can be replayed
with the same seed and the same fixture.
"""

import argparse
import collections
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
from scipy import stats as sps

SRC = open("world_cup.py", encoding="utf-8").read().replace(
    'if __name__ == "__main__":', 'if False:', 1)
W = {"__name__": "v12_4_suite"}
exec(compile(SRC, "world_cup.py", "exec"), W)

ENGINE = W["RealisticMatchEngine"]
ROSTERS = W["ALL_NATIONAL_ROSTERS"]
DEDUP = W["_dedup_roster"]
BUILD_TEAM = W["_build_team"]
TEAM_STYLES = W["_TEAM_STYLES"]
TEAM_AGGR = W["_TEAM_AGGRESSIONS"]

FORWARDS = ("ST", "CF", "LW", "RW", "WF", "AM")
KEEPERS = ("GK",)
# max/min are the widest gap the 1-20 attribute clip allows.
KEEPER_SCALE = {"base": 1.0, "elite": 1.30, "weak": 0.70, "max": 3.0, "min": 0.25}
ELO = 1700          # both sides level on Elo, so attributes carry the test

BASE_SEED = {"baseline": 600000, "finish": 610000, "keeper": 620000,
             "home": 630000, "strength": 640000}

ARMS = {
    "baseline": ["base"],
    "finish": ["base", "high", "low"],
    "keeper": ["base", "elite", "weak", "max", "min"],
    "home": ["paired"],
    "strength": ["strong_home", "strong_away", "strong_home_swap", "equal"],
}

DATA_DIR = os.environ.get("V124_DATA", "v124_data")


# ---------------------------------------------------------------- fixtures

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    W["_AGE_RNG"] = np.random.default_rng(s)
    # world_cup.py generates player attributes from a module-level
    # _ATTR_RNG that the other seeds do not touch. Without this line the
    # same match seed builds a different squad on every run, so nothing is
    # reproducible.
    if "_ATTR_RNG" in W:
        W["_ATTR_RNG"] = np.random.default_rng(s)


def make_team(name, scale=1.0, groups=(), elo=ELO):
    t = BUILD_TEAM(name, DEDUP(ROSTERS[name]), TEAM_STYLES.get(name, "balanced"),
                   elo=elo, aggression=TEAM_AGGR.get(name, 0.5))
    t.elo = elo
    if scale != 1.0:
        for p in t.players:
            if not groups or p.position in groups:
                p.base_attrs = {k: float(np.clip(v * scale, 1.0, 20.0))
                                for k, v in p.base_attrs.items()}
                p.attrs = dict(p.base_attrs)
    t.reset_match_stats(rest_days=2)
    return t


def build_fixture(exp, arm):
    """Return (team1, team2, stage, strong_idx). team1 is the home side."""
    if exp == "baseline":
        return make_team("France"), make_team("Brazil"), "Group Stage", 0
    if exp == "finish":
        s = {"base": 1.0, "high": 1.15, "low": 0.85}[arm]
        return (make_team("France", scale=s, groups=FORWARDS),
                make_team("Brazil"), "Group Stage", 0)
    if exp == "keeper":
        # max/min are the widest contrast the 1-20 attribute clip allows:
        # they show whether the keeper path works at all, elite/weak show
        # whether it is big enough to see in a realistic two-keeper gap.
        s = KEEPER_SCALE[arm]
        return (make_team("France", scale=s, groups=KEEPERS),
                make_team("Brazil"), "Group Stage", 0)
    if exp == "strength":
        if arm == "strong_home":
            return make_team("Spain", 1.12), make_team("Germany", 0.86), "Group Stage", 0
        if arm == "strong_away":
            return make_team("Spain", 0.86), make_team("Germany", 1.12), "Group Stage", 1
        if arm == "strong_home_swap":
            return make_team("Germany", 0.86), make_team("Spain", 1.12), "Group Stage", 1
        return make_team("Spain"), make_team("Germany"), "Group Stage", 0
    raise ValueError(exp)


def take_record(exp, arm, seed, eng, r, strong, pair=None, t1_name=""):
    # shots_detail holds (minute, team, xG, on-target, ?, woodwork, channel).
    # It does not say which shot scored, so each goal is matched back to its
    # shot by team, xG and minute. A goal that VAR overturned is not in
    # goal_details and so stays a no-goal, which is what happened on the pitch.
    pend = []
    for g in (getattr(eng, "goal_details", []) or []):
        tix = 0 if g.get("team") == t1_name else 1
        pend.append([tix, int(g.get("minute", 0)), round(float(g.get("xg", 0.0)), 3), False])
    shots = []
    for item in (r.get("shots_detail") or []):
        tix, xg, minute = int(item[1]), float(item[2]), int(item[0])
        hit = False
        for p in pend:
            if (not p[3] and p[0] == tix and abs(p[1] - minute) <= 3
                    and abs(p[2] - round(xg, 3)) <= 0.0015):
                p[3] = True
                hit = True
                break
        shots.append([tix, round(xg, 4), int(item[3]), int(hit), int(item[6])])
    return {
        "exp": exp, "arm": arm, "seed": seed, "pair": pair, "strong": strong,
        "g": [r["goals1"], r["goals2"]],
        "xg": [round(r["xg1"], 4), round(r["xg2"], 4)],
        "shots": [r["shots1"], r["shots2"]],
        "sot": [r["sot1"], r["sot2"]],
        "poss": [r["poss1"], r["poss2"]],
        "cards": [r["cards1"], r["cards2"]],
        "reds": [r["red1"], r["red2"]],
        "fouls": [r["fouls1"], r["fouls2"]],
        "corners": [r["corners1"], r["corners2"]],
        "offsides": [r["offsides"][0], r["offsides"][1]],
        "pens": [r["pens1"], r["pens2"]],
        "pen_goals": [r["pen_goals1"], r["pen_goals2"]],
        "injuries": len(r.get("injuries") or []),
        # split, because "minor" is a knock the player plays on with and
        # "serious" is the one that forces him off
        "inj_serious": sum(1 for x in (r.get("injuries") or [])
                           if len(x) > 3 and x[3] == "serious"),
        "inj_minor": sum(1 for x in (r.get("injuries") or [])
                         if len(x) > 3 and x[3] == "minor"),
        "subs": len(r.get("substitutions") or []),
        "neutral": bool(r.get("neutral_venue")),
        "shots_detail": shots,
    }


# ---------------------------------------------------------------- collect

def collect(exp, start, count, arm=None):
    os.makedirs(DATA_DIR, exist_ok=True)
    tag = arm or "-"
    path = os.path.join(DATA_DIR, "%s_%s_%05d.jsonl" % (exp, tag, start))
    arms = [arm] if arm else ARMS[exp]
    t0 = time.time()
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        if exp == "home":
            for i in range(start, start + count):
                seed = BASE_SEED["home"] + i
                for slot in (0, 1):
                    seed_all(seed)
                    ta = make_team("France")
                    tb = make_team("Brazil")
                    eng = ENGINE()
                    r = eng.simulate_match(ta, tb, "Group Stage") if slot == 0 \
                        else eng.simulate_match(tb, ta, "Group Stage")
                    rec = take_record("home", "home" if slot == 0 else "away",
                                      seed, eng, r, 0, pair=i,
                                      t1_name=(ta.name if slot == 0 else tb.name))
                    fh.write(json.dumps(rec) + "\n")
                    n += 1
        else:
            for a in arms:
                for i in range(start, start + count):
                    seed = BASE_SEED[exp] + i
                    seed_all(seed)
                    ta, tb, stage, strong = build_fixture(exp, a)
                    eng = ENGINE()
                    r = eng.simulate_match(ta, tb, stage)
                    rec = take_record(exp, a, seed, eng, r, strong, t1_name=ta.name)
                    fh.write(json.dumps(rec) + "\n")
                    n += 1
    dt = time.time() - t0
    print("%s/%s %d..%d: %d matches in %.0fs (%.2f s/match) -> %s"
          % (exp, tag, start, start + count - 1, n, dt, dt / max(1, n), path))


# ---------------------------------------------------------------- helpers

def load(data_dir=DATA_DIR):
    seen = {}
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")))
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (rec["exp"], rec["arm"], rec["seed"], rec["pair"])
                seen[key] = rec
    return list(seen.values())


def arm_of(recs, exp, arm):
    return [r for r in recs if r["exp"] == exp and r["arm"] == arm]


def mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def sd(xs):
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")


def ci95(xs):
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    h = 1.96 * sd(xs) / math.sqrt(len(xs))
    return (mean(xs) - h, mean(xs) + h)


def pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def table(headers, rows, widths=None):
    widths = widths or [max(len(str(h)), 12) for h in headers]
    print("  " + "".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    for row in rows:
        print("  " + "".join(str(c).ljust(w) for c, w in zip(row, widths)))


def z_two_props(k1, n1, k2, n2):
    if min(n1, n2) == 0:
        return 0.0
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    return (p1 - p2) / se


def verdict(ok, text):
    return ("  -> %-7s %s" % ("PASS" if ok else "CHECK", text))


# ---------------------------------------------------------------- 1 scorelines

def sec_scorelines(recs, out):
    base = arm_of(recs, "baseline", "base")
    print("\n== 1. SCORELINES (%d matches, France v Brazil, level Elo) ==" % len(base))
    out["scorelines"] = {"n": len(base)}
    if not base:
        return
    tot = [r["g"][0] + r["g"][1] for r in base]
    gm = mean(tot)
    var = mean([(t - gm) ** 2 for t in tot])
    print("  goals/match          : %.2f   sd %.2f   variance/mean %.2f" % (
        gm, sd(tot), var / gm if gm else float("nan")))
    lam = gm / 2.0
    print("  Poisson reference    : total %.2f  (each side %.2f)" % (gm, lam))
    want = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 0), (0, 1), (1, 2), (0, 2)]
    counts = collections.Counter((r["g"][0], r["g"][1]) for r in base)
    rows = []
    for a, b in want:
        obs = counts[(a, b)]
        exp = sps.poisson.pmf(a, lam) * sps.poisson.pmf(b, lam) * len(base)
        rows.append(["%d-%d" % (a, b), obs, "%.1f%%" % (100.0 * obs / len(base)),
                     "%.1f%%" % (100.0 * exp / len(base)),
                     "%+.1f" % (obs - exp)])
    table(["score", "n", "share", "Poisson", "diff"], rows, [10, 8, 10, 10, 10])
    out["scorelines"]["share"] = {"%d-%d" % (a, b): round(100.0 * c / len(base), 2)
                                  for (a, b), c in counts.items()}

    # goal-distribution shape, chi-square against Poisson
    bins = collections.Counter(min(t, 7) for t in tot)
    obs = [bins.get(k, 0) for k in range(8)]
    exp = [len(base) * sps.poisson.pmf(k, gm) for k in range(7)]
    exp.append(len(base) * (1 - sum(sps.poisson.pmf(k, gm) for k in range(7))))
    chi = sum((o - e) ** 2 / e for o, e in zip(obs, exp) if e > 0)
    # the mean was estimated from the same 1,200 matches, so df = 8 - 1 - 1
    print("  total-goal chi-square: %.1f on 6 df (p %.3f)  [7 means 7+]" % (
        chi, 1 - sps.chi2.cdf(chi, 6)))
    print("  share of matches     : 0-0 %.1f%%  1-0 %.1f%%  1-1 %.1f%%  2-1 %.1f%%  "
          "2-0 %.1f%%  draws %.1f%%" % (
              100.0 * counts[(0, 0)] / len(base), 100.0 * counts[(1, 0)] / len(base),
              100.0 * counts[(1, 1)] / len(base), 100.0 * counts[(2, 1)] / len(base),
              100.0 * counts[(2, 0)] / len(base),
              100.0 * sum(1 for r in base if r["g"][0] == r["g"][1]) / len(base)))

    # tails and outliers
    for k in (6, 7, 8):
        c = sum(1 for t in tot if t >= k)
        print("  P(total >= %d)        : %d matches (%.2f%%)" % (k, c, 100.0 * c / len(base)))
    big = sorted([r for r in base if max(r["g"]) >= 5], key=lambda r: -max(r["g"]))
    print("  biggest wins         : %s" % ", ".join(
        "%d-%d (seed %d)" % (r["g"][0], r["g"][1], r["seed"]) for r in big[:5]) or "none")
    out["scorelines"]["mean"] = round(gm, 3)
    out["scorelines"]["var_over_mean"] = round(var / gm, 3)
    out["scorelines"]["chi2"] = round(chi, 2)
    out["scorelines"]["tail6"] = sum(1 for t in tot if t >= 6)
    verdict(2.3 <= gm <= 3.4, "mean goals %.2f is inside the 2.3-3.4 band of "
            "international football" % gm)
    verdict(var / gm <= 1.35, "spread is near-Poisson (var/mean %.2f, 1.00 is Poisson)"
            % (var / gm))


# ---------------------------------------------------------------- 2 shot quality

BUCKETS = [(0.00, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20),
           (0.20, 0.35), (0.35, 0.50), (0.50, 1.01)]


def sec_shot_quality(recs, out):
    base = arm_of(recs, "baseline", "base")
    print("\n== 2. SHOT QUALITY (%d matches, every shot) ==" % len(base))
    shots = [(s[1], s[3]) for r in base for s in r["shots_detail"]]
    out["shot_quality"] = {"shots": len(shots)}
    if not shots:
        return
    print("  shots recorded       : %d" % len(shots))
    rows = []
    prev = -1.0
    mono = True
    for lo, hi in BUCKETS:
        grp = [(x, y) for x, y in shots if lo <= x < hi]
        if not grp:
            continue
        n = len(grp)
        mx = mean([x for x, _ in grp])
        goals = sum(y for _, y in grp)
        p = goals / n
        se = math.sqrt(max(p * (1 - p) / n, 1e-12))
        ratio = p / mx if mx else float("nan")
        rows.append(["%.2f-%.2f" % (lo, hi), n, "%.3f" % mx, goals,
                     "%.1f%%" % (100 * p), "%.1f%%" % (100 * mx),
                     "%.2f" % ratio, "%.0f%%" % (100 * p) + " +-%.1f" % (196 * se)])
        robust = n >= 30
        if robust and prev >= 0 and p < prev:
            mono = False
        if robust:
            prev = p
    table(["xG band", "shots", "mean xG", "goals", "conv", "expected", "ratio", ""],
          rows, [10, 8, 10, 8, 8, 10, 8, 14])
    tg = sum(y for _, y in shots)
    tx = sum(x for x, _ in shots)
    brier = mean([(x - y) ** 2 for x, y in shots])
    print("  all shots            : %d goals from %.1f xG  (%.1f%% v %.1f%%)" % (
        tg, tx, 100.0 * tg / len(shots), 100.0 * tx / len(shots)))
    print("  Brier score          : %.4f  (lower is better)" % brier)
    tot_goals = sum(r["g"][0] + r["g"][1] for r in base)
    print("  matched to goals     : %d of %d league goals" % (tg, tot_goals))
    print("  conversion rises with quality: %s  (bands with <30 shots skipped)"
          % ("yes" if mono else "NO - inversion"))

    te = []
    for r in base:
        for i in (0, 1):
            te.append((r["xg"][i], r["g"][i]))
    corr = float(np.corrcoef([a for a, _ in te], [b for _, b in te])[0, 1])
    print("  team-match xG v goals: r = %.2f" % corr)
    xm = mean([a for a, _ in te])
    gmo = mean([b for _, b in te])
    print("  team-match means     : xG %.2f   goals %.2f" % (xm, gmo))
    out["shot_quality"].update({
        "goals": tg, "xg": round(tx, 2),
        "conv": round(tg / len(shots), 4), "brier": round(brier, 4),
        "monotone": bool(mono), "xG_goals_r": round(corr, 3)})
    verdict(mono, "higher-xG bands convert more often" if mono
            else "at least one band breaks the ordering")
    verdict(abs(tg - tx) / max(1e-9, tx) < 0.15,
            "total goals track total xG (%.2f v %.2f)" % (tg, tx))


# ---------------------------------------------------------------- 3 finishing

def sec_finishing(recs, out):
    print("\n== 3. FINISHING (France forwards scaled, Brazil unchanged) ==")
    out["finishing"] = {}
    rows = []
    res = {}
    for arm, label in (("low", "forwards x0.85"), ("base", "forwards x1.00"),
                       ("high", "forwards x1.15")):
        rs = arm_of(recs, "finish", arm)
        if not rs:
            continue
        goals = [r["g"][0] for r in rs]
        shots = [r["shots"][0] for r in rs]
        xg = [r["xg"][0] for r in rs]
        lo, hi = ci95(goals)
        res[arm] = {"n": len(rs), "goals": sum(goals), "gm": mean(goals),
                    "shots": sum(shots), "xg": sum(xg)}
        rows.append([label, len(rs), sum(goals), "%.2f +-%.2f" % (mean(goals), hi - mean(goals)),
                     "%.1f" % mean(shots),
                     "%.3f" % (sum(xg) / max(1, sum(shots))),
                     "%.1f%%" % (100.0 * sum(goals) / max(1, sum(shots))),
                     "%.1f%%" % (100.0 * sum(1 for g in goals if g == 0) / len(goals))])
    table(["forward scaling", "matches", "goals", "goals/match", "shots", "xG/shot",
           "conv", "0-goal games"], rows, [17, 9, 8, 16, 8, 10, 8, 13])
    if "high" in res and "low" in res:
        a, b = res["high"], res["low"]
        pa = a["goals"] / max(1, a["shots"])
        pb = b["goals"] / max(1, b["shots"])
        z = z_two_props(a["goals"], a["shots"], b["goals"], b["shots"])
        d = a["gm"] - b["gm"]
        se = math.sqrt(sd([r["g"][0] for r in arm_of(recs, "finish", "high")]) ** 2 / a["n"]
                       + sd([r["g"][0] for r in arm_of(recs, "finish", "low")]) ** 2 / b["n"])
        print("  high v low           : %+.2f goals/match (SE %.2f, z %+.1f)," % (d, se, d / se if se else 0)
              + " conversion %.1f%% v %.1f%% (z %+.1f)" % (100 * pa, 100 * pb, z))
        out["finishing"]["high_low_goals"] = round(d, 3)
        out["finishing"]["high_low_conv_z"] = round(z, 2)
        verdict(d > 0 and d / se > 2.0 if se else False,
                "elite finishing lifts goals per match")
        verdict(pa < 0.45, "even elite forwards convert only %.1f%% of shots"
                % (100 * pa))


# ---------------------------------------------------------------- 4 keepers

def sec_keepers(recs, out):
    print("\n== 4. GOALKEEPERS (France keeper scaled, Brazil unchanged) ==")
    out["keepers"] = {}
    rows = []
    res = {}
    for arm, label in (("min", "keeper x0.25"), ("weak", "keeper x0.70"),
                       ("base", "keeper x1.00"), ("elite", "keeper x1.30"),
                       ("max", "keeper x3.00")):
        rs = arm_of(recs, "keeper", arm)
        if not rs:
            continue
        conc = [r["g"][1] for r in rs]
        xgc = [r["xg"][1] for r in rs]
        sotf = [r["sot"][1] for r in rs]
        saves = sum(sotf) - sum(conc)
        res[arm] = {"n": len(rs), "conc": sum(conc), "sotf": sum(sotf),
                    "saves": saves, "xgc": sum(xgc)}
        lo, hi = ci95(conc)
        t = make_team("France", scale=KEEPER_SCALE[arm], groups=KEEPERS)
        gk = t.get_gk()
        skill = ((gk.get_effective("reflexes") * 0.5
                  + gk.get_effective("positioning") * 0.3
                  + gk.get_effective("anticipation") * 0.2) / 20.0) if gk else float("nan")
        rows.append([label, len(rs), sum(conc), "%.2f +-%.2f" % (mean(conc), hi - mean(conc)),
                     "%.2f" % mean(xgc), sum(sotf),
                     "%.1f%%" % (100.0 * saves / max(1, sum(sotf))),
                     "%.3f" % skill])
    table(["keeper", "matches", "conceded", "per match", "xG faced", "on target",
           "save%", "skill"], rows, [14, 9, 10, 16, 10, 10, 8, 8])
    for pair, (bad, good) in (("realistic", ("weak", "elite")),
                              ("maximum", ("min", "max"))):
        if bad not in res or good not in res:
            continue
        b, g = res[bad], res[good]
        db = b["conc"] / b["n"]
        dg = g["conc"] / g["n"]
        se = math.sqrt(sd([r["g"][1] for r in arm_of(recs, "keeper", bad)]) ** 2 / b["n"]
                       + sd([r["g"][1] for r in arm_of(recs, "keeper", good)]) ** 2 / g["n"])
        ze = z_two_props(b["saves"], b["sotf"], g["saves"], g["sotf"])
        print("  %-8s %-8s: %+.2f goals conceded/match for the bad keeper (SE %.2f, z %+.1f)"
              % (pair, bad + " v " + good, db - dg, se, (db - dg) / se if se else 0))
        print("  %-8s save rate : bad %.1f%%  good %.1f%%  (z %+.1f)" % (
            pair, 100.0 * b["saves"] / max(1, b["sotf"]),
            100.0 * g["saves"] / max(1, g["sotf"]), ze))
        out["keepers"][pair] = {"bad_conc": round(db, 3), "good_conc": round(dg, 3),
                                "save_z": round(ze, 2)}
        verdict(db - dg > 0 and (db - dg) / se > 2.0 if se else False,
                "%s keeper gap: the weaker keeper concedes more" % pair)


# ---------------------------------------------------------------- 5 home

def sec_home(recs, out):
    home = arm_of(recs, "home", "home")
    away = arm_of(recs, "home", "away")
    print("\n== 5. HOME ADVANTAGE (paired fixture: France/Brazil, home slot swapped) ==")
    out["home"] = {}
    if not home:
        return
    by_pair = {}
    for r in home:
        by_pair.setdefault(r["pair"], {})["home"] = r
    for r in away:
        by_pair.setdefault(r["pair"], {})["away"] = r
    pairs = [p for p in by_pair.values() if "home" in p and "away" in p]
    neutral = [p for p in pairs if p["home"]["neutral"]]
    pairs = [p for p in pairs if not p["home"]["neutral"]]
    print("  pairs                : %d used, %d dropped as neutral venue" % (
        len(pairs), len(neutral)))
    if not pairs:
        return
    hw = dr = aw = hg = ag = 0
    pair_diffs = []
    for p in pairs:
        pd = 0
        for slot in ("home", "away"):
            g0, g1 = p[slot]["g"]
            hg += g0
            ag += g1
            hw += int(g0 > g1)
            dr += int(g0 == g1)
            aw += int(g0 < g1)
            pd += g0 - g1
        pair_diffs.append(pd)
    n = 2 * len(pairs)
    # The two matches of a pair share the same squads and seed, so they are
    # not independent. The test runs on one number per pair, not per match.
    diffs = [d / 2.0 for d in pair_diffs]
    t, pv = sps.ttest_1samp(pair_diffs, 0.0)
    print("  matches              : %d (each pair played both ways)" % n)
    print("  home W-D-L           : %d-%d-%d   (%.1f%% / %.1f%% / %.1f%%)" % (
        hw, dr, aw, 100.0 * hw / n, 100.0 * dr / n, 100.0 * aw / n))
    print("  goals                : home %.2f   away %.2f   diff %+.3f (SE %.3f)" % (
        hg / n, ag / n, mean(diffs), sd(diffs) / math.sqrt(n)))
    print("  paired t-test        : t %+.2f, p %.4f  (n=%d pairs, %d matches)" % (
        t, pv, len(pairs), n))
    print("  goal diff CI         : %+.3f to %+.3f" % ci95(diffs))
    out["home"].update({"n": n, "home_win": round(100.0 * hw / n, 2),
                        "draw": round(100.0 * dr / n, 2),
                        "away_win": round(100.0 * aw / n, 2),
                        "goal_diff": round(mean(diffs), 3),
                        "p_value": round(float(pv), 4)})
    verdict(mean(diffs) > 0 and pv < 0.05,
            "home side has a measurable edge (%+.2f goals, p %.3f)"
            % (mean(diffs), pv))
    verdict(100.0 * hw / n < 60, "the edge is reasonable, not a fortress (%.1f%% home wins)"
            % (100.0 * hw / n))

    eq = arm_of(recs, "strength", "equal")
    if eq:
        w = sum(1 for r in eq if r["g"][0] > r["g"][1])
        d = sum(1 for r in eq if r["g"][0] == r["g"][1])
        l = sum(1 for r in eq if r["g"][0] < r["g"][1])
        gl = mean([r["g"][0] for r in eq])
        ga = mean([r["g"][1] for r in eq])
        print("  equal arms (Spain v Germany, %d): home %d-%d-%d, goals %.2f v %.2f" % (
            len(eq), w, d, l, gl, ga))
        out["home"]["equal"] = {"n": len(eq), "wdl": [w, d, l]}


# ---------------------------------------------------------------- 6 events

REFS = {
    "yellows": (3.0, 5.5, "cards both sides"),
    "reds": (0.05, 0.30, "reds both sides"),
    "pens": (0.15, 0.40, "penalties both sides"),
    "corners": (8.0, 12.5, "corners both sides"),
    "offsides": (2.5, 6.5, "offsides both sides"),
    "fouls": (16.0, 27.0, "fouls both sides"),
    "injuries": (0.25, 1.70, "all injuries per match"),
    "injuries_serious": (0.05, 0.40, "forced off"),
    "injuries_minor": (0.20, 1.30, "knocks played on"),
}


def describe(xs):
    return (mean(xs), sd(xs), pct(xs, 50), pct(xs, 95), max(xs),
            sum(1 for x in xs if x == 0) / max(1, len(xs)))


def sec_events(recs, out):
    base = arm_of(recs, "baseline", "base")
    print("\n== 6. MATCH EVENTS (%d matches, counts are per match, both sides) ==" % len(base))
    out["events"] = {}
    if not base:
        return
    series = {
        "yellows": [r["cards"][0] + r["cards"][1] for r in base],
        "reds": [r["reds"][0] + r["reds"][1] for r in base],
        "pens": [r["pens"][0] + r["pens"][1] for r in base],
        "corners": [r["corners"][0] + r["corners"][1] for r in base],
        "offsides": [r["offsides"][0] + r["offsides"][1] for r in base],
        "fouls": [r["fouls"][0] + r["fouls"][1] for r in base],
        "injuries": [r["injuries"] for r in base],
        "injuries_serious": [r.get("inj_serious", 0) for r in base],
        "injuries_minor": [r.get("inj_minor", 0) for r in base],
    }
    rows = []
    flags = []
    for k, xs in series.items():
        m, s, p50, p95, mx, z = describe(xs)
        lo, hi = REFS[k][0], REFS[k][1]
        ok = lo <= m <= hi
        flags.append((k, ok))
        rows.append([k, "%.2f" % m, "%.2f" % s, "%.0f" % p50, "%.1f" % p95, mx,
                     "%.0f%%" % (100 * z), "%.1f-%.1f" % (lo, hi),
                     "PASS" if ok else "CHECK"])
        out["events"][k] = {"mean": round(m, 3), "sd": round(s, 3),
                            "p95": round(p95, 3), "max": mx, "zero_share": round(z, 3)}
    table(["event", "mean", "sd", "p50", "p95", "max", "zero", "ref", "flag"],
          rows, [18, 8, 8, 7, 8, 6, 7, 9, 7])
    pen_conv = sum(r["pen_goals"][0] + r["pen_goals"][1] for r in base)
    pens = sum(series["pens"])
    print("  penalties            : %d taken, %d scored (%.1f%%)" % (
        pens, pen_conv, 100.0 * pen_conv / max(1, pens)))
    print("  substitutions/match  : %.2f" % mean([r["subs"] for r in base]))
    fouls = sum(series["fouls"])
    print("  fouls per yellow     : %.1f" % (fouls / max(1, sum(series["yellows"]))))
    out["events"]["pen_conversion"] = round(pen_conv / max(1, pens), 3)

    # relationships between the counters
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    sh = [r["shots"][0] + r["shots"][1] for r in base]
    gl = [r["g"][0] + r["g"][1] for r in base]
    co = [r["corners"][0] + r["corners"][1] for r in base]
    so = [r["sot"][0] + r["sot"][1] for r in base]
    print("  correlations         : shots-goals r %.2f, shots-on-target-goals r %.2f, "
          "shots-corners r %.2f, fouls-cards r %.2f" % (
              corr(sh, gl), corr(so, gl), corr(sh, co), corr(series["fouls"], series["yellows"])))
    out["events"]["corr"] = {"shots_goals": round(corr(sh, gl), 3),
                             "sot_goals": round(corr(so, gl), 3),
                             "shots_corners": round(corr(sh, co), 3)}
    out["events"]["flags"] = {k: bool(v) for k, v in flags}

    # outliers, with seeds
    print("  outliers:")
    checks = [("cards >= 9", [r["cards"][0] + r["cards"][1] for r in base], 9),
              ("corners >= 20", [r["corners"][0] + r["corners"][1] for r in base], 20),
              ("offsides >= 12", [r["offsides"][0] + r["offsides"][1] for r in base], 12),
              ("penalties >= 2", [r["pens"][0] + r["pens"][1] for r in base], 2),
              ("injuries >= 2", [r["injuries"] for r in base], 2)]
    for label, xs, lim in checks:
        hits = [r["seed"] for r, x in zip(base, xs) if x >= lim]
        print("    %-16s %3d (%.1f%%)  seeds %s" % (
            label, len(hits), 100.0 * len(hits) / len(base),
            ", ".join(str(s) for s in hits[:6])))


# ---------------------------------------------------------------- 7 strength

def sec_strength(recs, out):
    print("\n== 7. STRENGTH REPORTING (stronger side's W-D-L, paired fixture) ==")
    out["strength"] = {}
    rows = []
    for arm, label in (("strong_home", "strong side at home"),
                       ("strong_away", "strong side away"),
                       ("strong_home_swap", "same squads, strong side home"),
                       ("equal", "equal")):
        rs = arm_of(recs, "strength", arm)
        if not rs:
            continue
        w = d = l = 0
        for r in rs:
            s = r["strong"]
            gf, ga = r["g"][s], r["g"][1 - s]
            w += int(gf > ga)
            d += int(gf == ga)
            l += int(gf < ga)
        rows.append([label, len(rs), "%d-%d-%d" % (w, d, l),
                     "%.1f%%" % (100.0 * w / len(rs)),
                     "%.2f v %.2f" % (mean([r["g"][r["strong"]] for r in rs]),
                                      mean([r["g"][1 - r["strong"]] for r in rs]))])
        out["strength"][arm] = {"n": len(rs), "wdl": [w, d, l]}
        # show the old, wrong reading for comparison
        w1 = sum(1 for r in rs if r["g"][0] > r["g"][1])
        d1 = sum(1 for r in rs if r["g"][0] == r["g"][1])
        l1 = sum(1 for r in rs if r["g"][0] < r["g"][1])
        out["strength"][arm]["slot0_wdl"] = [w1, d1, l1]
    table(["fixture", "matches", "stronger W-D-L", "win%", "goals"], rows,
          [32, 9, 16, 8, 14])
    print("  note: 'slot0 W-D-L' in the JSON is goals1 v goals2, the old reading.")
    for arm in ("strong_away",):
        if arm in out["strength"]:
            s0 = out["strength"][arm]["slot0_wdl"]
            print("  away row, old reading: %d-%d-%d -> stronger side: %d-%d-%d"
                  % (s0[0], s0[1], s0[2], s0[2], s0[1], s0[0]))
    if "strong_home" in out["strength"] and "strong_home_swap" in out["strength"]:
        a = out["strength"]["strong_home"]
        b = out["strength"]["strong_home_swap"]
        print("  paired home/away     : strong at home %d-%d-%d, strong away %d-%d-%d"
              % (a["wdl"][0], a["wdl"][1], a["wdl"][2], b["wdl"][0], b["wdl"][1], b["wdl"][2]))
        verdict(a["wdl"][0] > b["wdl"][0],
                "the same strong squad wins more at home")
        verdict(a["wdl"][0] < a["n"], "the strong side still loses some matches")


# ---------------------------------------------------------------- main

def analyze(data_dir, report_path, json_path):
    recs = load(data_dir)
    print("world_cup.py %s   records: %d" % (W.get("VERSION", "?"), len(recs)))
    for exp, arms in ARMS.items():
        rs = [r for r in recs if r["exp"] == exp]
        seeds = sorted(r["seed"] for r in rs)
        span = "%d-%d" % (seeds[0], seeds[-1]) if seeds else "-"
        print("  %-10s %5d matches   seeds %s   arms %s"
              % (exp, len(rs), span, ", ".join(arms)))
    out = {"version": W.get("VERSION", "?"), "records": len(recs)}
    t0 = time.time()
    sec_scorelines(recs, out)
    sec_shot_quality(recs, out)
    sec_finishing(recs, out)
    sec_keepers(recs, out)
    sec_home(recs, out)
    sec_events(recs, out)
    sec_strength(recs, out)
    print("\ndone in %.0fs" % (time.time() - t0))
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("json written: %s" % json_path)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--exp", required=True, choices=list(ARMS))
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--count", type=int, default=100)
    c.add_argument("--arm", default=None)
    a = sub.add_parser("analyze")
    a.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--json", default="v12_4_results.json")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.exp, args.start, args.count, args.arm)
        return 0
    return analyze(args.data, None, args.json)


if __name__ == "__main__":
    sys.exit(main())
