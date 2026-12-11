"""V12 validation suite for world_cup.py.

Runs seeded batches of matches and reports the distributions the engine has to
get right. Every match prints its seed when the result looks extreme, so a
strange result can be reproduced.

    python v12_validation.py                 # default batch sizes
    python v12_validation.py --dist 400      # bigger statistical run
    python v12_validation.py --section 3     # one section only

Sections
  1  tactical identity   (does the style change the actual behaviour?)
  2  team strength       (stronger side wins more, not always, home and away)
  3  spatial behaviour   (ball tracking, pass reach, dribbles, lines)
  4  match statistics    (goal, shot, card, corner, offside distributions)
  5  edge cases          (knockout: extra time, shootouts, cards, injuries)
"""

import argparse
import collections
import json
import math
import random
import sys

import numpy as np

SRC = open("world_cup.py", encoding="utf-8").read().replace(
    'if __name__ == "__main__":', 'if False:', 1)
W = {"__name__": "v12_validation"}
exec(compile(SRC, "world_cup.py", "exec"), W)

ENGINE = W["RealisticMatchEngine"]
ROSTERS = W["ALL_NATIONAL_ROSTERS"]
DEDUP = W["_dedup_roster"]
BUILD_TEAM = W["_build_team"]
STYLES = W["_TEAM_STYLES"]

ANOMALIES = []


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    W["_AGE_RNG"] = np.random.default_rng(s)
    # v12.4: world_cup.py builds attributes from its own module-level RNG.
    # Without reseeding it the same seed gives a different squad each run.
    if "_ATTR_RNG" in W:
        W["_ATTR_RNG"] = np.random.default_rng(s)


def make_team(name, style=None, formation=None, mentality=None, scale=1.0, elo=None):
    roster = DEDUP(ROSTERS[name])
    st = style or STYLES.get(name, "balanced")
    el = int(1000 + (W["NATIONAL_TEAMS_DB"].get(name, 60) ** 1.5) * 1.2)
    if elo is not None:
        el = elo
    t = BUILD_TEAM(name, roster, st, elo=el,
                   aggression=W["_TEAM_AGGRESSIONS"].get(name, 0.5))
    t.reset_match_stats(rest_days=2)
    t.elo = el
    if formation:
        t.formation = formation
    if mentality:
        t.mentality = mentality
        t.tactical_state["current_mentality"] = mentality
    if scale != 1.0:
        for p in t.players:
            p.base_attrs = {k: float(np.clip(v * scale, 1.0, 20.0))
                            for k, v in p.base_attrs.items()}
            p.attrs = dict(p.base_attrs)
    return t


def play(s, ta, tb, stage="Group Stage"):
    seed_all(s)
    eng = ENGINE()
    r = eng.simulate_match(ta, tb, stage)
    r["_seed"] = s
    return eng, r, ta, tb


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def sd(xs):
    xs = [x for x in xs if x is not None]
    return float(np.std(xs)) if xs else float("nan")


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    return float(np.percentile(xs, q))


def line(*cells):
    print("  " + "".join(str(c).ljust(12) for c in cells))


def note(seed_v, text):
    ANOMALIES.append((seed_v, text))
    print("    ! seed %-6d %s" % (seed_v, text))


# ---------------------------------------------------------------- instruments

PASS_DISTS = []
INTERCEPTIONS = [0]
BALL_STALE = [0]
BALL_CHECKS = [0]
DRIBBLE_OK = [0]
DRIBBLE_MOVED = [0]
FORCED_PASSES = [0]
DEF_LINES = {0: [], 1: []}
CB_PX = {0: [], 1: []}
WINGER_Y = {0: [], 1: []}
FULLBACK_X = {0: [], 1: []}
STRIKER_X = {0: [], 1: []}
SPATIAL_SAMPLES = [0]

_orig_advance = ENGINE._advance_spatial


def _advance(self, team, opponent, holder, phase="SETTLED"):
    _orig_advance(self, team, opponent, holder, phase)
    if not getattr(self, "_spatial_ready", False) or holder is None:
        return
    BALL_CHECKS[0] += 1
    if abs(self.space.ball[0] - holder.px) > 1e-9 or abs(self.space.ball[1] - holder.py) > 1e-9:
        BALL_STALE[0] += 1
    idx = 0 if team is self.teams[0] else 1
    DEF_LINES[1 - idx].append(self.space.def_line[1 - idx])
    SPATIAL_SAMPLES[0] += 1
    for p in (self.teams[0].on_pitch() + self.teams[1].on_pitch()):
        if not hasattr(p, "px"):
            continue
        ti = 0 if p in self.teams[0].on_pitch() else 1
        if p.position == "CB":
            CB_PX[ti].append(p.px)
        elif p.position in ("LW", "RW"):
            WINGER_Y[ti].append(p.py)
        elif p.position in ("LB", "RB"):
            FULLBACK_X[ti].append(p.px)
        elif p.position == "ST":
            STRIKER_X[ti].append(p.px)


_orig_pass = ENGINE._resolve_pass


def _pass(self, carrier, options, opponent, pass_risk, chain_length=1,
          team=None, phase="SETTLED"):
    r = _orig_pass(self, carrier, options, opponent, pass_risk, chain_length, team, phase)
    FORCED_PASSES[0] = int(getattr(self, "forced_passes", 0))
    tgt = r.get("target") if isinstance(r, dict) else None
    if tgt is not None and hasattr(carrier, "px"):
        PASS_DISTS.append(self._player_distance_factor(carrier, tgt))
    return r


_orig_dribble = ENGINE._resolve_dribble


def _dribble(self, carrier, opponent):
    before = getattr(carrier, "px", 0.5)
    r = _orig_dribble(self, carrier, opponent)
    if r:
        DRIBBLE_OK[0] += 1
        if getattr(carrier, "px", 0.5) > before + 1e-9:
            DRIBBLE_MOVED[0] += 1
    return r


ENGINE._advance_spatial = _advance
ENGINE._resolve_pass = _pass
ENGINE._resolve_dribble = _dribble


def reset_instruments():
    PASS_DISTS.clear()
    for d in (DEF_LINES, CB_PX, WINGER_Y, FULLBACK_X, STRIKER_X):
        d[0].clear(); d[1].clear()
    for c in (INTERCEPTIONS, BALL_STALE, BALL_CHECKS, DRIBBLE_OK, DRIBBLE_MOVED,
              SPATIAL_SAMPLES, FORCED_PASSES):
        c[0] = 0


# ---------------------------------------------------------------- section 1

def section_tactics(n):
    print("\n== 1. TACTICAL IDENTITY (each style vs balanced, %d matches) ==" % n)
    line("style", "poss%", "pass%", "long%", "shots", "goals", "poss/card", "shots/card")
    base = None
    for style in ("possession", "balanced", "direct", "counter"):
        poss, comp, long_share, shots, goals = [], [], [], [], []
        for i in range(n):
            s = 10_000 + i
            s_style = style
            ta = make_team("France", style=s_style)
            tb = make_team("Brazil")
            eng, r, _, _ = play(s, ta, tb)
            kinds = eng.pass_kinds
            tot = max(1, sum(kinds.values()))
            long_share.append((kinds["long"] + kinds["switch"]) / tot)
            poss.append(r["poss1"])
            pa = sum(p.passes_attempted for p in ta.players)
            pc = sum(p.passes_completed for p in ta.players)
            comp.append(100.0 * pc / max(1, pa))
            shots.append(r["shots1"])
            goals.append(r["goals1"])
        row = [style, round(mean(poss), 1), round(mean(comp), 1),
               round(100 * mean(long_share), 1), round(mean(shots), 2),
               round(mean(goals), 2), round(sd(poss), 1), round(sd(shots), 1)]
        line(*row)
        if style == "balanced":
            base = row
    print("  checks: possession football plays shorter passes than direct football;")
    print("  possession share and shot volume differ by style, not only by chance.")


# ---------------------------------------------------------------- section 2

def section_strength(n):
    print("\n== 2. TEAM STRENGTH (%d matches per setup) ==" % n)
    setups = [
        ("strong v weak   (home)", 1.12, 0.86),
        ("strong v weak   (away)", 0.86, 1.12),
        ("equal v equal", 1.0, 1.0),
    ]
    line("setup", "stronger W-D-L", "goals", "xG", "shots")
    for label, sa, sb in setups:
        w = d = l = 0
        gl, gx, sh = [], [], []
        # v12.4: count from the stronger side. Before, W-D-L always compared
        # goals1 with goals2, so the away row was read as if the strong side
        # were team 1, and its 6-11-13 looked like the strong side losing.
        strong = 0 if sa >= sb else 1
        for i in range(n):
            s = 20_000 + i
            ta = make_team("Spain", scale=sa)
            tb = make_team("Germany", scale=sb)
            eng, r, _, _ = play(s, ta, tb)
            gf = r["goals1"] if strong == 0 else r["goals2"]
            ga = r["goals2"] if strong == 0 else r["goals1"]
            if gf > ga:
                w += 1
            elif gf == ga:
                d += 1
            else:
                l += 1
            gl.append(r["goals1"] + r["goals2"])
            gx.append(r["xg1"] + r["xg2"])
            sh.append(r["shots1"] + r["shots2"])
            if r["red1"] + r["red2"] >= 2:
                note(s, "%d red cards in %d-%d" % (r["red1"] + r["red2"],
                                                   r["goals1"], r["goals2"]))
            if gl[-1] >= 8:
                note(s, "high score %d-%d" % (r["goals1"], r["goals2"]))
        line(label, "%d-%d-%d" % (w, d, l), round(mean(gl), 2),
             round(mean(gx), 2), round(mean(sh), 2))
    paired_home_test(n)


def paired_home_test(n):
    """Play the same two squads home and away, one pair per seed.

    The strength rows above keep Spain first and only swap the attribute
    scaling, so a home edge and a strength edge cannot be told apart. Here
    both matches of a pair use the same squads and the same seed, and only
    the home slot changes.
    """
    print("  paired fixture (same squads, home slot swapped, %d pairs)" % n)
    hw = dr = aw = 0
    used = 0
    for i in range(n):
        s = 21_000 + i
        seed_all(s)
        ta = make_team("Spain")
        tb = make_team("Germany")
        eng1, r1, _, _ = play(s, ta, tb)
        if r1["neutral_venue"]:
            continue
        seed_all(s)
        ta2 = make_team("Spain")
        tb2 = make_team("Germany")
        eng2, r2, _, _ = play(s, tb2, ta2)
        used += 1
        for r in (r1, r2):
            # the home side is team 1 in both matches by construction
            if r["goals1"] > r["goals2"]:
                hw += 1
            elif r["goals1"] == r["goals2"]:
                dr += 1
            else:
                aw += 1
    if not used:
        print("    no non-neutral pairs")
        return
    tot = 2 * used
    print("    home W-D-L        : %d-%d-%d  (%.1f%% home wins, %.1f%% neutral venue dropped)"
          % (hw, dr, aw, 100.0 * hw / tot, 100.0 * (n - used) / n))


def check_pass_fallback():
    """Confirm that no reachable man means the nearest man, not every man."""
    seed_all(7)
    ta = make_team("France")
    tb = make_team("Brazil")
    eng = ENGINE()
    eng.teams = [ta, tb]
    eng._init_spatial(ta, tb)
    eng.current_minute = 30
    eng.match_end = 90
    carrier = [p for p in ta.on_pitch() if p.position != "GK"][0]
    carrier.px, carrier.py = 0.05, 0.5
    mates = [p for p in ta.on_pitch() if p is not carrier]
    for p in mates:
        p.px, p.py = 0.97, 0.5
    try:
        r = eng._resolve_pass(carrier, mates, tb, 1.2, 1, ta, "SETTLED")
    except Exception as exc:      # noqa: BLE001
        print("  pass fallback        : FAILED (%r)" % (exc,))
        return False
    ok = eng.forced_passes == 1 and r.get("target") in mates
    nearest = min(mates, key=lambda p: eng._player_distance_factor(carrier, p))
    ok = ok and r.get("target") is nearest
    print("  pass fallback        : %s (forced %d, target is nearest: %s)" % (
        "ok" if ok else "FAILED", eng.forced_passes, r.get("target") is nearest))
    return ok


# ---------------------------------------------------------------- section 3

def section_spatial(n):
    print("\n== 3. SPATIAL BEHAVIOUR (%d matches) ==" % n)
    reset_instruments()
    goals, reds = [], []
    for i in range(n):
        s = 30_000 + i
        ta = make_team("France")
        tb = make_team("Brazil")
        eng, r, _, _ = play(s, ta, tb)
        goals.append(r["goals1"] + r["goals2"])
        reds.append(r["red1"] + r["red2"])
        if BALL_STALE[0]:
            note(s, "stale ball position")

    print("  ball checks           : %d samples, %d stale" % (BALL_CHECKS[0], BALL_STALE[0]))
    if PASS_DISTS:
        print("  pass distance         : mean %.2f  p10 %.2f  p50 %.2f  p90 %.2f" % (
            mean(PASS_DISTS), pct(PASS_DISTS, 10), pct(PASS_DISTS, 50), pct(PASS_DISTS, 90)))
    print("  passes played         : %d" % len(PASS_DISTS))
    print("  dribbles won / moved  : %d / %d" % (DRIBBLE_OK[0], DRIBBLE_MOVED[0]))
    print("  defensive line height : home %.2f  away %.2f" % (
        mean(DEF_LINES[0]), mean(DEF_LINES[1])))
    print("  mean CB height        : home %.2f  away %.2f" % (
        mean(CB_PX[0]), mean(CB_PX[1])))
    for ti in (0, 1):
        wy = WINGER_Y[ti]
        inside = sum(1 for v in wy if 0.30 < v < 0.70)
        fx = FULLBACK_X[ti]
        sx = STRIKER_X[ti]
        print("  team %d wingers       : mean |y-0.5| %.2f, inside %.1f%% (n=%d)" % (
            ti + 1, mean([abs(v - 0.5) for v in wy]),
            100.0 * inside / max(1, len(wy)), len(wy)))
        print("  team %d fullbacks    : mean x %.2f, past halfway %.1f%% (n=%d)" % (
            ti + 1, mean(fx), 100.0 * sum(1 for v in fx if v > 0.50) / max(1, len(fx)), len(fx)))
        print("  team %d strikers     : mean x %.2f, deep (<0.60) %.1f%% (n=%d)" % (
            ti + 1, mean(sx), 100.0 * sum(1 for v in sx if v < 0.60) / max(1, len(sx)), len(sx)))
    print("  forced longest ball   : %d" % FORCED_PASSES[0])
    check_pass_fallback()
    print("  goals per match       : %.2f   reds per match: %.2f" % (
        mean(goals), mean(reds)))


# ---------------------------------------------------------------- section 4

def section_stats(n):
    print("\n== 4. MATCH STATISTICS (%d matches, counts are per team) ==" % n)
    keys = ["goals", "shots", "sot", "xg", "fouls", "cards", "corners",
            "offsides", "poss"]
    acc = {k: [] for k in keys}
    reds, injuries, subs = [], [], []
    for i in range(n):
        s = 40_000 + i
        ta = make_team("France")
        tb = make_team("Brazil")
        eng, r, _, _ = play(s, ta, tb)
        for k in keys:
            if k == "goals":
                acc[k].extend([r["goals1"], r["goals2"]])
            elif k == "shots":
                acc[k].extend([r["shots1"], r["shots2"]])
            elif k == "sot":
                acc[k].extend([r["sot1"], r["sot2"]])
            elif k == "xg":
                acc[k].extend([r["xg1"], r["xg2"]])
            elif k == "fouls":
                acc[k].extend([r["fouls1"], r["fouls2"]])
            elif k == "cards":
                acc[k].extend([r["cards1"], r["cards2"]])
            elif k == "corners":
                acc[k].extend([r["corners1"], r["corners2"]])
            elif k == "offsides":
                acc[k].extend([r["offsides"][0], r["offsides"][1]])
            else:
                acc[k].extend([r["poss1"], r["poss2"]])
        reds.append(r["red1"] + r["red2"])
        injuries.append(len(r.get("injuries") or []))
        subs.append(len(r.get("substitutions") or []))
        if r["shots1"] + r["shots2"] > 45 or r["sot1"] + r["sot2"] > 24:
            note(s, "shot volume %d/%d sot %d/%d" % (r["shots1"], r["shots2"],
                                                     r["sot1"], r["sot2"]))
        if r["goals1"] + r["goals2"] >= 8:
            note(s, "high score %d-%d" % (r["goals1"], r["goals2"]))
        if r["cards1"] + r["cards2"] >= 11:
            note(s, "card count %d" % (r["cards1"] + r["cards2"]))

    line("metric", "mean", "sd", "p5", "p50", "p95")
    for k in keys:
        xs = acc[k]
        line(k, round(mean(xs), 2), round(sd(xs), 2), round(pct(xs, 5), 2),
             round(pct(xs, 50), 2), round(pct(xs, 95), 2))
    print("  reds/match        : %.3f" % mean(reds))
    print("  injuries/match    : %.2f" % mean(injuries))
    print("  substitutions     : %.2f" % mean(subs))
    print("  possession sd     : %.1f" % sd(acc["poss"]))
    print("  goals sd          : %.2f" % sd(acc["goals"]))


# ---------------------------------------------------------------- section 5

def section_edges(n):
    print("\n== 5. EDGE CASES (knockout, %d matches) ==" % n)
    pens = 0
    et = 0
    reds = 0
    injuries = 0
    bad = 0
    et_engine = W["simulate_extra_time"]
    for i in range(n):
        s = 50_000 + i
        ta = make_team("France")
        tb = make_team("Brazil")
        try:
            seed_all(s)
            eng = ENGINE()
            r = eng.simulate_match(ta, tb, "Final")
            for t in (ta, tb):
                t._last_goal_details = list(eng.goal_details)
            winner = None
            if r["goals1"] == r["goals2"]:
                et += 1
                winner = et_engine(ta, tb, commentate=False)
                if r["goals1"] == r["goals2"] and ta.goals == tb.goals:
                    pens += 1
            else:
                winner = ta if r["goals1"] > r["goals2"] else tb
        except Exception as exc:      # noqa: BLE001
            bad += 1
            note(s, "crash in knockout: %r" % (exc,))
            continue
        if winner is None or winner not in (ta, tb):
            bad += 1
            note(s, "knockout tie has no winner")
        reds += r["red1"] + r["red2"]
        injuries += len(r.get("injuries") or [])
        for p in ta.players + tb.players:
            if not (0.0 <= getattr(p, "px", 0.5) <= 1.0
                    and 0.0 <= getattr(p, "py", 0.5) <= 1.0):
                bad += 1
                note(s, "player outside the pitch")
        # a shootout leaves the 120-minute score level - that is correct here
        if ta.goals == tb.goals and r["goals1"] != r["goals2"]:
            bad += 1
            note(s, "score went backwards")
    print("  matches              : %d" % n)
    print("  crashes / bad results: %d" % bad)
    print("  level after 90'      : %d" % et)
    print("  decided on penalties : %d" % pens)
    print("  red cards total      : %d" % reds)
    print("  injuries total       : %d" % injuries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tactics", type=int, default=24)
    ap.add_argument("--strength", type=int, default=30)
    ap.add_argument("--spatial", type=int, default=60)
    ap.add_argument("--dist", type=int, default=120)
    ap.add_argument("--edge", type=int, default=20)
    ap.add_argument("--section", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    print("world_cup.py %s" % W.get("VERSION", "?"))
    t0 = __import__("time").time()
    if args.section in (0, 1):
        section_tactics(args.tactics)
    if args.section in (0, 2):
        section_strength(args.strength)
    if args.section in (0, 3):
        section_spatial(args.spatial)
    if args.section in (0, 4):
        section_stats(args.dist)
    if args.section in (0, 5):
        section_edges(args.edge)

    if ANOMALIES:
        print("\n== ANOMALIES (%d) ==" % len(ANOMALIES))
        for s, text in ANOMALIES[:20]:
            print("  seed %-6d %s" % (s, text))
    else:
        print("\n== ANOMALIES: none ==")
    print("\ndone in %.1fs" % (__import__("time").time() - t0))
    if args.json:
        try:
            json.dump({"anomalies": ANOMALIES}, open(args.json, "w"), indent=1)
        except OSError as exc:
            print("could not write json: %r" % (exc,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
