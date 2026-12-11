"""V12.2 tactical matrix: same teams, six style setups, many seeded matches.

The point is not "which tactic wins".  The point is whether each tactic
creates a recognisable fingerprint:

  * possession and passing patterns
  * pressing intensity and turnovers
  * counterattacks and transition chances
  * shot locations and shot quality
  * defensive shape and space conceded

Both teams use the same roster, the same player attributes, the same roles,
the same formation and the same mentality.  Only the style changes.  Every
match is played at a neutral venue (stage "Final") so there is no home edge.
The same seed list is used for every setup, so the comparison is paired.

    python v12_tactic_matrix.py --matches 100
    python v12_tactic_matrix.py --matches 10 --json out.json
"""

import argparse
import collections
import copy
import json
import math
import random
import time

import numpy as np

SRC = open("world_cup.py", encoding="utf-8").read().replace(
    'if __name__ == "__main__":', 'if False:', 1)
W = {"__name__": "v12_tactic_matrix"}
exec(compile(SRC, "world_cup.py", "exec"), W)

ENGINE = W["RealisticMatchEngine"]
ROSTERS = W["ALL_NATIONAL_ROSTERS"]
DEDUP = W["_dedup_roster"]
BUILD_TEAM = W["_build_team"]

STYLES = ("balanced", "possession", "gegenpress", "direct")
SETUPS = (
    ("Both Balanced", "balanced", "balanced"),
    ("Both Possession", "possession", "possession"),
    ("Both Gegenpress", "gegenpress", "gegenpress"),
    ("Both Direct", "direct", "direct"),
    ("Possession v Gegenpress", "possession", "gegenpress"),
    ("Direct v Balanced", "direct", "balanced"),
)

BUILD_SEED = 777
ELO = 1700
AGGRESSION = 0.5
FORMATION = "4-3-3"
MENTALITY = "Balanced"


# ---------------------------------------------------------------- instruments

def new_pass():
    return {"att": 0, "comp": 0, "dist": [], "kind": collections.Counter(),
            "phase": collections.Counter()}


def new_shot():
    return {"n": 0, "xg": 0.0, "channels": collections.Counter(),
            "xg_ch": collections.Counter(), "dist": [],
            "phase": collections.Counter(), "xg_phase": collections.Counter()}


def new_shape():
    return {"line": [], "width": [], "depth": [], "nearest": [], "within": []}


def new_press():
    return {"att": 0, "wins": 0}


def new_drib():
    return {"att": 0, "won": 0}


STATS = {}


def reset_stats():
    STATS.clear()
    STATS["pass"] = [new_pass(), new_pass()]
    STATS["shot"] = [new_shot(), new_shot()]
    STATS["shape"] = [new_shape(), new_shape()]
    STATS["press"] = [new_press(), new_press()]
    STATS["dribble"] = [new_drib(), new_drib()]
    STATS["interceptions"] = [0, 0]
    STATS["turnovers"] = [0, 0]
    STATS["phases"] = [collections.Counter(), collections.Counter()]


_orig_pass = ENGINE._resolve_pass
_orig_recycle = ENGINE._resolve_recycle
_orig_shot = ENGINE._process_shot
_orig_gp = ENGINE._maybe_gegenpress
_orig_int = ENGINE._handle_interception
_orig_drib = ENGINE._resolve_dribble
_orig_phase = ENGINE._determine_phase
_orig_adv = ENGINE._advance_spatial


def _team_idx(self, team):
    if not getattr(self, "teams", None):
        return None
    if team is self.teams[0]:
        return 0
    if team is self.teams[1]:
        return 1
    return None


def _pass(self, carrier, options, opponent, pass_risk, chain_length=1,
          team=None, phase="SETTLED"):
    r = _orig_pass(self, carrier, options, opponent, pass_risk, chain_length,
                   team, phase)
    idx = _team_idx(self, team)
    if idx is None:
        return r
    d = STATS["pass"][idx]
    d["att"] += 1
    if r.get("outcome") == "completed":
        d["comp"] += 1
        tgt = r.get("target")
        if tgt is not None:
            dist = self._player_distance_factor(carrier, tgt)
            d["dist"].append(dist)
            d["kind"][self._pass_kind(carrier, tgt)] += 1
            d["phase"][phase] += 1
    else:
        STATS["turnovers"][idx] += 1
    return r


def _recycle(self, team, opponent, carrier, team_idx, minute, phase):
    r = _orig_recycle(self, team, opponent, carrier, team_idx, minute, phase)
    d = STATS["pass"][team_idx]
    d["att"] += 1
    if r.get("outcome") == "completed":
        d["comp"] += 1
        tgt = r.get("target")
        if tgt is not None:
            dist = self._player_distance_factor(carrier, tgt)
            d["dist"].append(dist)
            d["kind"]["short" if dist <= 0.28 else "medium"] += 1
            d["phase"][phase] += 1
    else:
        STATS["turnovers"][team_idx] += 1
    return r


def _shot(self, team, opponent, shooter, minute, team_idx, form, motiv,
          stage_mod, red, red_min, chain_length, phase="SETTLED", *args, **kwargs):
    before = len(self.shots_detail)
    dist = self._position_distance(shooter) if shooter is not None else None
    r = _orig_shot(self, team, opponent, shooter, minute, team_idx, form, motiv,
                   stage_mod, red, red_min, chain_length, phase, *args, **kwargs)
    if len(self.shots_detail) > before:
        detail = self.shots_detail[-1]
        xg = float(detail[2])
        ch = int(detail[6])
        d = STATS["shot"][team_idx]
        d["n"] += 1
        d["xg"] += xg
        d["channels"][ch] += 1
        d["xg_ch"][ch] += xg
        if dist is not None:
            d["dist"].append(dist)
        d["phase"][phase] += 1
        d["xg_phase"][phase] += xg
    return r


def _gp(self, team_idx, minute, ball_state):
    r = _orig_gp(self, team_idx, minute, ball_state)
    STATS["press"][team_idx]["att"] += 1
    if r and r.get("team") == team_idx:
        STATS["press"][team_idx]["wins"] += 1
        STATS["turnovers"][1 - team_idx] += 1
    return r


def _int(self, opponent, interceptor):
    idx = _team_idx(self, opponent)
    if idx is not None:
        STATS["interceptions"][idx] += 1
        STATS["turnovers"][1 - idx] += 1
    return _orig_int(self, opponent, interceptor)


def _drib(self, carrier, opponent):
    r = _orig_drib(self, carrier, opponent)
    idx = self._team_idx_of(carrier)
    if idx is not None:
        STATS["dribble"][idx]["att"] += 1
        if r:
            STATS["dribble"][idx]["won"] += 1
        else:
            STATS["turnovers"][idx] += 1
    return r


def _phase(self, carrier, chain_length, last_poss_team, last_poss_result, team_idx):
    p = _orig_phase(self, carrier, chain_length, last_poss_team,
                    last_poss_result, team_idx)
    STATS["phases"][team_idx][p] += 1
    return p


def _adv(self, team, opponent, holder, phase="SETTLED"):
    _orig_adv(self, team, opponent, holder, phase)
    if not getattr(self, "_spatial_ready", False) or holder is None:
        return
    idx = _team_idx(self, team)
    if idx is None:
        return
    didx = 1 - idx
    defenders = [p for p in opponent.on_pitch() if p.position != "GK"]
    if not defenders:
        return
    xs = [p.px for p in defenders]
    ys = [p.py for p in defenders]
    back = [p.px for p in defenders if p.position in ("CB", "LB", "RB")] or xs
    bx, by = 1.0 - self.space.ball[0], 1.0 - self.space.ball[1]
    dists = sorted(float(np.hypot(p.px - bx, p.py - by)) for p in defenders)
    d = STATS["shape"][didx]
    d["line"].append(float(np.mean(back)))
    d["width"].append(float(max(ys) - min(ys)))
    d["depth"].append(float(max(xs) - min(xs)))
    d["nearest"].append(dists[0])
    d["within"].append(sum(1 for v in dists if v <= 0.15))


ENGINE._resolve_pass = _pass
ENGINE._resolve_recycle = _recycle
ENGINE._process_shot = _shot
ENGINE._maybe_gegenpress = _gp
ENGINE._handle_interception = _int
ENGINE._resolve_dribble = _drib
ENGINE._determine_phase = _phase
ENGINE._advance_spatial = _adv


# ---------------------------------------------------------------- match setup

def build_team(name, style, seed=BUILD_SEED):
    random.seed(seed)
    np.random.seed(seed)
    W["_AGE_RNG"] = np.random.default_rng(seed)
    t = BUILD_TEAM(name, DEDUP(ROSTERS["France"]), style, elo=ELO,
                   aggression=AGGRESSION)
    t.reset_match_stats(rest_days=2)
    t.elo = ELO
    t.formation = FORMATION
    t.mentality = MENTALITY
    t.tactical_state["current_mentality"] = MENTALITY
    return t


def build_pair(style_a, style_b):
    a = build_team("Blue", style_a)
    b = build_team("Red", style_b)
    for p in b.players:
        p.name = "R " + p.name
    return a, b


def run_match(seed, style_a, style_b):
    a, b = build_pair(style_a, style_b)
    reset_stats()
    random.seed(seed)
    np.random.seed(seed)
    W["_AGE_RNG"] = np.random.default_rng(seed)
    eng = ENGINE()
    r = eng.simulate_match(a, b, "Final")
    return a, b, eng, r


# ---------------------------------------------------------------- extraction

def side_row(idx, r, team):
    other = 1 - idx
    d = STATS
    pass_d = d["pass"][idx]
    shot_d = d["shot"][idx]
    shape_d = d["shape"][idx]
    kind_total = max(1, sum(pass_d["kind"].values()))
    shot_total = max(1, shot_d["n"])
    xg_total = max(1e-9, shot_d["xg"])
    return {
        "goals": r["goals1"] if idx == 0 else r["goals2"],
        "conceded": r["goals2"] if idx == 0 else r["goals1"],
        "shots": r["shots1"] if idx == 0 else r["shots2"],
        "sot": r["sot1"] if idx == 0 else r["sot2"],
        "xg": r["xg1"] if idx == 0 else r["xg2"],
        "conceded_shots": r["shots2"] if idx == 0 else r["shots1"],
        "conceded_xg": r["xg2"] if idx == 0 else r["xg1"],
        "poss": r["poss1"] if idx == 0 else r["poss2"],
        "fouls": r["fouls1"] if idx == 0 else r["fouls2"],
        "cards": r["cards1"] if idx == 0 else r["cards2"],
        "reds": r["red1"] if idx == 0 else r["red2"],
        "corners": r["corners1"] if idx == 0 else r["corners2"],
        "passes": sum(p.passes_attempted for p in team.players),
        "passes_comp": sum(p.passes_completed for p in team.players),
        "pass_dist": list(pass_d["dist"]),
        "pass_kind": collections.Counter(pass_d["kind"]),
        "long_share": (pass_d["kind"]["long"] + pass_d["kind"]["switch"]) / kind_total,
        "through_share": pass_d["kind"]["through"] / kind_total,
        "press_att": d["press"][idx]["att"],
        "press_wins": d["press"][idx]["wins"],
        "interceptions": d["interceptions"][idx],
        "dribbles_att": d["dribble"][idx]["att"],
        "dribbles_won": d["dribble"][idx]["won"],
        "turnovers": d["turnovers"][idx],
        "phases": collections.Counter(d["phases"][idx]),
        "shot_phase": collections.Counter(shot_d["phase"]),
        "shot_xg_phase": collections.Counter(shot_d["xg_phase"]),
        "shot_channels": collections.Counter(shot_d["channels"]),
        "shot_xg_ch": collections.Counter(shot_d["xg_ch"]),
        "shot_dist": list(shot_d["dist"]),
        "trans_shots": shot_d["phase"]["COUNTER"] + shot_d["phase"]["TRANSITION"],
        "trans_xg": shot_d["xg_phase"]["COUNTER"] + shot_d["xg_phase"]["TRANSITION"],
        "trans_share": (shot_d["phase"]["COUNTER"] + shot_d["phase"]["TRANSITION"]) / shot_total,
        "trans_xg_share": (shot_d["xg_phase"]["COUNTER"] + shot_d["xg_phase"]["TRANSITION"]) / xg_total,
        "line": list(shape_d["line"]),
        "width": list(shape_d["width"]),
        "depth": list(shape_d["depth"]),
        "nearest": list(shape_d["nearest"]),
        "within": list(shape_d["within"]),
        "poss_wins": r["poss_wins"][idx],
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    return float(np.percentile(xs, q))


def fmt(x, nd=2):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "-"
    return ("%." + str(nd) + "f") % x


# ---------------------------------------------------------------- reporting

def setup_summary(rows, style_a, style_b):
    n = len(rows)
    w = d = l = 0
    for row in rows:
        ga, gb = row["a"]["goals"], row["b"]["goals"]
        if ga > gb:
            w += 1
        elif ga == gb:
            d += 1
        else:
            l += 1
    a = [row["a"] for row in rows]
    b = [row["b"] for row in rows]
    return {
        "n": n, "w": w, "d": d, "l": l,
        "win_pct": 100.0 * w / n,
        "goals_a": mean([x["goals"] for x in a]),
        "goals_b": mean([x["goals"] for x in b]),
        "shots_a": mean([x["shots"] for x in a]),
        "shots_b": mean([x["shots"] for x in b]),
        "xg_a": mean([x["xg"] for x in a]),
        "xg_b": mean([x["xg"] for x in b]),
        "poss_a": mean([x["poss"] for x in a]),
        "poss_b": mean([x["poss"] for x in b]),
        "pass_pct_a": 100.0 * sum(x["passes_comp"] for x in a) / max(1, sum(x["passes"] for x in a)),
        "pass_pct_b": 100.0 * sum(x["passes_comp"] for x in b) / max(1, sum(x["passes"] for x in b)),
        "long_a": 100.0 * mean([x["long_share"] for x in a]),
        "long_b": 100.0 * mean([x["long_share"] for x in b]),
        "press_wins_a": mean([x["press_wins"] for x in a]),
        "press_wins_b": mean([x["press_wins"] for x in b]),
        "interceptions_a": mean([x["interceptions"] for x in a]),
        "interceptions_b": mean([x["interceptions"] for x in b]),
        "turnovers_a": mean([x["turnovers"] for x in a]),
        "turnovers_b": mean([x["turnovers"] for x in b]),
        "trans_shots_a": mean([x["trans_shots"] for x in a]),
        "trans_shots_b": mean([x["trans_shots"] for x in b]),
        "trans_xg_a": mean([x["trans_xg"] for x in a]),
        "trans_xg_b": mean([x["trans_xg"] for x in b]),
        "line_a": mean([mean(x["line"]) for x in a]),
        "line_b": mean([mean(x["line"]) for x in b]),
        "nearest_a": mean([mean(x["nearest"]) for x in a]),
        "nearest_b": mean([mean(x["nearest"]) for x in b]),
        "within_a": mean([mean(x["within"]) for x in a]),
        "within_b": mean([mean(x["within"]) for x in b]),
        "conceded_xg_a": mean([x["conceded_xg"] for x in a]),
        "conceded_xg_b": mean([x["conceded_xg"] for x in b]),
        "fouls_a": mean([x["fouls"] for x in a]),
        "fouls_b": mean([x["fouls"] for x in b]),
        "cards_a": mean([x["cards"] for x in a]),
        "cards_b": mean([x["cards"] for x in b]),
        "style_a": style_a, "style_b": style_b,
    }


def style_summary(rows, style):
    sides = []
    for row in rows:
        if row["style_a"] == style:
            sides.append(row["a"])
        if row["style_b"] == style:
            sides.append(row["b"])
    if not sides:
        return None
    n = len(sides)
    passes = sum(x["passes"] for x in sides)
    comp = sum(x["passes_comp"] for x in sides)
    shots = sum(x["shots"] for x in sides)
    xg = sum(x["xg"] for x in sides)
    kind = collections.Counter()
    channels = collections.Counter()
    xg_ch = collections.Counter()
    shot_phase = collections.Counter()
    shot_xg_phase = collections.Counter()
    for x in sides:
        kind.update(x["pass_kind"])
        channels.update(x["shot_channels"])
        xg_ch.update(x["shot_xg_ch"])
        shot_phase.update(x["shot_phase"])
        shot_xg_phase.update(x["shot_xg_phase"])
    kind_total = max(1, sum(kind.values()))
    shot_total = max(1, shots)
    xg_total = max(1e-9, xg)
    return {
        "style": style, "n": n,
        "poss": mean([x["poss"] for x in sides]),
        "passes": passes / n,
        "pass_pct": 100.0 * comp / max(1, passes),
        "passes_per_poss": passes / max(1, sum(x["poss_wins"] for x in sides)),
        "press_rate": 100.0 * sum(x["press_wins"] for x in sides) / max(1, sum(x["press_att"] for x in sides)),
        "pass_dist": mean([v for x in sides for v in x["pass_dist"]]),
        "long_share": 100.0 * (kind["long"] + kind["switch"]) / kind_total,
        "through_share": 100.0 * kind["through"] / kind_total,
        "shots": shots / n,
        "xg": xg / n,
        "xg_per_shot": xg / shot_total,
        "goals": mean([x["goals"] for x in sides]),
        "sot": mean([x["sot"] for x in sides]),
        "trans_share": 100.0 * (shot_phase["COUNTER"] + shot_phase["TRANSITION"]) / shot_total,
        "trans_xg_share": 100.0 * (shot_xg_phase["COUNTER"] + shot_xg_phase["TRANSITION"]) / xg_total,
        "press_att": mean([x["press_att"] for x in sides]),
        "press_wins": mean([x["press_wins"] for x in sides]),
        "interceptions": mean([x["interceptions"] for x in sides]),
        "dribbles_won": mean([x["dribbles_won"] for x in sides]),
        "turnovers": mean([x["turnovers"] for x in sides]),
        "line": mean([mean(x["line"]) for x in sides]),
        "width": mean([mean(x["width"]) for x in sides]),
        "depth": mean([mean(x["depth"]) for x in sides]),
        "nearest": mean([mean(x["nearest"]) for x in sides]),
        "within": mean([mean(x["within"]) for x in sides]),
        "conceded_shots": mean([x["conceded_shots"] for x in sides]),
        "conceded_xg": mean([x["conceded_xg"] for x in sides]),
        "conceded_goals": mean([x["conceded"] for x in sides]),
        "fouls": mean([x["fouls"] for x in sides]),
        "cards": mean([x["cards"] for x in sides]),
        "channels": {str(k): v for k, v in sorted(channels.items())},
        "xg_ch": {str(k): v for k, v in sorted(xg_ch.items())},
    }


def print_setup_table(summaries):
    print("\n== 1. SETUP RESULTS (team A is the first style; neutral venue) ==")
    print("  %-24s %-10s %-9s %-9s %-8s %-8s %-7s %-7s %-7s" % (
        "setup", "A W-D-L", "goals", "shots", "xG", "poss%", "pass%", "long%", "pressW"))
    for s in summaries:
        print("  %-24s %-10s %-9s %-9s %-8s %-8s %-7s %-7s %-7s" % (
            "%s v %s" % (s["style_a"], s["style_b"]),
            "%d-%d-%d" % (s["w"], s["d"], s["l"]),
            "%s/%s" % (fmt(s["goals_a"], 2), fmt(s["goals_b"], 2)),
            "%s/%s" % (fmt(s["shots_a"], 1), fmt(s["shots_b"], 1)),
            "%s/%s" % (fmt(s["xg_a"], 2), fmt(s["xg_b"], 2)),
            "%s/%s" % (fmt(s["poss_a"], 1), fmt(s["poss_b"], 1)),
            "%s/%s" % (fmt(s["pass_pct_a"], 1), fmt(s["pass_pct_b"], 1)),
            "%s/%s" % (fmt(s["long_a"], 1), fmt(s["long_b"], 1)),
            "%s/%s" % (fmt(s["press_wins_a"], 1), fmt(s["press_wins_b"], 1)),
        ))
    print("  A W-D-L is from the first style's point of view.  In a mirror match")
    print("  it should sit near 50-50; a large skew means the engine has a side bias.")


def print_style_table(summaries):
    print("\n== 2. STYLE FINGERPRINTS (per team-match, all setups pooled) ==")
    print("  %-12s %5s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % (
        "style", "n", "poss%", "pass%", "pass", "p/poss", "long%", "thru%",
        "shots", "xG", "xG/sh", "trans%", "pressW"))
    for s in summaries:
        if s is None:
            continue
        print("  %-12s %5d %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % (
            s["style"], s["n"], fmt(s["poss"], 1), fmt(s["pass_pct"], 1),
            fmt(s["passes"], 1), fmt(s["passes_per_poss"], 2),
            fmt(s["long_share"], 1), fmt(s["through_share"], 1),
            fmt(s["shots"], 1), fmt(s["xg"], 2), fmt(s["xg_per_shot"], 3),
            fmt(s["trans_share"], 1), fmt(s["press_wins"], 1)))
    print("\n  %-12s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % (
        "style", "pressA", "press%", "interc", "dribW", "turnov", "line",
        "width", "near", "concXG", "concSh", "fouls"))
    for s in summaries:
        if s is None:
            continue
        print("  %-12s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % (
            s["style"], fmt(s["press_att"], 1), fmt(s["press_rate"], 1),
            fmt(s["interceptions"], 1), fmt(s["dribbles_won"], 1),
            fmt(s["turnovers"], 1), fmt(s["line"], 2), fmt(s["width"], 2),
            fmt(s["nearest"], 3), fmt(s["conceded_xg"], 2),
            fmt(s["conceded_shots"], 1), fmt(s["fouls"], 1)))


def print_channel_table(summaries):
    print("\n== 3. SHOT LOCATIONS (channel 4=long, 5=central, 6=box, 7=wide long, 8=close) ==")
    print("  %-12s %7s %7s %7s %7s %7s %9s" % (
        "style", "ch4%", "ch5%", "ch6%", "ch7%", "ch8%", "xG/shot"))
    for s in summaries:
        if s is None:
            continue
        ch = s["channels"]
        total = max(1, sum(ch.values()))
        print("  %-12s %7s %7s %7s %7s %7s %9s" % (
            s["style"],
            fmt(100.0 * ch.get("4", 0) / total, 1),
            fmt(100.0 * ch.get("5", 0) / total, 1),
            fmt(100.0 * ch.get("6", 0) / total, 1),
            fmt(100.0 * ch.get("7", 0) / total, 1),
            fmt(100.0 * ch.get("8", 0) / total, 1),
            fmt(s["xg_per_shot"], 3)))


def print_head_to_head(summaries):
    print("\n== 4. HEAD-TO-HEAD CHECKS ==")
    for s in summaries:
        if s["style_a"] == s["style_b"]:
            continue
        print("  %s v %s" % (s["style_a"], s["style_b"]))
        print("    result        : %s wins %d, draws %d, %s wins %d (n=%d)" % (
            s["style_a"], s["w"], s["d"], s["style_b"], s["l"], s["n"]))
        print("    possession    : %s %.1f%%  %s %.1f%%" % (
            s["style_a"], s["poss_a"], s["style_b"], s["poss_b"]))
        print("    passing       : %s %.1f%% (long %.1f%%)  %s %.1f%% (long %.1f%%)" % (
            s["style_a"], s["pass_pct_a"], s["long_a"],
            s["style_b"], s["pass_pct_b"], s["long_b"]))
        print("    shots / xG    : %s %.1f / %.2f  %s %.1f / %.2f" % (
            s["style_a"], s["shots_a"], s["xg_a"],
            s["style_b"], s["shots_b"], s["xg_b"]))
        print("    press wins    : %s %.1f  %s %.1f" % (
            s["style_a"], s["press_wins_a"], s["style_b"], s["press_wins_b"]))
        print("    turnovers     : %s %.1f  %s %.1f" % (
            s["style_a"], s["turnovers_a"], s["style_b"], s["turnovers_b"]))
        print("    transition    : %s %.1f shots / %.2f xG  %s %.1f shots / %.2f xG" % (
            s["style_a"], s["trans_shots_a"], s["trans_xg_a"],
            s["style_b"], s["trans_shots_b"], s["trans_xg_b"]))
        print("    def line      : %s %.2f  %s %.2f" % (
            s["style_a"], s["line_a"], s["style_b"], s["line_b"]))
        print("    space conceded: %s nearest %.3f, %.1f within 0.15, xG %.2f" % (
            s["style_a"], s["nearest_a"], s["within_a"], s["conceded_xg_a"]))
        print("                    %s nearest %.3f, %.1f within 0.15, xG %.2f" % (
            s["style_b"], s["nearest_b"], s["within_b"], s["conceded_xg_b"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=100,
                    help="matches per setup (default 100)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    print("world_cup.py %s" % W.get("VERSION", "?"))
    print("same roster, attributes, roles, formation %s, mentality %s, Elo %d"
          % (FORMATION, MENTALITY, ELO))
    print("neutral venue, %d matches per setup, seeds 60000..%d"
          % (args.matches, 60000 + args.matches - 1))
    t0 = time.time()

    all_rows = []
    summaries = []
    for label, style_a, style_b in SETUPS:
        rows = []
        for i in range(args.matches):
            seed = 60000 + i
            a, b, eng, r = run_match(seed, style_a, style_b)
            row = {
                "setup": label, "seed": seed,
                "style_a": style_a, "style_b": style_b,
                "a": side_row(0, r, a), "b": side_row(1, r, b),
            }
            rows.append(row)
            all_rows.append(row)
        s = setup_summary(rows, style_a, style_b)
        summaries.append(s)
        print("  %-24s done (%d matches)" % (label, args.matches))

    print_setup_table(summaries)
    style_summaries = [style_summary(all_rows, st) for st in STYLES]
    print_style_table(style_summaries)
    print_channel_table(style_summaries)
    print_head_to_head(summaries)

    print("\n== 5. NOTES ==")
    print("  - A tactic is not supposed to win by itself.  The mirror matches")
    print("    (both balanced, both possession, both gegenpress, both direct)")
    print("    are the fairness check: each should sit near 50-50.")
    print("  - The asymmetric matches show the trade: a press should win the ball")
    print("    higher and create more transition shots, but leave more space behind.")
    print("  - 'trans' means shots from COUNTER or TRANSITION phases.")
    print("  - 'line' is the mean height of the back line in the defending team's")
    print("    own frame (0 = own goal, 1 = halfway).  Higher = more exposed.")
    print("  - 'nearest' is the distance from the ball to the closest defender.")
    print("    Lower = tighter pressure.  'within 0.15' counts defenders close to")
    print("    the ball.")
    print("\ndone in %.1fs" % (time.time() - t0))

    if args.json:
        out = {
            "version": W.get("VERSION", "?"),
            "matches_per_setup": args.matches,
            "setups": summaries,
            "styles": style_summaries,
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
