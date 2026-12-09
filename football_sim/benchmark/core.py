"""Core calibration engine: pools, batch runner, aggregates, real-world
references, anomaly detection and venue/tier experiments.

All numbers come straight out of real simulated matches (event log and
aggregate state).  Nothing here is fabricated.
"""

from __future__ import annotations

import math
import os
import random
import statistics as stat
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from football_sim.core.engine import Match, MatchContext
from football_sim.world.squads import (load_world_cup_database,
                                       real_national_teams, make_team)

# ---------------------------------------------------------------------------
#  Real-world reference bands (elite leagues, 2018-2025, per 90)
#  format: (target, lower_band, upper_band)
# ---------------------------------------------------------------------------
REAL_REFERENCE = {
    "goals_per_game": (2.7, 2.3, 3.2),
    "goal_conversion_pct": (11.3, 8.0, 15.0),
    "shots_per_game": (24.0, 20.0, 29.0),
    "sot_per_game": (8.6, 7.0, 10.8),
    "xg_per_game": (2.7, 2.2, 3.3),
    "fouls_per_game": (21.0, 16.0, 26.0),
    "yellow_per_game": (3.7, 2.4, 5.2),
    "red_per_game": (0.09, 0.0, 0.25),
    "corners_per_game": (10.6, 8.0, 14.0),
    "home_win_pct": (44.0, 38.0, 50.0),
    "draw_pct": (27.0, 22.0, 31.0),
    "away_win_pct": (29.0, 24.0, 35.0),
    "zero_zero_pct": (10.0, 6.0, 15.0),
    "home_possession_pct": (52.5, 50.5, 54.5),
}

# every per-match stat we extract (aggregates over both teams unless noted)
MATCH_KEYS = ("gh", "ga", "goals", "shots", "sot", "xg", "fouls",
              "yellows", "reds", "corners", "poss_home")


def find_world_cup() -> Optional[str]:
    for cand in (os.path.abspath("world_cup.py"),
                 os.path.join(os.path.dirname(__file__), "..", "..", "world_cup.py")):
        if os.path.exists(cand):
            return cand
    return None


def team_from_key(name: str) -> object:
    return _build_national_pool()[name]


_POOL: Dict[str, object] = {}


def _build_national_pool() -> Dict[str, object]:
    global _POOL
    if _POOL:
        return _POOL
    path = find_world_cup()
    if path:
        db = load_world_cup_database(path)
        teams = real_national_teams(db)
    else:
        teams = {}
        for i in range(64):
            t = make_team(f"Gen {i:02d}", star=0.3 + i * 0.01,
                          style="balanced", seed=i)
            teams[t.name] = t
    _POOL = teams
    return teams


def tier_of(ability: float) -> str:
    if ability >= 76:
        return "strong"
    if ability >= 66:
        return "mid"
    return "weak"


def tier_teams(pool: Optional[Dict[str, object]] = None) -> Dict[str, List[object]]:
    pool = pool or _build_national_pool()
    out = {"strong": [], "mid": [], "weak": []}
    for t in pool.values():
        out[tier_of(t.mean_ability())].append(t)
    return out


# ---------------------------------------------------------------------------
def match_row(m: Match) -> dict:
    st = m.state
    return {
        "seed": m.seed,
        "home": st.home_team.name, "away": st.away_team.name,
        "ha": round(st.home_team.mean_ability(), 1),
        "aa": round(st.away_team.mean_ability(), 1),
        "gh": st.score[0], "ga": st.score[1],
        "goals": st.score[0] + st.score[1],
        "shots": st.shots[0] + st.shots[1],
        "sot": st.shots_on_target[0] + st.shots_on_target[1],
        "xg": round(st.xg[0] + st.xg[1], 3),
        "fouls": st.fouls[0] + st.fouls[1],
        "yellows": sum(st.yellows), "reds": sum(st.reds),
        "corners": st.corners[0] + st.corners[1],
        "poss_home": st.possession_percentage()[0],
        "venue": (st.context.venue or "home"),
    }


def run_matches(pool: Dict[str, object], count: int, base_seed: int,
                venue: str = "home", only_like_strength: bool = False) -> List[dict]:
    """Play ``count`` random unique-pair matches; return one row per game."""
    names = sorted(pool)
    rng = random.Random(base_seed)
    rows: List[dict] = []
    made = 0
    guard = 0
    while made < count and guard < count * 50:
        guard += 1
        idx_home = rng.randrange(len(names))
        idx_away = rng.randrange(len(names) - 1)
        if idx_away >= idx_home:
            idx_away += 1
        hk, ak = names[idx_home], names[idx_away]
        home, away = pool[hk], pool[ak]
        if only_like_strength and tier_of(home.mean_ability()) != tier_of(away.mean_ability()):
            continue
        mseed = rng.randrange(2 ** 31)
        ctx = MatchContext(competition="Calibration", venue=venue)
        m = Match(home, away, context=ctx, seed=mseed)
        _apply_venue(m, venue)
        m.simulate(finalize=False)
        rows.append(match_row(m))
        made += 1
    return rows


def _apply_venue(m: Match, venue: str) -> None:
    if venue in ("neutral", "neutral_swap"):
        s = m.state
        s.home_team.home_strength = 0.5
        s.away_team.home_strength = 0.5


def aggregate(rows: List[dict], like_strength_only: bool = False) -> Dict:
    rows = [r for r in rows if not like_strength_only
            or tier_of(r["ha"]) == tier_of(r["aa"])]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    frac = _fraction
    agg = {
        "n": n,
        "goals_per_game": _stats([r["goals"] for r in rows]),
        "goal_conversion_pct": _stats(_conv(r) for r in rows),
        "shots_per_game": _stats([r["shots"] for r in rows]),
        "sot_per_game": _stats([r["sot"] for r in rows]),
        "xg_per_game": _stats([r["xg"] for r in rows]),
        "fouls_per_game": _stats([r["fouls"] for r in rows]),
        "yellow_per_game": _stats([r["yellows"] for r in rows]),
        "red_per_game": _stats([r["reds"] for r in rows]),
        "corners_per_game": _stats([r["corners"] for r in rows]),
        "home_possession_pct": _stats([r["poss_home"] for r in rows]),
        "home_win_pct": _stats([100.0 * frac(r["gh"] > r["ga"]) for r in rows]),
        "draw_pct": _stats([100.0 * frac(r["gh"] == r["ga"]) for r in rows]),
        "away_win_pct": _stats([100.0 * frac(r["ga"] > r["gh"]) for r in rows]),
        "zero_zero_pct": _stats([100.0 * frac(r["goals"] == 0) for r in rows]),
        "avg_goals_variance": _var([r["goals"] for r in rows]),
    }
    return agg


def _stats(vals: Iterable[float]) -> dict:
    vals = [float(v) for v in vals]
    if not vals:
        return {"mean": 0.0, "sd": 0.0, "p10": 0.0, "p90": 0.0}
    return {"mean": stat.mean(vals), "sd": stat.pstdev(vals),
            "p10": _pct(vals, 10), "p90": _pct(vals, 90)}


def _pct(vals: List[float], p: int) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, len(s) * p // 100)]


def _var(vals: List[float]) -> float:
    return stat.pstdev(vals) ** 2 if len(vals) > 1 else 0.0


def _fraction(cond) -> float:
    return 1.0 if cond else 0.0


def _conv(r: dict) -> float:
    return 100.0 * r["goals"] / r["shots"] if r["shots"] else 0.0


# ---------------------------------------------------------------------------
def compare_to_real(agg: Dict) -> List[Tuple[str, str]]:
    """Verdict per headline stat: mean vs reference band."""
    out: List[Tuple[str, str]] = []
    for key, (target, lo, hi) in REAL_REFERENCE.items():
        s = agg.get(key)
        if not s or not isinstance(s, dict):
            continue
        mean = s.get("mean", target)
        if mean < lo:
            verdict = f"LOW  (mean {mean:.2f} vs band {lo:.2f}-{hi:.2f})"
        elif mean > hi:
            verdict = f"HIGH (mean {mean:.2f} vs band {lo:.2f}-{hi:.2f})"
        else:
            verdict = f"ok   (mean {mean:.2f}, band {lo:.2f}-{hi:.2f})"
        out.append((key, verdict))
    return out


# ---------------------------------------------------------------------------
def flag_matches(rows: List[dict], cap: int = 12) -> List[dict]:
    """Return per-match flags, worst first."""
    flagged = []
    for r in rows:
        fs = []
        if r["goals"] >= 9:
            fs.append(f"9+ goals ({r['gh']}-{r['ga']})")
        if max(r["gh"], r["ga"]) >= 6:
            fs.append(f"6+ goal margin side")
        if r["shots"] > 42:
            fs.append(f"{r['shots']} shots")
        if r["xg"] > 6.0:
            fs.append(f"xG {r['xg']:.2f}")
        if r["reds"] >= 3:
            fs.append(f"{r['reds']} reds")
        if r["yellows"] > 10:
            fs.append(f"{r['yellows']} yellows")
        if r["corners"] > 24:
            fs.append(f"{r['corners']} corners")
        if r["fouls"] > 35:
            fs.append(f"{r['fouls']} fouls")
        if r["poss_home"] >= 90 or r["poss_home"] <= 10:
            fs.append(f"poss {r['poss_home']:.0f}%")
        if r["goals"] == 0 and r["shots"] >= 28 and r["sot"] >= 8:
            fs.append("0-0 with 28+ shots (suspicious)")
        if abs(r["gh"] - r["ga"] - (r["xg"] - _pair_xg(r))) > 3.0:
            pass
        if fs:
            flagged.append((r, fs))
    # worst first: goals, shots, then raw flags length
    flagged.sort(key=lambda item: (item[0]["goals"], item[0]["shots"],
                                   len(item[1])), reverse=True)
    return [{"row": r, "flags": fs} for r, fs in flagged[:cap]]


def _pair_xg(r: dict) -> float:
    return r["xg"]


def flag_summary(rows: List[dict]) -> Dict[str, int]:
    counts: Counter = Counter()
    for r in rows:
        if r["goals"] >= 9:
            counts["9+ goals"] += 1
        if max(r["gh"], r["ga"]) >= 6:
            counts["6+ goal shellacking"] += 1
        if r["shots"] > 42:
            counts["42+ shots"] += 1
        if r["reds"] >= 3:
            counts["3+ reds"] += 1
        if r["yellows"] > 10:
            counts["10+ yellows"] += 1
        if r["corners"] > 24:
            counts["24+ corners"] += 1
        if r["poss_home"] >= 90 or r["poss_home"] <= 10:
            counts["90% possession"] += 1
        if r["goals"] == 0 and r["shots"] >= 28 and r["sot"] >= 8:
            counts["0-0 with 28+ shots"] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
def tier_table(rows: List[dict]) -> List[dict]:
    by: Dict[Tuple[str, str], List[dict]] = {}
    for r in rows:
        key = (tier_of(r["ha"]), tier_of(r["aa"]))
        by.setdefault(key, []).append(r)
    order = ["strong", "mid", "weak"]
    out = []
    for a in order:
        for b in order:
            if (a, b) not in by:
                continue
            grp = by[(a, b)]
            n = len(grp)
            home = [r["gh"] - r["ga"] for r in grp]
            gpg = stat.mean(r["goals"] for r in grp)
            shots = stat.mean(r["shots"] for r in grp)
            poss = stat.mean(r["poss_home"] for r in grp)
            hw = 100.0 * sum(r["gh"] > r["ga"] for r in grp) / n
            aw = 100.0 * sum(r["ga"] > r["gh"] for r in grp) / n
            out.append({"pair": f"{a} v {b}", "n": n,
                        "goals": gpg, "shots": shots,
                        "poss_home": poss, "home_win%": hw, "away_win%": aw,
                        "margin": stat.mean(home)})
    return out


# ---------------------------------------------------------------------------
def venue_experiment(pool: Dict[str, object], tier: str = "mid",
                     fixtures: int = 30, base_seed: int = 900) -> Dict:
    """Same fixtures played three ways: home / swapped / neutral."""
    teams = [t for t in pool.values() if tier_of(t.mean_ability()) == tier]
    if len(teams) < 2:
        return {}
    rng = random.Random(base_seed)
    buckets = {"home": {"n": 0, "wh": 0, "d": 0, "wa": 0, "gd": 0.0},
               "swap": {"n": 0, "wh": 0, "d": 0, "wa": 0, "gd": 0.0},
               "neutral": {"n": 0, "wh": 0, "d": 0, "wa": 0, "gd": 0.0}}

    for _ in range(fixtures):
        a, b = rng.sample(teams, 2)

        def play(home, away, key):
            ctx = MatchContext(competition="V", venue=key if key != "home" else None)
            m = Match(home, away, context=ctx, seed=rng.randrange(2 ** 31))
            if key == "neutral":
                m.state.home_team.home_strength = 0.5
                m.state.away_team.home_strength = 0.5
            m.simulate(finalize=False)
            st = m.state
            bkt = buckets[key]
            bkt["n"] += 1
            bkt["gd"] += st.score[0] - st.score[1]
            if st.score[0] > st.score[1]:
                bkt["wh"] += 1
            elif st.score[0] == st.score[1]:
                bkt["d"] += 1
            else:
                bkt["wa"] += 1

        play(a, b, "home")        # A hosts
        play(b, a, "swap")        # B hosts
        play(a, b, "neutral")

    out = {}
    for key, bkt in buckets.items():
        n = max(1, bkt["n"])
        out[f"{key}_host_win%"] = 100.0 * bkt["wh"] / n
        out[f"{key}_draw%"] = 100.0 * bkt["d"] / n
        out[f"{key}_guest_win%"] = 100.0 * bkt["wa"] / n
        out[f"{key}_avg_gd"] = bkt["gd"] / n
    return out