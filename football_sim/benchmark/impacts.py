"""Player impact experiments (priority #3).

Setup: one mid-tier "anchor" team plays a clone of itself; the clone gets a
single intervention (its star is damped to ~45 and falls out of the starting
XI).  Because the teams are otherwise identical, any drift in goal difference
is attributable to that one player.

Interventions:
    none        baseline (identical clones)
    no_striker  best forward becomes a below-bench 45 rating
    no_gk       best keeper becomes a below-bench 45 rating
    no_mid      best midfielder becomes a below-bench 45 rating
    weak_start  best overall starter becomes a below-bench 45 rating
"""

from __future__ import annotations

import random
import statistics as stat
from typing import Dict, List, Optional

from football_sim.core.engine import Match, MatchContext
from football_sim.teams.team import Team

POS_GROUPS = {
    "no_striker": ("ST", "W", "AM"),
    "no_gk": ("GK",),
    "no_mid": ("CM", "DM", "AM"),
}


def damp_player(p, target: float = 45.0) -> None:
    cur = p.ability()
    if cur <= target:
        return
    factor = target / cur
    for k in list(p.attributes.keys()):
        p.attributes[k] = round(max(1.0, min(99.0, p.attributes[k] * factor)), 1)


def apply_intervention(team: Team, kind: str, target: float = 45.0) -> Team:
    clone = Team.from_dict(team.to_dict())
    if kind == "none":
        return clone
    if kind == "weak_start":
        starters = [p for p in clone.squad if p.on_pitch] or clone.squad[:11]
        damp_player(max(starters, key=lambda p: p.ability()), target)
        return clone
    roles = POS_GROUPS[kind]
    pool = [p for p in clone.squad if p.position in (roles or ())]
    if not pool:
        return clone
    damp_player(max(pool, key=lambda p: p.ability()), target)
    return clone


def pick_anchor(pool: Dict[str, object], tier: str = "mid") -> Optional[Team]:
    """Mid-tier team with the biggest star gap (best striker vs rest)."""
    from football_sim.benchmark.core import tier_of
    cands = [t for t in pool.values() if 66.0 <= t.mean_ability() < 76.0]
    if not cands:
        return None

    def star_gap(t):
        forwards = [p for p in t.squad if p.position in ("ST", "W", "AM", "GK")]
        stars = []
        for key in POS_GROUPS:
            grp = [p for p in t.squad if p.position in POS_GROUPS[key]]
            if grp:
                stars.append(max(grp, key=lambda p: p.ability()).ability())
        others = sorted((p.ability() for p in t.squad), reverse=True)[3:11]
        return max(stars or [60]) - (others[0] if others else 60)

    return max(cands, key=star_gap)


def run_impact(pool: Dict[str, object], per_cell: int = 400,
               base_seed: int = 5000) -> Dict:
    anchor = pick_anchor(pool)
    if anchor is None:
        return {"error": "no mid-tier anchor team"}
    rng = random.Random(base_seed)
    out: Dict = {}
    for kind in ("none", "no_striker", "no_gk", "no_mid", "weak_start"):
        treated = apply_intervention(anchor, kind)
        gd = []
        gf = []
        ga = []
        for _ in range(per_cell):
            opp = Team.from_dict(anchor.to_dict())
            m = Match(treated, opp, context=MatchContext(competition="Impact"),
                      seed=rng.randrange(2 ** 31))
            m.simulate(finalize=False)
            gd.append(m.state.score[0] - m.state.score[1])
            gf.append(m.state.score[0])
            ga.append(m.state.score[1])
        n = len(gd)
        out[kind] = {
            "n": n,
            "avg_gd": stat.mean(gd),
            "avg_gf": stat.mean(gf),
            "avg_ga": stat.mean(ga),
            "win%": 100.0 * sum(1 for d in gd if d > 0) / n,
        }
    base = out["none"]["avg_gd"]
    for kind in out:
        if kind != "none":
            out[kind]["gd_delta_vs_baseline"] = out[kind]["avg_gd"] - base
    out["anchor"] = anchor.name
    out["pool_avg_ability"] = round(anchor.mean_ability(), 1)
    return out