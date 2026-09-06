"""Shooting engine (section 14 of the blueprint).

A shot has real outcomes: Goal / Save / Miss / Post / Block / Deflected.
The outcome depends on the chance's xG, the finisher, the goalkeeper and
the defenders — never on a pre-rolled 'shot count'.
"""

from __future__ import annotations

from typing import Dict

from football_sim.simulation.chance_creation import Chance
from football_sim.simulation import goalkeeper as gk_engine
from football_sim.simulation import xg as xg_engine


def _shot_data(chance: "Chance", xg: float) -> Dict:
    return {"shot_type": chance.shot_type or "positional",
            "body_part": chance.body_part or "foot",
            "assist_type": chance.assist_type or "none",
            "xg": xg}


def off_target_probability(chance: Chance) -> float:
    t = chance.taker
    if t is None:
        p = 0.22 + chance.distance * 0.018
    else:
        fin = t.effective_attr("finishing")
        comp = t.effective_attr("composure")
        p = 0.22 + chance.distance * 0.018 \
            - (fin - 60) / 100.0 * 0.10 - (comp - 60) / 100.0 * 0.04
    p += chance.pressure * 0.08
    p += chance.off_balance * 0.10
    if chance.shot_type == "long_shot":
        p += 0.08
    if chance.body_part == "head":
        p += 0.03
    return max(0.04, min(0.88, p))


def deflect_probability(chance: Chance) -> float:
    if chance.shot_type == "long_shot":
        return 0.03
    if chance.defenders_close >= 2:
        return 0.12
    return 0.05


def resolve_shot(sim, team_idx: int, chance: Chance) -> Dict:
    """Resolve a shot attempt, log all events, update stats & counters.

    ``sim`` must expose ``state``, ``rng``, ``defenders_close(team_idx, zone)``
    and ``block_prob(team_idx, zone)``.

    Returns a dict describing the outcome for the caller (restart handling).
    """
    from football_sim.simulation import pitch
    state = sim.state
    rng = sim.rng
    taker = chance.taker
    zone = chance.zone
    defending = 1 - team_idx

    # --- actual xG for this shot -------------------------------------
    xg = xg_engine.compute_xg(chance, taker)
    state.xg[team_idx] += xg

    keepers = [p for p in state.team(defending).on_pitch() if p.current_role == "GK"]
    keeper = keepers[0] if keepers else state.team(defending).goalkeeper()

    # --- defender block / deflection ----------------------------------
    def_near = sim.defenders_close(defending, zone)
    chance.defenders_close = max(chance.defenders_close, len(def_near))
    block_p = sim.block_prob(defending, zone)

    blocked = rng.chance(block_p, f"shot_block_t{team_idx}")
    if blocked:
        state.add_event("SHOT", team=team_idx, player=taker.name, zone=zone,
                        outcome="block", xg=xg, note=chance.describe(),
                        data=_shot_data(chance, xg))
        state.shots[team_idx] += 1
        taker.count("shots", 1)
        if def_near:
            def_near[0].count("blocks", 1)
        deflect = deflect_probability(chance)
        if rng.chance(deflect, "deflect"):
            state.add_event("DEFLECTED", team=team_idx, player=taker.name,
                            zone=zone, note="deflected behind")
            # deflected shots can still produce corners / rebounds
            return {"outcome": "DEFLECTED",
                    "restart": "corner" if rng.chance(0.5, "corner_after_defl") else "throw_in",
                    "xg": xg}
        corner_like = chance.shot_type in ("cross", "through_ball") or \
            pitch.is_attacking_third(zone)
        return {"outcome": "BLOCK", "restart": "corner" if corner_like else "throw_in",
                "xg": xg}

    # --- the shot leaves the boot --------------------------------------
    state.add_event("SHOT", team=team_idx, player=taker.name, zone=zone,
                    xg=xg, note=chance.describe(), data=_shot_data(chance, xg))
    state.shots[team_idx] += 1
    taker.count("shots", 1)

    p_off = off_target_probability(chance)
    p_goal = gk_engine.conversion_after_goalkeeper(xg, keeper)
    p_post = 0.025 + (0 if taker is None else
                      (taker.attr("shot_power") - 60) / 100.0 * 0.015)

    r = rng.rand()
    if r < p_off:
        outcome, on_target = "MISS", False
    elif r < p_off + p_post:
        outcome, on_target = "POST", True
    else:
        cond = (r - p_off - p_post) / max(0.001, 1.0 - p_off - p_post)
        outcome = "GOAL" if cond < p_goal else "SAVE"
        on_target = True

    if on_target:
        state.shots_on_target[team_idx] += 1

    if outcome == "GOAL":
        state.score_goal(team_idx, taker.name,
                         assist=getattr(chance, "assist_player", None),
                         xg=xg, note=chance.describe())
        taker.count("goals", 1)
        restart = "kickoff"
    elif outcome == "SAVE":
        state.add_event("SAVE", team=defending, player=keeper.name, zone=zone)
        state.saves[defending] += 1
        keeper.count("saves", 1)
        if rng.chance(0.45, "corner_after_save"):
            restart = "corner"
        elif rng.chance(0.50, "gk_claim"):
            restart = "goal_kick"
        else:
            restart = "corner"
    elif outcome == "MISS":
        state.add_event("MISS", team=team_idx, player=taker.name, zone=zone)
        restart = "goal_kick"
    else:  # POST
        state.add_event("POST", team=team_idx, player=taker.name, zone=zone)
        restart = "corner" if rng.chance(0.58, "corner_after_post") else "goal_kick"

    return {"outcome": outcome, "on_target": on_target, "restart": restart,
            "xg": xg, "goalkeeper": keeper}