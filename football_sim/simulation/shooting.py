"""Shooting engine (section 14 of the blueprint).

A shot has real outcomes: Goal / Save / Miss / Post / Block / Deflected.
The outcome depends on the chance's xG, the finisher, the goalkeeper and
the defenders — never on a pre-rolled 'shot count'.

Realism improvements vs the simple base model:

* **Long-shot conversion penalty.**  Off-target rate is *much* higher
  for long shots than for in-box attempts — a 30-yard straight-on
  attempt hits the target maybe ~15% of the time, while a 6-yard
  header is on frame ~70% of the time.  We model this with a
  distance- and angle-based bump on the off-target probability for
  shots that originate outside the box.

* **Set-piece conversion bump.**  Corners and direct free kicks
  generate a small lift in the goal probability to reflect that
  *conditional on being on target*, a set-piece header is harder for
  keepers to deal with than a long-distance open-play strike.

* **Central vs wide modulation.**  Central box chances (col 1) get
  a small kicker over wide box chances, because the angle to the far
  post is harder for the keeper to cover.

* **Cross / header shot_type penalty.**  A header off a cross is
  inherently harder to direct on target than a foot shot from the
  same distance, so cross / corner_header shot types bump the
  off-target rate.
"""

from __future__ import annotations

from typing import Dict

from football_sim.simulation.chance_creation import Chance
from football_sim.simulation import goalkeeper as gk_engine
from football_sim.simulation import xg as xg_engine


# How much a long shot (>= 18m, not in the box) bumps the off-target
# rate, per meter of distance.  ~0.012/m means a 25m straight-on
# attempt adds ~0.30 to the off-target probability.
_LONG_SHOT_OFF_TARGET_BUMP = 0.012

# Set-piece goal bump: corners and direct free kicks are slightly
# more dangerous on target than equivalent open-play chances.
SET_PIECE_GOAL_BUMP = 0.05

# Central-box chance conversion bump over wide-box.
CENTRAL_GOAL_BUMP = 0.04

# Header / cross shot_type: bump the off-target rate because the
# finisher is using a different body part at speed.
HEADER_OFF_TARGET_BUMP = 0.06


def _shot_data(chance: "Chance", xg: float) -> Dict:
    return {"shot_type": chance.shot_type or "positional",
            "body_part": chance.body_part or "foot",
            "assist_type": chance.assist_type or "none",
            "xg": xg}


def _is_set_piece(shot_type: str) -> bool:
    return shot_type in ("set_piece", "corner_header", "free_kick_direct")


def _is_long_shot(chance: Chance) -> bool:
    """Rough heuristic: a long shot is any attempt with the explicit
    long_shot shot_type, OR any shot that originates outside the
    box (>18m from goal)."""
    if chance.shot_type == "long_shot":
        return True
    return chance.distance > 18.0


def off_target_probability(chance: Chance) -> float:
    """Probability the shot misses the frame entirely.

    Base ~22% for a neutral in-box chance.  Long shots and headers
    push this up; composure / finishing push it down.
    """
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
        p += HEADER_OFF_TARGET_BUMP
    # long-shot distance penalty: outside the box, distance and
    # angle matter a lot more for finding the target.
    if _is_long_shot(chance):
        extra_m = max(0.0, chance.distance - 18.0)
        p += extra_m * _LONG_SHOT_OFF_TARGET_BUMP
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
    p_post = 0.025 + (0 if taker is None else
                      (taker.attr("shot_power") - 60) / 100.0 * 0.015)

    r = rng.rand()
    if r < p_off:
        outcome, on_target = "MISS", False
    elif r < p_off + p_post:
        outcome, on_target = "POST", True
    else:
        # remaining mass: on-target, decide Goal vs Save
        cond = (r - p_off - p_post) / max(0.001, 1.0 - p_off - p_post)
        p_goal = gk_engine.conversion_after_goalkeeper(xg, keeper)
        # set-piece bump: corners / direct free kicks are harder for
        # the keeper to deal with, so lift the conversion a bit.
        if _is_set_piece(chance.shot_type):
            p_goal += SET_PIECE_GOAL_BUMP
        # central box chance: a slightly better angle to the far post.
        if chance.zone and pitch.is_attacking_third(zone) and pitch.col(zone) == 1:
            p_goal += CENTRAL_GOAL_BUMP
        # long-shot debuff: even on-target, a 30-yard strike is
        # easier for the keeper to read than a 6-yard header.
        if _is_long_shot(chance):
            p_goal -= 0.06
        p_goal = max(0.0, min(0.95, p_goal))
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
