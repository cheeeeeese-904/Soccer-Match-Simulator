"""Set pieces (sections 29-31 of the blueprint).

Corners emerge from *events* (blocked shots, saves, deflections, defended
crosses) — they are never rolled independently.  Free kicks come from
fouls in dangerous areas.  Penalties come from fouls in the box (or VAR).
"""

from __future__ import annotations

from typing import Dict, Optional

from football_sim.core.match_state import MatchState
from football_sim.players.player import Player
from football_sim.simulation import pitch
from football_sim.simulation.duels import weighted_attr

# Per-corner probability (at neutral penalty_tendency) that the defending
# side pulls a shirt / wrestles a target and concedes a spot kick.  With
# ~10-11 corners a match this yields the real-world ~0.3 penalties per
# game (Premier League runs 0.25-0.35); the referee's ``penalty_tendency``
# scales it up to ~1.6x for lenient-minded refs.
CORNER_FOUL_BASE = 0.0050
CORNER_FOUL_PENALTY_MULT = 0.95  # calibration: keep penalties in band while set pieces reduced


def pick_deliverer(team) -> Player:
    """Best crosser on the pitch (FBs/Ws first).

    A set-piece taker on the team edges out a marginally stronger
    pure crosser — dead balls are a signature weapon, so the manager
    puts his man on them.
    """
    candidates = [p for p in team.on_pitch() if p.current_role in ("W", "FB", "AM")]
    candidates = candidates or [p for p in team.on_pitch() if p.current_role != "GK"]
    from football_sim.players import traits as T

    def _q(p: Player) -> float:
        q = weighted_attr(p, ("crossing", "passing"))
        if T.has(p, "set_piece_taker"):
            q += T.SET_PIECE_QUALITY_BONUS
        return q

    return max(candidates, key=_q)


def resolve_corner(sim, team_idx: int, zone: int = None) -> Dict:
    """Resolve a corner into a chance / clearance / claim / penalty."""
    state: MatchState = sim.state
    rng = sim.rng
    att = state.team(team_idx)
    deff = state.team(1 - team_idx)
    deliverer = pick_deliverer(att)

    # aerial targets vs aerial defenders.  A side can be left without a
    # recognised centre-back (red card, or a late all-out attacking switch),
    # so fall back to the remaining outfielders rather than crashing on an
    # empty role list.
    targets = [p for p in att.on_pitch() if p.current_role in ("CB", "ST", "AM", "W", "DM")]
    targets = (targets or [p for p in att.on_pitch() if p.current_role != "GK"]
               or list(att.on_pitch()))
    defs = [p for p in deff.on_pitch() if p.current_role in ("CB", "FB", "DM")]
    defs = (defs or [p for p in deff.on_pitch() if p.current_role != "GK"]
            or list(deff.on_pitch()))
    target = max(targets, key=lambda p: weighted_attr(p, ("heading", "jumping", "positioning")))
    defender = max(defs, key=lambda p: weighted_attr(p, ("heading", "jumping", "marking")))

    cross_q = weighted_attr(deliverer, ("crossing", "vision"))
    from football_sim.players import traits as T
    if T.has(deliverer, "set_piece_taker"):
        # the specialist's dead-ball craft shows up in the delivery
        # being just that bit harder for the keeper to read / defend
        # (quality is attribute-space, so the bump is in points).
        cross_q += T.SET_PIECE_QUALITY_BONUS
    att_win = weighted_attr(target, ("heading", "jumping", "positioning"))
    def_win = weighted_attr(defender, ("heading", "jumping", "marking"))
    claim = weighted_attr(state.team(1 - team_idx).goalkeeper(),
                          ("gk_positioning", "gk_handling")) if state.team(1 - team_idx).goalkeeper() else 50

    goal_prob = 0.16 + (cross_q - 60) / 100.0 * 0.15 + (att_win - def_win) / 100.0 * 0.2
    claim_prob = 0.12 + (claim - 60) / 100.0 * 0.16
    foul_prob = CORNER_FOUL_BASE * (1.5 + state.referee.penalty_tendency if state.referee else 1.0)
    foul_prob *= CORNER_FOUL_PENALTY_MULT
    # same match-shape drift as open-play fouls: box scrambles get
    # scrappier as legs go late in the match.
    if state.referee is not None:
        from football_sim.match.referee import _foul_minute_drift
        foul_prob *= _foul_minute_drift(state.clock.minute)

    # Corners should produce a shot, but set pieces should not dominate
    # match xG. 30% base gives 1-2 shots from 6-7 corners at ~0.06-0.22 xG.
    shot_prob = 0.30 + max(0.0, (cross_q - 60) / 100.0) * 0.03 + max(0.0, (att_win - def_win) / 100.0) * 0.02
    shot_prob = max(0.28, min(0.36, shot_prob))
    claim_prob = max(0.05, min(0.20, 0.12 + (claim - 60) / 100.0 * 0.08))
    total = shot_prob + claim_prob + foul_prob
    clear_prob = max(0.0, 1.0 - total)

    r = rng.rand()
    if r < shot_prob:
        # a genuine chance from the corner
        chance = build_corner_chance(sim, team_idx, target, deliverer)
        # give a small share as volleys/second-contact strikes for variance
        if rng.chance(0.18, "corner_volley"):
            chance.body_part = "foot"
            chance.distance = 11.0
            chance.angle = 10.0
            chance.chance_quality = max(0.12, chance.chance_quality - 0.10)
        # corner flick-ons: the near-post header flicks it across and a
        # runner attacks the loose ball at the far post -- a genuinely
        # different body on the ball than the primary target, which
        # broadens set-piece variety without re-running the base roll.
        if rng.chance(0.18, "corner_flick_on"):
            flick_pool = [p for p in att.on_pitch()
                          if p.current_role not in ("GK", "FB")]
            flick_pool = (flick_pool
                          or [p for p in att.on_pitch() if p.current_role != "GK"]
                          or list(att.on_pitch()))
            flicker = max(flick_pool,
                          key=lambda p: weighted_attr(p, ("heading", "jumping")))
            flick = build_corner_chance(sim, team_idx, flicker, deliverer)
            flick.body_part = "head"
            flick.distance = 5.0
            flick.assist_type = "flick_on"
            flick.shot_type = "set_piece"
            flick.chance_quality = max(0.20, min(0.45, flick.chance_quality - 0.05))
            return {"result": "chance", "chance": flick,
                    "zoned": pitch.zone(pitch.ROW_ATT, 2)}
        if rng.chance(0.03, "own_goal_spill"):
            # a keeper/defender spill turns the corner into an own-goal
            # attempt -- a distinct, rare white-knuckle outcome.
            from football_sim.teams.team_strength import strengths
            def_q = strengths(state.team(1 - team_idx))["defense"]
            from football_sim.simulation.chance_creation import Chance
            og = Chance(taker=target, zone=pitch.zone(pitch.ROW_ATT, 1),
                        distance=4.0, angle=4.0, body_part="head",
                        shot_type="own_goal", assist_type="cross",
                        pressure=0.3, defenders_close=4,
                        off_balance=0.2, chance_quality=0.3,
                        def_quality=def_q)
            return {"result": "own_goal", "chance": og,
                    "zoned": pitch.zone(pitch.ROW_ATT, 1)}
        return {"result": "chance", "chance": chance, "zoned": pitch.zone(pitch.ROW_ATT, 1)}
    if r < shot_prob + claim_prob:
        state.add_event("GOAL_KICK", team=1 - team_idx,
                        note="keeper claims corner")
        return {"result": "claim", "restart": "goal_kick"}
    if r < shot_prob + claim_prob + foul_prob:
        state.add_event("FOUL", team=1 - team_idx, secondary=target.name,
                        note="foul in box from corner",
                        zone=pitch.zone(pitch.ROW_ATT, 1))
        state.fouls[1 - team_idx] += 1
        return {"result": "penalty"}
    state.add_event("CLEARANCE", team=1 - team_idx, player=defender.name,
                    note="cleared from corner")
    # Loose-ball phase: the six-yard-box scrum after a corner is cleared
    # — the attacking side re-wins the drop and the phase continues as a
    # genuine second-ball chance (the engine restarts it like any corner
    # chance; it registers real shot/xG/goal stats).
    from football_sim.simulation.loose_ball import try_second_ball
    reb = try_second_ball(sim, team_idx, pitch.zone(pitch.ROW_ATT, 1),
                          "corner_clear", "corner", target)
    if reb is not None:
        return {"result": "chance", "chance": reb, "second_ball": True}
    return {"result": "clear", "restart": "clearance"}


def build_corner_chance(sim, team_idx: int, target: Player,
                        deliverer: Player):
    from football_sim.simulation.chance_creation import Chance
    from football_sim.teams.team_strength import strengths
    state = sim.state
    zone = pitch.zone(pitch.ROW_ATT, 1)
    press = 0.15
    defs_close = 2
    def_q = strengths(state.team(1 - team_idx))["defense"]
    quality = 0.20
    quality -= (def_q - target.attr("positioning")) * 0.0025
    quality = max(0.12, min(0.28, quality))
    dist = 8.5 + state.rng.rand() * 3.5  # 8.5-12m header/volley zone
    ang = 7.0 + state.rng.rand() * 5.0
    return Chance(taker=target, zone=zone, distance=dist, angle=ang,
                  body_part="head", shot_type="set_piece",
                  assist_type="cross",
                  pressure=press, defenders_close=defs_close + 1,
                  off_balance=0.06, chance_quality=quality,
                  def_quality=def_q)


def resolve_free_kick(sim, team_idx: int, zone: int, direct: bool) -> Dict:
    """Free kick: direct shot, crossed opportunity, or recycled."""
    state = sim.state
    rng = sim.rng
    att = state.team(team_idx)
    taker = max([p for p in att.on_pitch() if p.current_role != "GK"],
                key=lambda p: weighted_attr(p, ("shot_power", "long_shots", "passing")))
    from football_sim.players import traits as T
    r = pitch.row(zone)
    # A direct free kick on a dangerous free kick: the wall expects a
    # strike but the taker's pass/shot split has real options.  The
    # far more dangerous part is that a wall-free 22-yard strike from a
    # genuine dead-ball specialist converts far above the 0.09 baseline
    # normal open play gives a long shot -- in real leagues direct free
    # kicks convert ~4-6% of attempts and set-piece xG sits around
    # 0.10-0.14 for the attempt.  Cap the quality so it stays a real
    # chance without running the open-play curve.
    if direct and r >= pitch.ROW_MID:
        from football_sim.simulation.chance_creation import Chance
        wall_broken = rng.chance(0.10, "wall_beaten")
        # Direct free kicks convert ~5-6% in reality; keep shoot split
        # and quality modest so they don't dominate match xG.
        d = pitch.distance(zone)
        q = 0.04 + wall_broken * 0.03          # 0.04 normal, 0.07 wall-beaten
        q += (weighted_attr(taker, ("shot_power", "long_shots")) - 60) / 100.0 * 0.03
        if T.has(taker, "set_piece_taker"):
            q += 0.01
        # Clamp direct-FK xG band to 0.04-0.15 (elite ~20y at top end).
        q = max(0.04, min(0.15, q))
        central = pitch.col(zone) == 1
        if central and rng.chance(0.20, "fk_shoot_split"):
            chance = Chance(taker=taker, zone=zone, distance=max(d, 18.0),
                            angle=pitch.angle(zone), body_part="foot",
                            shot_type="free_kick_direct", assist_type="set_piece",
                            pressure=0.05, defenders_close=0,
                            off_balance=0.0, chance_quality=q)
            return {"result": "chance", "chance": chance,
                    "direct": True}
        if wall_broken and rng.chance(0.14, "fk_shoot_split_wide"):
            chance = Chance(taker=taker, zone=zone, distance=max(d, 18.0),
                            angle=pitch.angle(zone), body_part="foot",
                            shot_type="free_kick_direct", assist_type="set_piece",
                            pressure=0.05, defenders_close=0,
                            off_balance=0.0, chance_quality=q)
            return {"result": "chance", "chance": chance,
                    "direct": True}
        # most free kicks are recycled/cleared; only a minority create shots
        if r < pitch.ROW_ATT or not rng.chance(0.05, "fk_cross_threat"):
            return {"result": "cleared", "restart": "clearance"}
        # cross into the box
        target_pool = [p for p in att.on_pitch() if p.current_role in ("CB", "ST", "AM")]
        target_pool = (target_pool
                       or [p for p in att.on_pitch() if p.current_role != "GK"]
                       or list(att.on_pitch()))
        target = max(target_pool,
                     key=lambda p: weighted_attr(p, ("heading", "jumping")))
        from football_sim.simulation.chance_creation import Chance
        from football_sim.teams.team_strength import strengths
        def_q = strengths(state.team(1 - team_idx))["defense"]
        quality = 0.16
        quality -= (def_q - target.attr("positioning")) * 0.0030
        chance = Chance(taker=target, zone=pitch.zone(pitch.ROW_ATT, 1),
                        distance=10.0, angle=9.0, body_part="head",
                        shot_type="set_piece", assist_type="set_piece",
                        pressure=0.24, defenders_close=3,
                        off_balance=0.07, chance_quality=quality,
                        def_quality=def_q)
        return {"result": "chance", "chance": chance}
    return {"result": "cleared", "restart": "clearance"}


def resolve_penalty(sim, team_idx: int, pressure_runup: float = 0.0) -> Dict:
    """Penalty kick (in-play)."""
    state = sim.state
    rng = sim.rng
    att = state.team(team_idx)
    deff = state.team(1 - team_idx)
    taker = max([p for p in att.on_pitch() if p.current_role != "GK"],
                key=lambda p: weighted_attr(p, ("finishing", "composure", "shot_power")))
    keeper = deff.goalkeeper()

    from football_sim.simulation.chance_creation import Chance
    chance = Chance(taker=taker, zone=0, distance=11.0, angle=0.0,
                    body_part="foot", shot_type="penalty", assist_type="none",
                    pressure=0.0, defenders_close=0, off_balance=0.0,
                    chance_quality=0.98)
    # pressure drags on the taker, keeper reflexes the save
    p_goal = 0.78 + (taker.effective_attr("finishing") - 60) / 100.0 * 0.18 \
        + (taker.effective_attr("composure") - 60) / 100.0 * 0.10
    p_goal -= pressure_runup * 0.14
    p_save = (keeper.effective_attr("gk_reflexes") - 60) / 100.0 * 0.16
    p_miss = 0.06 + pressure_runup * 0.04

    r = rng.rand()
    state.shots[team_idx] += 1
    state.xg[team_idx] += 0.76
    taker.count("shots", 1)
    # two-way split: goal vs (save|miss), with a miss drift under pressure
    p_goal = max(0.25, min(0.95, p_goal))
    leftover = 1.0 - p_goal - p_miss
    if r < p_goal:
        state.score[team_idx] += 1
        state.credit_conceded(1 - team_idx)
        state.shots_on_target[team_idx] += 1
        state.register_stoppage("goal", 0.55)
        state.register_stoppage("celebrate", 0.5)
        state.add_event("SHOT", team=team_idx, player=taker.name, xg=0.76,
                        note="penalty", outcome="goal")
        state.add_event("PENALTY_GOAL", team=team_idx, player=taker.name,
                        xg=0.76, note="penalty")
        state.bump_momentum(team_idx, +0.25)
        state.bump_momentum(1 - team_idx, -0.18)
        taker.count("goals", 1)
        return {"result": "goal", "taker": taker}
    if r < p_goal + p_miss:
        state.add_event("SHOT", team=team_idx, player=taker.name, xg=0.76,
                        note="penalty miss", outcome="miss")
        state.add_event("MISS", team=team_idx, player=taker.name, note="penalty")
        return {"result": "miss", "taker": taker}
    state.shots_on_target[team_idx] += 1
    state.add_event("SHOT", team=team_idx, player=taker.name, xg=0.76,
                    note="penalty saved", outcome="save")
    state.add_event("SAVE", team=1 - team_idx, player=keeper.name, note="penalty save")
    state.saves[1 - team_idx] += 1
    keeper.count("pen_saves", 1)
    return {"result": "save", "taker": taker, "keeper": keeper}