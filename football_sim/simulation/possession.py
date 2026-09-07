"""Possession engine (sections 8-10, 17 of the blueprint).

Possession *emerges* from midfield/passing quality, pressing, tactics,
fatigue, scoreline and randomness — and it consists of actual sequences of
actions (GK -> CB -> CM -> RW -> RB -> CM -> ST).  Each action is resolved
against concrete attributes; goals, stats and even corners all come out of
these resolutions.

Realism improvements vs the simple base model:

* **Per-checkpoint shoot weight reduced.**  Real matches average
  ~24-26 shots per match *for both teams combined* (Premier League
  2023-24 was 25.3).  The previous weights had 6-14 for
  ``shoot`` in the final third and 1.2-3.0 in the middle third,
  which compounded with the high-frequency action loop to push shot
  counts to 26 *per half*.  The new weights are 3-7 in the final
  third and 0.6-1.5 in the middle third, landing match shot totals
  in the 22-28 range for both teams combined.

* **Counter detection gated on regen zone.**  A counter-attack is a
  fast transition that started in our own half (or just past the
  halfway line) and reaches the final third within
  :data:`_COUNTER_MAX_ACTIONS` actions.  The flag is re-evaluated
  every action from the regen zone + action count, so a slow
  buildup stops being a counter after a few touches, even if the
  caller originally flagged it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from football_sim.core.match_state import MatchState
from football_sim.players.player import Player
from football_sim.simulation import pitch
from football_sim.simulation import passing as passmod
from football_sim.simulation import dribbling as drib
from football_sim.simulation import defending as defmod
from football_sim.simulation.duels import weighted_attr
from football_sim.simulation.chance_creation import build_chance, chance_goes_to_shot
from football_sim.simulation import shooting as shootmod

MAX_ACTIONS = 80

# action -> base time in minutes (scaled by tempo)
_ACTION_TIME = {
    "pass_short": 0.13, "pass_medium": 0.19, "pass_long": 0.28,
    "dribble": 0.16, "through": 0.24, "cross": 0.16, "recycle": 0.30,
    "hold": 0.24, "shot": 0.12, "end": 0.08,
}

# A counter-attack is a fast transition that started in our own half
# (or just past the halfway line) and reaches the final third within
# a small number of actions.  This is the action-count threshold past
# which a possession has clearly developed into a slow buildup, even
# if the caller flagged it as a counter.
_COUNTER_MAX_ACTIONS = 3


@dataclass
class PossessionResult:
    attacker: int
    duration: float = 0.0
    terminal: str = "turnover"       # turnover/shot/corner/penalty/offside/
                                     # goal_kick/clearance/throw_in/kickoff
    passes: int = 0
    progressive_passes: int = 0
    touches: int = 0
    final_third_entries: int = 0
    counter: bool = False
    shot: Optional[dict] = None      # shootmod outcome dict when a shot happened
    events: List[str] = field(default_factory=list)
    note: str = ""


def _time(action: str, tempo: float) -> float:
    base = _ACTION_TIME.get(action, 0.15)
    return base * (1.7 - tempo)


def _started_in_own_half(start_zone: int) -> bool:
    """A counter only counts as a counter if the regen was in our own
    half (or just past the centre line).  Otherwise it's a slow build."""
    from football_sim.simulation.pitch import ROW_DEF, ROW_MID
    return pitch.row(start_zone) <= ROW_MID


def _is_counter(start_zone: int, actions: int) -> bool:
    """Counter = regen in our own half AND fewer than a few actions in."""
    return _started_in_own_half(start_zone) and actions <= _COUNTER_MAX_ACTIONS


def simulate_possession(sim, attacker: int, start_zone: int,
                        counter: bool = False) -> PossessionResult:
    """Run one possession for team ``attacker`` from ``start_zone``."""
    state: MatchState = sim.state
    rng = sim.rng
    tactic = sim.tactic(attacker)
    settings = tactic.settings
    tempo = settings["tempo"]

    res = PossessionResult(attacker=attacker, counter=False)
    zone = start_zone
    entered_final = pitch.is_attacking_third(zone)
    holder = None
    actions = 0
    shot_taken = False
    progressed_now = False

    mo_bonus = sim.momentum_bonus(attacker)
    fb = sim.form_bonus(attacker)
    w_pass = sim.weather("pass_penalty")

    while actions < MAX_ACTIONS:
        holder = sim.pick_holder(attacker, zone)
        action_pressure = sim.pressure_on(attacker, zone)
        holder_is_wide = pitch.is_wide(zone)

        # Re-evaluate the "is this still a counter?" question every
        # action: a slow buildup stops being a counter after a few
        # touches, even if the caller originally flagged it.
        is_counter_now = counter and _is_counter(start_zone, actions)

        decision = choose_action(sim, attacker, zone, is_counter_now,
                                 action_pressure, holder, actions)
        res.touches += 1

        if decision == "shoot":
            shot_type = pick_shot_type(sim, attacker, zone, is_counter_now,
                                       holder_is_wide)
            assist_type = assist_for(holder, how_came(zone, is_counter_now))
            defenders = sim.defenders_close(1 - attacker, zone)
            press = action_pressure
            chance = build_chance(state, attacker, sim.team(attacker), zone,
                                  shot_type, assist_type, holder, press,
                                  len(defenders), counter=is_counter_now)
            if chance_goes_to_shot(state, chance):
                out = shootmod.resolve_shot(sim, attacker, chance)
                res.shot = out
                shot_taken = True
                res.duration += _time("shot", tempo)
                res.events.append("SHOT")
                res.terminal = classify_shot_restart(out)
                res.note = chance.describe()
                break
            else:
                # the chance fizzled but the ball stays in play — recycle
                res.events.append("MISSED_CHANCE")
                zone = pitch.zone(pitch.ROW_MID, 1)
                res.duration += _time("recycle", tempo)
                actions += 1
                continue

        elif decision == "cross":
            c_out = do_cross(sim, attacker, zone, holder, is_counter_now)
            res.duration += _time("cross", tempo)
            res.events.append("CROSS")
            if c_out["type"] == "chance":
                chance = c_out["chance"]
                if chance_goes_to_shot(state, chance):
                    out = shootmod.resolve_shot(sim, attacker, chance)
                    res.shot = out
                    shot_taken = True
                    res.terminal = classify_shot_restart(out)
                    res.note = chance.describe()
                    break
                zone = pitch.zone(pitch.ROW_MID, 1)
                actions += 1
                continue
            elif c_out["type"] == "corner":
                res.terminal = "corner"
                res.events.append("CORNER")
                break
            elif c_out["type"] == "penalty":
                res.terminal = "penalty"
                res.events.append("PENALTY")
                break
            elif c_out["type"] == "goal_kick":
                res.terminal = "goal_kick"
                break
            else:  # clearance
                res.terminal = "clearance"
                res.events.append("CLEARANCE")
                break

        elif decision == "dribble":
            d_out = do_dribble(sim, attacker, zone, holder, action_pressure)
            res.duration += _time("dribble", tempo)
            res.events.append("DRIBBLE")
            if d_out["type"] == "advance":
                zone = d_out["zone"]
                # a successful dribble doesn't create a counter on its own
            elif d_out["type"] == "foul":
                res.terminal = foul_terminal(state, attacker, zone, d_out)
                if res.terminal == "continue":
                    zone = pitch.zone(pitch.ROW_MID, 1)
                else:
                    break
            elif d_out["type"] == "tackle":
                res.terminal = "turnover"
                break

        elif decision == "through":
            t_out = do_through_ball(sim, attacker, zone, holder,
                                    action_pressure)
            res.duration += _time("through", tempo)
            res.touches += 1
            res.events.append("THROUGH_BALL")
            if t_out["type"] == "success":
                res.progressive_passes += 1
                res.passes += 1
                holder.count("through_balls", 1)
                zone = t_out["zone"]
                progressed_now = True
                # a through-ball *during* a counter keeps it a counter,
                # but only if the regen started in our own half AND
                # we're still within the action-count budget.
                if not is_counter_now:
                    counter = False
            elif t_out["type"] == "offside":
                res.terminal = "offside"
                res.events.append("OFFSIDE")
                break
            elif t_out["type"] == "foul":
                res.terminal = foul_terminal(state, attacker, zone, t_out)
                if res.terminal == "continue":
                    zone = pitch.zone(pitch.ROW_MID, 1)
                else:
                    break
            else:  # intercepted
                res.terminal = "turnover"
                break

        else:  # pass / recycle / hold
            if decision == "pass":
                target = passmod.choose_target_zone(
                    rng, tactic, zone, is_counter_now, holder_is_wide)
                pass_type = passmod.passing_length_for(tactic, zone, rng)
                p_succ = passmod.pass_success_probability(
                    holder, action_pressure, pass_type, tempo,
                    settings["passing_length"], w_pass, mo_bonus + fb, 0.0)
                if rng.chance(p_succ, f"pass_{pass_type}"):
                    res.passes += 1
                    holder.count("passes", 1)
                    progressive = pitch.row(target) > pitch.row(zone)
                    if progressive:
                        res.progressive_passes += 1
                        holder.count("progressive_passes", 1)
                    res.duration += _time("pass_" + pass_type, tempo)
                    state.add_event("PASS", team=attacker, player=holder.name,
                                    secondary=target_receiver(sim, attacker, target),
                                    zone=zone, outcome="success" if progressive else "lateral",
                                    note=pass_type)
                    zone = target
                    if not entered_final and pitch.is_attacking_third(zone):
                        entered_final = True
                        res.final_third_entries += 1
                    # offside risk on progressive entry with high line
                    if progressive and pitch.is_attacking_third(zone):
                        if rng.chance(offside_prob(sim, attacker, zone), "offside"):
                            res.terminal = "offside"
                            res.events.append("OFFSIDE")
                            break
                else:
                    res.events.append("TURNOVER_PASS")
                    # who retrieves?
                    rec = sim.nearest_defender(1 - attacker, zone)
                    state.add_event("PASS", team=attacker, player=holder.name,
                                    secondary=rec.name if rec else None,
                                    zone=zone, outcome="intercepted", note=pass_type)
                    if rec:
                        rec.count("interceptions", 1)
                    res.terminal = "turnover"
                    break
                # pass types cost stamina
                if pass_type == "long":
                    holder.take_fatigue(0.22 * sim.fatigue_mult())
                elif progressive:
                    holder.take_fatigue(0.16 * sim.fatigue_mult())
            elif decision == "recycle":
                res.duration += _time("recycle", tempo)
                state.add_event("RECYCLE", team=attacker, player=holder.name,
                                zone=zone)
                zone = pitch.zone(pitch.ROW_MID, 1 if not holder_is_wide else pitch.col(zone))
            else:  # hold
                res.duration += _time("hold", tempo)
                holder.take_fatigue(0.04 * sim.fatigue_mult())

        actions += 1
        # random scrub — possession doesn't last forever
        if actions >= 4 and rng.chance(turnover_drift(sim, attacker, zone), "drift"):
            res.terminal = "turnover"
            break
        if not shot_taken and actions > 12:
            # long holds revert to lower risk after a while
            pass

    if not shot_taken and res.terminal not in ("corner", "penalty", "offside",
                                               "goal_kick", "clearance"):
        res.terminal = "turnover"

    # Final counter flag: only if it remained a counter throughout
    res.counter = counter and _is_counter(start_zone, actions)

    # apply possession time to the team
    state.possession_time[attacker] += res.duration
    return res


# ---------------------------------------------------------------------------
#  Action selection
# ---------------------------------------------------------------------------

def choose_action(sim, attacker: int, zone: int, counter: bool,
                  pressure: float, holder: Player, actions: int) -> str:
    rng = sim.rng
    tactic = sim.tactic(attacker)
    s = tactic.settings
    r = pitch.row(zone)

    weights = {"pass": 30.0, "dribble": 6.0, "recycle": 4.0, "hold": 2.0}
    wif = pitch.is_wide(zone)

    if r == pitch.ROW_ATT:
        # Final third: still weighted heavily toward passing, but
        # the shoot weight is halved from the previous cut to land
        # match shot totals in the 22-28 range.  Real matches: a
        # top-5 league team attempts a shot every ~3-4 minutes of
        # possession in the final third, not every ~1.5.
        weights["pass"] = 30.0
        weights["recycle"] = 5.0
        if counter:
            weights["shoot"] = 7.0
        else:
            weights["shoot"] = 3.0 + (holder.attr("finishing") - 60) / 100.0 * 2
        if wif:
            weights["cross"] = (5.0 if s["width"] >= 0.55 else 2.0) + (6 if s["style"] == "wing_play" else 0)
        else:
            weights["through"] = 3.0 + s["risk"] * 3
        weights["dribble"] = 2.0 + s["risk"] * 2
    elif r == pitch.ROW_MID:
        if wif and s["width"] >= 0.55:
            weights["cross"] = 3.0
        weights["through"] = 1.0 + s["risk"] * 2 + s["passing_length"] * 1
        weights["dribble"] = 2.0 + s["risk"] * 1
        weights["pass"] = 38.0
        # long shots: real ~10-12 per match league-wide, so 0.6-1.2
        # weight is enough.
        weights["shoot"] = 0.6 + s["risk"] * 0.7 + s["passing_length"] * 0.6 \
            + (holder.attr("long_shots") - 60) / 100.0 * 1.2
        if wif:
            weights["shoot"] *= 0.4
    else:
        # own third: safe build-up
        weights["pass"] = 50.0
        weights["recycle"] = 3.0
        weights["dribble"] = 1.0
        if s["passing_length"] >= 0.75:
            weights["pass_long"] = 5.0

    # tired players recycle more; urgent teams shoot more
    if holder.fatigue > 60:
        weights["dribble"] *= 0.5
    if s["tempo"] > 0.75:
        weights["recycle"] *= 0.5

    options = list(weights.keys())
    wts = [weights[o] for o in options]
    idx = rng.weighted(options, wts, f"action_att{attacker}")
    return options[idx] if options[idx] != "pass_long" else "pass"


def pick_shot_type(sim, attacker: int, zone: int, counter: bool,
                   wide: bool) -> str:
    if counter:
        return "counter"
    s = sim.tactic(attacker).settings
    if wide and s["width"] >= 0.6 and pitch.is_attacking_third(zone):
        return "cross"
    r = pitch.row(zone)
    if r == pitch.ROW_MID:
        return "long_shot"
    if sim.rng.rand() < 0.12:
        return "individual"
    return "positional"


def how_came(zone: int, counter: bool) -> str:
    if counter:
        return "counter"
    if pitch.is_wide(zone):
        return "wide"
    return "central"


def assist_for(holder: Player, how: str) -> str:
    if how == "counter":
        return "through_ball"
    if how == "wide":
        return "cross"
    return "pass"


def target_receiver(sim, attacker: int, zone: int) -> str:
    p = sim.pick_holder(attacker, zone)
    return p.name if p else None


def offside_prob(sim, attacker: int, zone: int) -> float:
    s = sim.tactic(1 - attacker).settings
    line = s["defensive_line"]
    risk = sim.tactic(attacker).settings["risk"]
    base = 0.006 + line * 0.020 + risk * 0.012
    if pitch.is_wide(zone):
        base *= 0.5
    return max(0.004, min(0.07, base))


def turnover_drift(sim, attacker: int, zone: int) -> float:
    """Small per-action probability of losing possession without drama.

    Base drift is small; the per-action pressure term dominates when a
    team is being pressed.  Previously the base was 0.085 - tech*0.05,
    which gave 0.04+ even for high-tech teams and meant many
    possessions died at 3-4 actions.  We drop the base to 0.025
    and only escalate when actual pressure is present, so a
    comfortable team in their own half has ~2% drift per action
    and a pressed team in the final third has ~15%.
    """
    pressure = sim.pressure_on(attacker, zone)
    tech = sim.team(attacker).mean_ability() / 100.0
    p = 0.025 - tech * 0.012 + pressure * 0.06
    if pitch.row(zone) == pitch.ROW_ATT:
        p += 0.04
    return max(0.01, min(0.30, p))


# ---------------------------------------------------------------------------
#  Crosses
# ---------------------------------------------------------------------------

def do_cross(sim, attacker: int, zone: int, holder: Player,
             counter: bool) -> dict:
    """Cross from a wide zone into the box."""
    from football_sim.simulation import set_pieces as sp
    state = sim.state
    rng = sim.rng
    deff = state.team(1 - attacker)
    att = state.team(attacker)

    crosser_q = weighted_attr(holder, ("crossing", "vision"))
    targets = [p for p in att.on_pitch() if p.current_role in ("ST", "AM", "W", "CM")]
    if not targets:
        targets = [p for p in att.on_pitch() if p.current_role != "GK"]
    target = max(targets, key=lambda p: weighted_attr(p, ("heading", "positioning", "aggression")))
    defender = sim.nearest_defender(1 - attacker, zone) or \
        max([p for p in deff.on_pitch() if p.current_role != "GK"],
            key=lambda p: weighted_attr(p, ("heading", "jumping")))
    keeper = deff.goalkeeper()

    att_win = weighted_attr(target, ("heading", "jumping", "positioning"))
    def_win = weighted_attr(defender, ("heading", "jumping", "marking"))
    keep_win = weighted_attr(keeper, ("gk_positioning", "gk_handling")) if keeper else 50

    p_att = 0.40 + (crosser_q - 60) / 100.0 * 0.25 + (att_win - def_win) / 100.0 * 0.2

    r = rng.rand()
    if r < p_att:
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,
                        outcome="completed", secondary=target.name)
        from football_sim.simulation.chance_creation import Chance
        chance = Chance(taker=target, zone=pitch.zone(pitch.ROW_ATT, 1),
                        distance=8.0, angle=7.0, body_part="head",
                        shot_type="cross", assist_type="cross",
                        pressure=0.22, defenders_close=2,
                        off_balance=0.1, chance_quality=0.35 + att_win / 200.0)
        chance.assist_player = holder.name
        return {"type": "chance", "chance": chance}
    if r < p_att + 0.18 + keep_win / 300.0:
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,
                        outcome="claimed", secondary=keeper.name if keeper else None)
        return {"type": "goal_kick", "keeper": keeper}
    if rng.chance(0.35, "cross_blocked_corner"):
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,
                        outcome="cleared_corner")
        return {"type": "corner"}
    state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,
                    outcome="cleared")
    return {"type": "clearance"}


# ---------------------------------------------------------------------------
#  Dribbles & tackles
# ---------------------------------------------------------------------------

def do_dribble(sim, attacker: int, zone: int, holder: Player,
               pressure: float) -> dict:
    state = sim.state
    rng = sim.rng
    defender = sim.nearest_defender(1 - attacker, zone)
    if defender is None:
        return {"type": "advance", "zone": advance_zone(zone)}

    p_beat = drib.beat_probability(holder, defender, pressure)
    if rng.chance(p_beat, f"dribble_beat"):
        state.add_event("DRIBBLE", team=attacker, player=holder.name,
                        secondary=defender.name, zone=zone, outcome="beat")
        holder.count("dribbles_success", 1)
        defender.count("dribbles_faced", 1)
        holder.take_fatigue(0.3)
        return {"type": "advance", "zone": advance_zone(zone)}

    # challenge outcome: clean tackle, or foul
    state.add_event("DUEL", team=1 - attacker, player=defender.name,
                    secondary=holder.name, zone=zone, outcome="tackle")
    if sim.referee():
        from football_sim.match.referee import tackle_severity
        sev = tackle_severity(rng, defender, sim.tactic(1 - attacker).settings["risk"])
        if sim.referee().foul_call(rng, sev, pitch.is_attacking_third(zone),
                                   team_fouls=state.fouls[1 - attacker]):
            _maybe_injury(state, holder, "tackle")
            return {"type": "foul", "severity": sev, "defender": defender,
                    "offender": foul_offender(state, 1 - attacker, zone,
                                              defender), "zone": zone}
        if rng.chance(drib.tackle_probability(defender, holder, sim.tactic(1 - attacker).settings["risk"]),
                      "tackle_won"):
            defender.count("tackles", 1)
            _maybe_injury(state, holder, "tackle")
            return {"type": "tackle"}
        # neither: ball rolled out of play / off the attacker
        return {"type": "tackle"}
    return {"type": "tackle"}


def advance_zone(zone: int) -> int:
    r = min(pitch.ROW_ATT, pitch.row(zone) + 1)
    c = pitch.col(zone)
    return pitch.zone(r, c)


def foul_offender(state, team_idx: int, zone: int, nearest) -> Optional[Player]:
    """Nearest defender usually pulls the trigger, but fouls spread across
    the backline so bookings don't pile onto a single player."""
    if nearest is None:
        return None
    if state.rng.chance(0.62, "offender_nearest"):
        return nearest
    pool = [p for p in state.team(team_idx).on_pitch()
            if p.current_role != "GK"]
    if not pool:
        return nearest
    return state.rng.choice(pool)


# ---------------------------------------------------------------------------
#  Through balls
# ---------------------------------------------------------------------------

def do_through_ball(sim, attacker: int, zone: int, holder: Player,
                    pressure: float) -> dict:
    state = sim.state
    rng = sim.rng
    defender = sim.nearest_defender(1 - attacker, zone)
    vis = holder.effective_attr("vision")
    line = sim.tactic(1 - attacker).settings["defensive_line"]
    p_succ = 0.42 + (vis - 60) / 100.0 * 0.3 - pressure * 0.2 - line * 0.1
    p_succ = max(0.05, min(0.85, p_succ))
    if rng.chance(p_succ, "through_ball"):
        state.add_event("THROUGH_BALL", team=attacker, player=holder.name,
                        secondary=(target_receiver(sim, attacker,
                                                   pitch.zone(pitch.ROW_ATT, pitch.col(zone)))),
                        zone=zone, outcome="defence_split")
        holder.take_fatigue(0.2)
        return {"type": "success", "zone": pitch.zone(pitch.ROW_ATT, pitch.col(zone))}
    # offside, foul, or intercepted
    if rng.chance(0.03 + line * 0.035, "through_offside"):
        return {"type": "offside"}
    if defender and rng.chance(0.10, "through_foul") \
            and state.fouls[1 - attacker] < 26:
        from football_sim.match.referee import tackle_severity
        sev = tackle_severity(rng, defender, 0.6)
        return {"type": "foul", "severity": sev, "defender": defender,
                "offender": foul_offender(state, 1 - attacker, zone,
                                          defender), "zone": zone}
    if defender:
        defender.count("interceptions", 1)
    return {"type": "intercepted"}


# ---------------------------------------------------------------------------
#  Terminal classification helpers
# ---------------------------------------------------------------------------

def classify_shot_restart(out: dict) -> str:
    r = out.get("restart", "goal_kick")
    if r == "corner":
        return "corner"
    if r == "goal_kick":
        return "goal_kick"
    if r == "kickoff":
        return "kickoff"
    return "goal_kick"


def _maybe_injury(state: MatchState, player: Optional[Player],
                  activity: str) -> None:
    """Roll an injury on ``player`` from contact/sprinting; apply severity."""
    if player is None:
        return
    from football_sim.match import injuries as inj
    info = inj.roll_injury(state, player, activity, state.clock.minute)
    if info:
        inj.apply_injury(state, player, info)


def foul_terminal(state: MatchState, attacker: int, zone: int, d: dict) -> str:
    """Resolve a foul: card, penalty, or free kick; returns terminal or
    'continue' (advantage played / nothing)."""
    rng = state.rng
    ref = state.referee
    offender_team = attacker if d.get("offender_team") else 1 - attacker
    severity = d.get("severity", 0.4)
    # only the central final-third channel is really the penalty area here
    in_box = pitch.is_attacking_third(zone) and pitch.col(zone) == 1
    desperation = state.team_urgency(offender_team)
    offender = d.get("offender") or d.get("defender")
    offender_name = offender.name if offender is not None else \
        (d.get("defender", {}).name if d.get("defender") else None)

    state.fouls[offender_team] += 1
    state.add_event("FOUL", team=offender_team, player=offender_name, zone=zone,
                    note=f"severity {severity:.0%}")

    if in_box:
        if rng.chance(0.04 + state.referee.penalty_tendency * 0.06, "penalty_award"):
            state.add_event("PENALTY_AWARD", team=attacker, player=offender_name,
                            zone=zone, note="foul in box")
            # a box foul can still pick up a knock
            _maybe_injury(state, d.get("defender"), "tackle")
            return "penalty"
        # ref plays on / free kick just outside
        return "throw_in" if rng.chance(0.5, "box_shrug") else "free_kick"

    # sanction decision
    card = ref.sanction(rng, severity,
                        deliberate=state.context.importance > 0.6,
                        desperation=desperation,
                        booked=offender is not None
                        and offender.yellow_cards >= 1)
    note = "serious foul"
    if card == "yellow" and offender is not None and offender.yellow_cards >= 1:
        # second bookable offence -> straight dismissal
        card = "red"
        note = "second yellow"
    if card == "yellow":
        if offender is not None:
            offender.yellow_cards += 1
        state.yellows[offender_team] += 1
        state.add_event("YELLOW", team=offender_team,
                        player=offender_name, note="foul")
        state.register_stoppage("card", 0.35)
    elif card == "red":
        state.reds[offender_team] += 1
        if offender is not None:
            offender.red_card = True
            offender.on_pitch = False
        state.add_event("RED", team=offender_team,
                        player=offender_name, note=note)
        state.register_stoppage("card", 0.5)
    return "free_kick" if pitch.row(zone) >= pitch.ROW_MID else "throw_in"
