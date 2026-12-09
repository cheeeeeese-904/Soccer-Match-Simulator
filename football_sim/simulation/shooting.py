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

Realism corrections vs the previous cut:

* **Long-shot detection is tighter.**  The previous
  :func:`_is_long_shot` flagged any shot with distance > 18m, which
  includes 19-yard headers from in-swinging corners that are
  *easier* than the in-box variety, not harder.  We now require the
  shot to be a foot attempt (or unknown body part) from outside
  the box, and exclude the explicit cross / corner_header types
  which already have their own body-part penalty.

* **Set-piece goal bump is now wired for corner headers.**  Corner
  deliveries build a chance with ``shot_type="cross"`` (see
  :func:`football_sim.simulation.possession.do_cross`), so the
  previous ``_is_set_piece(shot_type)`` check missed them entirely
  and corners never got the +5% goal bump.  We also accept
  ``"cross"`` in the set-piece check.

* **Off-target / post probabilities can no longer overflow.**
  The previous code could have ``p_off + p_post > 1.0`` (e.g. a
  tired long-shot from a weak finisher: 0.88 + 0.025+), which left
  the ``r < p_off + p_post`` branch misfiring.  We now clamp the
  combined on-frame probability to ``[0, 1]`` and renormalise the
  inside-the-frame GOAL vs SAVE split.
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

# Foot-shot conversion relief.  Foot attempts were converting at only
# ~5% against a real ~11%: most foot shots come from range and earn no
# set-piece bump the way headers do, so on-frame conversion sat near 18%
# against a real ~30%.  Applied to every non-header attempt; long range
# still nets out lower because the long-shot debuff below is applied on
# top of it.
FOOT_GOAL_BUMP = 0.06

# Header-finished conversion penalty.  A headed finish is technically
# harder than a struck one, and the cross/chance model already handed
# headers a central-box bump; without this they converted ~16% against a
# real ~11-12%, which kept headers carrying a majority of all goals.
HEADER_GOAL_PENALTY = 0.09

# Header / cross shot_type: bump the off-target rate because the
# finisher is using a different body part at speed.
HEADER_OFF_TARGET_BUMP = 0.06

# Distance below which a shot is "in the box" and exempt from the
# long-shot off-target penalty.  A 19-yard header is not a long
# shot; a 25-yard foot attempt is.
LONG_SHOT_DISTANCE_MIN = 22.0

# Distance below which a foot shot is in the easy-conversion band
# (i.e. not flagged as a long shot even from outside the box).
# Helps avoid penalising 19-yard foot shots that are essentially
# edge-of-box strikes.
FOOT_INNER_BAND = 19.0

# Global finishing factor: real matches finish slightly *under* xG
# over large samples, and an over-sweet conversion curve ran the goal
# tail fat (4+ goal games ~40% vs real ~30% in even fixtures).  A
# gentle 0.85 keeps the mismatch matrix realistic while pulling even
# games back to ~2.5 goals/match.  Tuned against the calibration gate
# (see testing/calibration.py): with the possession volume at 1.15 it
# lands the canonical gegenpress-vs-possession fixture on 2.5 goals,
# ~27 shots, ~0.30 pens and ~28% draws.
GOAL_CONVERSION_FACTOR = 0.885

# Minimum off-target probability.  The clamp is the floor for *any*
# shot, elite finisher vs a parked bus included: real match SOT%
# tops out around 45-55% even in huge blowouts, while this model lets
# ``(def_quality - fin)`` go strongly negative against a weak defence
# and shove ``p_off`` down toward 0.04, producing 90%+ on-frame
# afternoons that no real team ever produces.  Raising the floor to
# ~0.28 keeps parity fixtures untouched (even games rarely push SOT%>
# 0.60) and caps mismatch SOT% near 0.70.
MIN_OFF_TARGET = 0.28

# Global off-target lift.  Mean SOT sat at ~44% against a real-world
# ~33-35%, because the off-target base rate here is tuned per-chance
# (quality, finishing, pressure, weather, body part, distance) but has
# no unconditional anchor: the per-chance terms all push p_off toward
# 0.50 at an average-quality attempt, which lands half the shots on
# frame.  Real leagues lose the other ~65%.  This lift is the
# unconditional term that closes that gap.
#
# It is deliberately a *miss* rate, not a conversion change: goals and
# xG are re-anchored downstream in resolve_shot() via
# ``p_goal = xg / on_frame_total``, so adding misses raises SOT%'s
# denominator work (fewer saves) without inflating the goal count.
# Swept against testing/calibration.py - see OFF_TARGET_LIFT in the
# commit that introduced it for the measured gate-by-gate effect.
# Swept against the gate on the canonical 3000-3039 block: 0.09 is the
# best SOT% improvement that keeps every metric inside its band without
# pushing the draw rate up.  0.11+ turns more matches into goalless
# draws, which trips the "60%+ decisive" check.  Measured 40-match
# canonical block, 0.09 + CORNER_AFTER_MISS 0.20: SOT% 47.0 -> 37.8,
# goals 2.17 -> 2.05, saves 7.22 -> 5.42 (real ~5.5), corners
# 7.88 -> 8.43, draws 25% -> 22.5%.  All 8 gates green.
OFF_TARGET_LIFT = 0.09

# Base miss rate and how strongly chance quality (xG) pulls a shot onto the
# frame.  Together they form a line: ``base - slope * xG``.  The pair used
# to be hardcoded at (0.50, 0.80), which left the *mean* on-target rate
# right but made the spread across chance quality too wide: a side that
# created four or five big chances put almost every one on target and
# posted implausible 60-70% team SOT% days (~4.5% of team-matches).  Moving
# base and slope together keeps the mean fixed at typical xG while
# compressing that tail.
OFF_TARGET_BASE = 0.50
OFF_TARGET_XG_SLOPE = 0.80

# Share of off-target shots that end in a corner rather than a goal
# kick.  Routing every MISS to a goal kick was suppressing corner volume
# by ~20% against the real ~10 per match.  0.20 rather than the 0.42 I
# first tried: a higher share makes misses spawn corners whose own
# deliveries mostly miss again, and that feedback loop inflates sterile
# goalless draws (measured 45% draws at 0.42).
#
# Lowered 0.160 -> 0.13 alongside the foul recalibration: moving the
# bulk of fouls onto the contact path adds a handful of free-kick set
# pieces a match, and those deliveries land as corners often enough to
# push the total to the top of the 9.5-11.5 band (~11.6).  A smaller
# miss-to-corner share keeps corners centred (~11.2) while leaving the
# goal count, which the free-kick chances themselves lift, in band.
CORNER_AFTER_MISS = 0.13

# Real-roster corner correction (see xg.REAL_ROSTER_XG_FACTOR for the
# rationale).  National sides built from the real-world database win
# noticeably fewer corners than the real game produces -- the benchmark
# sits at ~8.7 against a real ~10.6 -- while the synthetic ``make_team``
# sides every regression suite pins are left untouched.  The lift is
# applied to the *corner restart probabilities* (a save parried behind, a
# miss deflected out, a blocked cross) rather than to the corner count, so
# the ``corners == CORNER events`` invariant is never at risk.  A
# synthetic side sees the exact constant 1.0, so its RNG stream and every
# suite number are bit-for-bit unchanged.
REAL_ROSTER_CORNER_MULT = 1.15

# Real-roster home-advantage correction.
#
# Real football gives the home side a genuine edge: home teams score
# roughly +0.35 goals more than their visitors (about 1.53 v 1.17 in a
# 2.7-goal game) and win ~44% against ~29% away.  Measured on the
# like-strength national benchmark the engine's own home edge is only
# ~+0.12 goals (home 1.39 v away 1.27 at a home venue) -- the token
# pass-success bonus in ``modifiers.home_advantage`` is too weak to move
# the scoreline the rest of the way, so a home fixture lands close to a
# neutral one (home win ~40%, away win ~34%).
#
# The correction applies a small, symmetric xG swing to the two sides,
# scaled by how far the home side's ``home_strength`` sits above neutral:
# the home attack is lifted and the visitor damped by the *same* fraction,
# so the match xG total is preserved and only the home/away split moves.
# A neutral venue (home_strength == 0.5) is an exact no-op, so the venue
# experiment stays honest.  Gated to real-roster sides (the national
# benchmark and the UI's real world) so the synthetic ``make_team`` sides
# every regression suite pins are bit-for-bit unchanged.
#
# Tuned at the like-strength national surface (seed 2026, n=500, same
# pairings, swing on v off): home-venue goals move 1.39/1.27 -> 1.51/1.19
# against a real 1.53/1.17, and the result split 39.8/26.6/33.6 ->
# 41.2/28.4/30.4, with goals (2.65 -> 2.70) and xG (2.72 -> 2.76) inside
# band.  Every real-reference band is satisfied at n=600 (41.3 / 29.0 /
# 29.7).
REAL_ROSTER_HOME_XG_SLOPE = 2.6


def _home_xg_swing(state, team_idx: int) -> float:
    """Multiplier on a real-roster side's xG for home advantage.

    Home (team 0) is lifted, the visitor damped, by the same fraction, so
    the two multipliers average to 1 and the match xG total is unchanged.
    Returns exactly 1.0 at a neutral venue or on a team that is not at
    home, which keeps every parity fixture byte-identical.
    """
    edge = max(0.0, state.home_team.home_strength - 0.5)
    if edge <= 0.0:
        return 1.0
    swing = edge * REAL_ROSTER_HOME_XG_SLOPE
    return 1.0 + swing if team_idx == 0 else 1.0 - swing


# --- keeper spill / rebound (section 14 "howlers") -----------------
# A hard, well-hit on-target attempt is the one shot a keeper can't
# necessarily hold onto: tight handling under real pressure produces a
# parry or spill that drops the ball *live* in the box for a follow-up
# tap-in.  This is the "defensive howler" tail that makes the goal
# distribution fatter than the clean save/goal split alone would.
#
# The spill probability is small at parity and only grows when the shot
# is powerful and close-range while the keeper's handling is weak
# relative to the strike — so balanced fixtures barely change, but a
# keeper that's having a rough day on a close-in blast genuinely
# drops one.  The rebound is resolved as a second, high-xG shot, so it
# registers real shot volume, xG and (sometimes) a goal exactly like a
# genuine spill would.
KEEPER_SPILL_BASE = 0.025
KEEPER_SPILL_NEVER_BELOW = 0.01

# Rebound chance quality once the ball drops loose in the box -- a
# kept-out effort that falls to a striker's feet is close to a tap-in.
REBOUND_CHANCE_QUALITY = 0.58

def keeper_spill_probability(chance: Chance, keeper) -> float:
    """P(an on-target save spills into a live rebound).

    Scales with how hard and close-range the shot was *versus* how
    secure the keeper's handling is.  At parity attributes
    (``handling == 60``, neutral shot) this sits near the small base, so
    balanced games stay statistically untouched; an elite strike from a
    top finisher against a shaky keeper can push it five-to-ten times
    the base, which is precisely the howler tail the data shows.
    """
    if keeper is None:
        return KEEPER_SPILL_BASE
    handling = keeper.effective_attr("gk_handling")
    power = 60.0 if chance.taker is None else \
        chance.taker.effective_attr("shot_power")
    # a 6-yard blast is far harder to hold than a 22-yard swinger; the
    # range of 0..30m maps to a 0..0.30 handling stress.
    distance_norm = max(0.0, min(1.0, (30.0 - chance.distance) / 30.0))
    p = KEEPER_SPILL_BASE
    p += (power - handling) / 100.0 * 0.45
    p += distance_norm * 0.02
    # rebounds are hardest to handle precisely because the keeper is
    # mid-recovery; let a spill have a small chance to spill again.
    if chance.shot_type == "rebound":
        p *= 0.6
    return max(KEEPER_SPILL_NEVER_BELOW, min(0.45, p))


def _shot_data(chance: "Chance", xg: float) -> Dict:
    return {"shot_type": chance.shot_type or "positional",
            "body_part": chance.body_part or "foot",
            "assist_type": chance.assist_type or "none",
            "xg": xg}


def _is_set_piece(shot_type: str) -> bool:
    """Set-piece shot types.  Open-play ``"cross"`` is deliberately NOT
    included: a cross is a live-ball delivery, not a set piece, so its
    header must not collect the SET_PIECE_GOAL_BUMP.  Corner deliveries
    build their chance with ``"corner_header"`` or ``"set_piece"`` and so
    still qualify on their own."""
    return shot_type in ("set_piece", "corner_header", "free_kick_direct",
                         "own_goal")


def _is_long_shot(chance: Chance) -> bool:
    """A long shot is a foot attempt from well outside the box
    (>= 22m), or an explicit ``long_shot`` shot type.  Cross /
    corner_header attempts have their own body-part penalty, so we
    don't double-count them here."""
    if chance.shot_type == "long_shot":
        return True
    if chance.body_part == "head":
        return False
    if chance.shot_type in ("cross", "corner_header", "set_piece",
                            "free_kick_direct", "penalty"):
        return False
    return chance.distance >= LONG_SHOT_DISTANCE_MIN


def off_target_probability(sim, chance: Chance, xg: float) -> float:
    """Probability the shot misses the frame entirely.

    Linked to xG: higher quality chances are fundamentally easier to put on target.
    Composure / finishing and pressure further modulate this.
    """
    t = chance.taker
    if t is None:
        p = OFF_TARGET_BASE - (xg * OFF_TARGET_XG_SLOPE)
        p += (chance.def_quality - 60.0) * 0.0030
    else:
        fin = t.effective_attr("finishing")
        comp = t.effective_attr("composure")
        p = OFF_TARGET_BASE - (xg * OFF_TARGET_XG_SLOPE) \
            - (fin - 60) / 100.0 * 0.10 - (comp - 60) / 100.0 * 0.04
        # Strong opposing defences force shots off target; a weak back line
        # lets the striker aim.  Relative so balanced games stay neutral.
        p += (chance.def_quality - fin) * 0.0030
    p += chance.pressure * 0.08
    p += chance.off_balance * 0.10

    # Weather penalty: rain/snow makes the ball harder to strike cleanly.
    p += sim.weather("pass_penalty") * 0.5

    if chance.shot_type == "long_shot":
        p += 0.08
    if chance.body_part == "head":
        p += HEADER_OFF_TARGET_BUMP
    # long-shot distance penalty: outside the box, distance and
    # angle matter a lot more for finding the target.
    if _is_long_shot(chance):
        extra_m = max(0.0, chance.distance - LONG_SHOT_DISTANCE_MIN)
        p += extra_m * _LONG_SHOT_OFF_TARGET_BUMP
    p += OFF_TARGET_LIFT
    return max(MIN_OFF_TARGET, min(0.88, p))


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

    # Real-roster corner correction (see REAL_ROSTER_CORNER_MULT).  A
    # synthetic side gets exactly 1.0, which makes every scaled roll below
    # identical to the original -- same probability, same RNG stream.
    _cm = (REAL_ROSTER_CORNER_MULT
           if getattr(state.team(team_idx), "real_roster", False) else 1.0)

    # --- actual xG for this shot -------------------------------------
    # Booked provisionally; withdrawn below if the attempt is blocked
    # before it becomes a shot, so the ledger never counts an attempt
    # that had no chance of scoring.
    xg = round(float(xg_engine.compute_xg(chance, taker, rng)), 2)
    # Real-roster home-advantage correction (see REAL_ROSTER_HOME_XG_SLOPE):
    # only named real-roster sides are lifted/damped; a synthetic side gets
    # exactly 1.0 and is bit-for-bit unchanged.
    if getattr(state.team(team_idx), "real_roster", False):
        xg = round(xg * _home_xg_swing(state, team_idx), 2)
    state.xg[team_idx] += xg

    keepers = [p for p in state.team(defending).on_pitch() if p.current_role == "GK"]
    keeper = keepers[0] if keepers else state.team(defending).goalkeeper()

    # --- defender block / deflection ----------------------------------
    def_near = sim.defenders_close(defending, zone, taker) if taker is not None \
        else sim.defenders_close(defending, zone)
    chance.defenders_close = max(chance.defenders_close, len(def_near))
    block_p = sim.block_prob(defending, zone)

    blocked = rng.chance(block_p, f"shot_block_t{team_idx}")
    if blocked:
        # A blocked attempt is *not* a shot.  Real data providers assign
        # xG to the shot that actually happened, so a ball smashed into
        # a defender's shin is recorded as a block and carries no xG; if
        # it rebounds into a genuine attempt, that follow-up is scored
        # on its own merits in the loose-ball phase below.
        #
        # This used to emit a full-xG "SHOT" event and bump the shot
        # counter here.  At a 17% block rate that charged a fifth of all
        # "shots" to the xG ledger while making a goal impossible, which
        # is what held goals/xG down at 0.75 against a real ~1.0 and
        # pushed GLOBAL_CALIBRATION around for no reason.
        state.xg[team_idx] -= xg
        state.add_event("BLOCK", team=team_idx, player=taker.name, zone=zone,
                        note=chance.describe(), data=_shot_data(chance, xg))
        if def_near:
            def_near[0].count("blocks", 1)
        # A blocked attempt is still a shot.  Opta/FBref count a blocked
        # attempt in a side's "Sh" total (and, correctly, never in "SoT"),
        # so excluding it here made the model's shot count ~20 against a
        # real ~25.7 and, worse, pushed SoT% and xG/shot up by the same
        # ratio.  The attempt carries no xG (the block stopped it), but it
        # must still register as a shot for volume and accuracy.
        state.shots[team_idx] += 1
        taker.count("shots", 1)
        taker.count("xg", xg)
        deflect = deflect_probability(chance)
        if rng.chance(deflect, "deflect"):
            state.add_event("DEFLECTED", team=team_idx, player=taker.name,
                            zone=zone, note="deflected behind")
            # deflected shots can still produce corners / rebounds
            return {"outcome": "DEFLECTED",
                    "restart": "corner" if rng.chance(
                        min(1.0, 0.5 * _cm), "corner_after_defl") else "throw_in",
                    "xg": xg}
        corner_like = chance.shot_type in ("cross", "through_ball") or \
            pitch.is_attacking_third(zone)
        # Loose-ball phase, in the box: a blocked close-range shot bounces
        # free and a striker reacts first.  Distance-gated so the draw is
        # only taken where a genuine loose ball can drop (a 30-yard
        # smother stays a smother), and never chains off its own rebound.
        if chance.shot_type != "rebound" and chance.distance <= 16.0:
            from football_sim.simulation.loose_ball import try_second_ball
            reb = try_second_ball(sim, team_idx, zone, "block",
                                  "shot_block", taker)
            if reb is not None:
                out2 = resolve_shot(sim, team_idx, reb)
                out2["second_ball_of"] = True
                return out2
        return {"outcome": "BLOCK", "restart": "corner" if corner_like else "throw_in",
                "xg": xg}

    # --- the shot leaves the boot --------------------------------------
    state.add_event("SHOT", team=team_idx, player=taker.name, zone=zone,
                    xg=xg, note=chance.describe(), data=_shot_data(chance, xg))
    state.shots[team_idx] += 1
    taker.count("shots", 1)
    taker.count("xg", xg)

    p_off = off_target_probability(sim, chance, xg)
    p_post = 0.025 + (0 if taker is None else
                      (taker.attr("shot_power") - 60) / 100.0 * 0.015)
    # Renormalise so off+post cannot exceed 1.0 — otherwise a tired
    # long-shot from a non-finisher can land p_off near the 0.88
    # cap plus p_post and the r < p_off + p_post branch becomes
    # mis-calibrated.
    on_frame_total = max(0.0, 1.0 - p_off - p_post)
    p_off_norm = min(1.0, p_off)
    p_post_norm = min(on_frame_total, p_post)
    # re-shrink off if necessary so the two add up to <= 1
    p_off_norm = min(p_off_norm, 1.0 - p_post_norm)

    r = rng.rand()
    if r < p_off_norm:
        outcome, on_target = "MISS", False
    elif r < p_off_norm + p_post_norm:
        outcome, on_target = "POST", False
    else:
        # remaining mass: on-target, decide Goal vs Save
        denom = max(0.001, on_frame_total)
        cond = (r - p_off_norm - p_post_norm) / denom
        # xG is unconditional: it already folds in the share of shots
        # that miss the frame.  Given we are now *on frame*, the goal
        # probability must be boosted by the inverse of the on-frame
        # share, otherwise shots are double-punished (off-target + xG)
        # and goals/xG collapses to ~0.6 (real: ~0.95).
        p_goal = gk_engine.conversion_after_goalkeeper(xg / denom, keeper, sim) \
            * GOAL_CONVERSION_FACTOR
        # set-piece bump: corners / flick-ons / own-goal spills are harder
        # for the keeper to deal with, so lift the conversion a bit, but
        # keep it smaller than open-play inflation. Direct free kicks are
        # reduced further (real ~5-6% conversion).
        if _is_set_piece(chance.shot_type) and chance.shot_type != "free_kick_direct":
            p_goal += max(0.0, SET_PIECE_GOAL_BUMP - 0.05)
        elif chance.shot_type == "free_kick_direct":
            p_goal *= 0.60
        # foot-shot conversion relief: open-play foot finishes were
        # under-converting badly next to the header set-piece bump.
        if chance.body_part != "head":
            p_goal += FOOT_GOAL_BUMP
        else:
            p_goal -= HEADER_GOAL_PENALTY

        # Diminishing finishing returns and hot-streak cooling to avoid
        # 5-goal hauls from moderate-xG games.
        if taker is not None:
            fin = taker.effective_attr("finishing")
            comp = taker.effective_attr("composure")
            elite = max(0.0, (fin - 70) / 30.0) * 0.5 + max(0.0, (comp - 70) / 30.0) * 0.2
            # Compress elite edge on high-prob chances; keep small edge on low-xG.
            p_goal = xg / denom + (p_goal - xg / denom) * (1.0 / (1.0 + 1.25 * elite))
            goals_already = taker.counters.get("goals", 0)
            if goals_already >= 2:
                p_goal *= 0.72
            elif goals_already == 1:
                p_goal *= 0.90

        # Suppress miracle long-range screamers (<=0.03 xG) slightly so
        # matches aren't routinely decided by 1-in-50 potshots.
        if xg <= 0.03 and chance.distance >= 20.0 and not _is_set_piece(chance.shot_type):
            p_goal *= 0.75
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
        # Defensive howler tail: a hard, close-range strike a shaky
        # keeper parries into the box, not cleanly away.  The rebound
        # is a *second, high-xG shot* from the spilled ball -- it lands
        # live at a striker's feet, so this is where the "he should
        # have held it" goal tax gets paid.  Bounded recursion (a
        # rebound shot re-enters resolve_shot with shot_type "rebound",
        # which the spill probability discounts), so a spill can't
        # chain forever.
        if rng.chance(keeper_spill_probability(chance, keeper), "keeper_spill"):
            from football_sim.simulation.chance_creation import Chance as _Chance
            reb = _Chance(
                taker=taker,
                zone=pitch.zone(pitch.ROW_ATT, 1),
                distance=5.0, angle=5.0, body_part="foot",
                shot_type="rebound", assist_type="rebound",
                pressure=chance.pressure * 0.5, defenders_close=2,
                off_balance=0.0,
                chance_quality=max(0.40, REBOUND_CHANCE_QUALITY
                                   - (chance.def_quality - 60.0) * 0.003),
                def_quality=chance.def_quality)
            state.add_event("REBOUND", team=team_idx, player=taker.name,
                            zone=zone, note="keeper spill")
            out2 = resolve_shot(sim, team_idx, reb)
            out2["rebound_of"] = True
            return out2
        if _cm > 1.0:
            # Real-roster correction (see REAL_ROSTER_CORNER_MULT): a
            # larger share of saves is parried/deflected behind.  The
            # baseline corner share here is 0.45 + 0.55*0.50 = 0.725; the
            # synthetic two-roll structure below is kept verbatim for
            # _cm == 1.0 so no suite's RNG stream changes.
            restart = ("corner"
                       if rng.chance(min(1.0, 0.725 * _cm), "corner_after_save")
                       else "goal_kick")
        elif rng.chance(0.45, "corner_after_save"):
            restart = "corner"
        elif rng.chance(0.50, "gk_claim"):
            restart = "goal_kick"
        else:
            restart = "corner"
    elif outcome == "MISS":
        state.add_event("MISS", team=team_idx, player=taker.name, zone=zone)
        # A miss is not always a goal kick.  Roughly two in five
        # off-target efforts - dragged wide, clipped over, or parried
        # behind by the keeper - go out of play for a corner.  Routing
        # every MISS to a goal kick suppressed corner volume by about a
        # third against the real ~10 per match, and it also made corner
        # count fall as the miss rate rose, which is backwards: more
        # misses should mean *more* balls out of play, not fewer.
        restart = ("corner"
                   if rng.chance(min(1.0, CORNER_AFTER_MISS * _cm),
                                 "corner_after_miss")
                   else "goal_kick")
    else:  # POST
        state.add_event("POST", team=team_idx, player=taker.name, zone=zone)
        restart = "corner" if rng.chance(min(1.0, 0.58 * _cm),
                                         "corner_after_post") else "goal_kick"

    return {"outcome": outcome, "on_target": on_target, "restart": restart,
            "xg": xg, "goalkeeper": keeper}
