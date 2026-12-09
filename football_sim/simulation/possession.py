"""Possession engine (sections 8-10, 17 of the blueprint).Possession *emerges* from midfield/passing quality, pressing, tactics,fatigue, scoreline and randomness — and it consists of actual sequences ofactions (GK -> CB -> CM -> RW -> RB -> CM -> ST).  Each action is resolvedagainst concrete attributes; goals, stats and even corners all come out ofthese resolutions.Realism improvements vs the simple base model:* **Per-checkpoint shoot weight tuned to real match totals.**  Real  matches average ~24-26 shots per match *for both teams combined*  (Premier League 2023-24 was 25.3).  The weights in  :func:`choose_action` (8 base in the final third, capped pressure  penalty, 1.6-3+ from midfield) land combined match shot totals in  the 20-26 range with ~2.4-2.7 goals.* **Counter detection gated on regen zone.**  A counter-attack is a  fast transition that started in our own half (or just past the  halfway line) and reaches the final third within  :data:`_COUNTER_MAX_ACTIONS` actions.  The flag is re-evaluated  every action from the regen zone + action count, so a slow  buildup stops being a counter after a few touches, even if the  caller originally flagged it."""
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


def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else float(v)
MAX_ACTIONS = 80
# Per missing outfield player, the extra per-action probability that a
# short-handed side loses the ball.  A man down means fewer outlets and
# more forced / risky passes, so the reduced team's possessions die early
# and its possession share falls.  Zero at 11v11 (gap == 0), so balanced
# games are untouched.
MAN_DOWN_DRIFT = 0.10
# Penalty-award probability on a foul inside the box: a base plus the
# referee's willingness to point to the spot.  Real leagues award ~0.27
# penalties per match (Premier League 0.25-0.35); with ~9 corners and a
# handful of box fouls a game the corner + box paths together land in
# that window after tuning to the measured rate.  These were 0.016/0.034,
# which measured 0.225 pens/match once the shot-geometry work moved shots
# out of the box and reshuffled the underlying event stream -- a real if
# small under-representation against the 0.25-0.35 real window.
#
# The calibration gate reads `(1-slack)*measured <= target <= (1+slack)*measured`,
# so with a 0.35 target and 45% slack the measured rate has to be at least
# 0.2414.  Re-tuning the open-play shooting weights moved the box-entry rate
# again and dropped it to 0.23, so both terms are scaled by ~1.05.
#
# Cross->header supply was later cut so headers fall to a realistic share
# of shots (they were 48% of all shots and 77% of all goals in the
# calibration set).  Crosses fed much of the box traffic that produced
# these fouls, so the base award rate is lifted to hold pens in band.
BOX_FOUL_BASE = 0.030
BOX_FOUL_TENDENCY = 0.028
BOX_FOUL_PENALTY_MULT = 0.95  # calibration: keep penalties in band while set pieces reduced

# Chance a cross becomes a header attempt.  Was 0.22, which made headers
# ~48% of all shots and ~77% of all goals in the calibration set; most
# real crosses are simply cleared, claimed or headed wide of anyone, so
# the base sits lower and headers land at a realistic share.  Cut to 0.06
# once box-shot volume was restored (see FINAL_THIRD_SHOOT_SCALE): the
# extra on-target box attempts carry the saves band so the cross supply
# can finally fall to a real-world level.
CROSS_ATTEMPT_BASE = 0.06
# ---------------------------------------------------------------------------
# Off-ball movement: the "space" a possession creates.
#
# Every possession carries a live ``space`` measure (0..1) of how much
# the team's off-ball runs and passing have pulled the defence out of
# shape.  It starts neutral at 0.5 and moves *with the sequence*: a
# progressive pass, a final-third entry, a completed through-ball or a
# dribble advance all mean the defence is being stretched, while a
# stagnant recycle sags it back and a turnover wipes the gain out.
#
# The space then feeds three things (all neutral at space == 0.5, so the
# calibration bands hold and parity play is untouched on average):
#
#  * chance quality  -- ``build_up_multiplier`` scales the finish,
#    so a team that carved the defence open finishes the move;
#  * pass selection   -- ``pass_pull`` pushes the next ball into the
#    space (progressive, through the centre) instead of recycling;
#  * the shot gate    -- quality already carries the movement, since
#    ``chance.chance_quality`` is what the attempt threshold compares.
SPACE_START = 0.5
SPACE_PROGRESSIVE_PASS = 0.09
    # every completed pass that moves forward
SPACE_FINAL_THIRD_ENTRY = 0.07
   # first time the ball breaks the line
SPACE_THROUGH_BALL = 0.08
        # a through-ball that lands
SPACE_DRIBBLE_ADVANCE = 0.05
     # beating a man and driving on
SPACE_RECYCLE_SAG = 0.05
         # a recycle re-sets the block -> less danger
SPACE_TURNOVER_DROP = 0.18
       # an interception ends the movement threat
# A failed pass that the attacking side still collects.  Real football
# completes ~82% of its passes yet strings together ~9-pass possessions;
# that is only possible if most failures leave the ball in play for the
# same side, which is what this models.
#
# This was 0.74, chosen before two bugs were fixed: every non-foul dribble
# discarded its tackle roll and lost the ball outright, and failed passes
# that the defence reached were credited as mere "lost" passes rather than
# interceptions (INTERCEPTION_P_MAX was set far below the ~0.78 success
# probability of a typical failing pass, so it never fired).  With those
# corrected the benchmark wants 0.90: 112 possessions/match at ~8 passes
# each, against a real 90-130.
LOOSE_BALL_RETAIN = 0.90
# A recovered second ball costs the attack some shape without ending it.
SPACE_LOOSE_BALL_SAG = 0.08

# --- Cross outcome split ---------------------------------------------------
# Where a cross ends up.  Real crosses are overwhelmingly headed clear or
# gathered by the keeper; only ~20% produce an attempt at goal, and a cross
# running out of play for a *goal kick* is a genuine rarity -- it is a pass
# into the box, not a clearance upfield.
#
# The old split sent 0.18 + keep_win/300 (0.35-0.41) of every cross
# straight to a goal kick, which produced ~30 goal kicks a match against a
# real ~11.  Each of those also re-entered the possession loop as a fresh
# POSSESSION_START, so it inflated the possession count as well.
CROSS_GOAL_KICK_BASE = 0.10
CROSS_GOAL_KEEP_SCALE = 1.0 / 600.0
# Of the crosses that miss everyone, this share is deflected behind.
CROSS_BLOCKED_CORNER_CHANCE = 0.12

# --- Through-ball selection ------------------------------------------------
# A through ball is the highest-variance pass in football and is played
# sparingly: roughly 2-4% of all passes, not a tenth of everything a side
# does in the final third.  The old weights made it 3.0 + risk*3 against a
# 30.0 pass weight in the attacking third (9-17% of actions) and up to 4.0
# against 38.0 in the middle.  Because a missed through ball is a hard
# turnover with no loose-ball retention, that single weight ended 14.6% of
# all possessions and stacked up interceptions on top.
THROUGH_WEIGHT_ATT_BASE = 0.9
THROUGH_WEIGHT_ATT_RISK = 1.2
THROUGH_WEIGHT_MID_BASE = 0.4
THROUGH_WEIGHT_MID_RISK = 0.8
THROUGH_WEIGHT_MID_LENGTH = 0.4

# --- Quiet dispossession drift ---------------------------------------------
# A small per-action chance of simply losing the ball, rolled once the attack
# has settled (4+ actions).
#
# Every one of these scales is now 0.  Measured against the benchmark this
# mechanic was ending ~10% of possessions (16 a match) with *no event logged
# at all* -- ``res.events[-1]`` was the previous action, so it also poisoned
# the possession-cause diagnostics.  On top of that it was double-counting:
# every turnover it produced on top of the real failed-pass, dribble and
# through-ball losses pushed possessions to 180/match against a real ~110.
# The ``max(0.008, ...)`` floor in turnover_drift() is retained, so the roll
# still exists at 0.8% per action rather than being unreachable dead code.
TURNOVER_DRIFT_BASE = 0.0
TURNOVER_DRIFT_PRESSURE = 0.0
TURNOVER_DRIFT_TEMPO = 0.0
TURNOVER_DRIFT_RISK = 0.0
# How much the engine wants to beat a man rather than pass.  A single
# multiplier over all three zone defaults so the dribble volume can be
# tuned without re-deriving each zone's weight.
#
# Dribbles are only counted on a successful beat (the DRIBBLE event is
# emitted at the top of do_dribble, once the defender is beaten), so this
# knob moves the "dribbles" benchmark metric roughly in proportion.
DRIBBLE_APPETITE = 0.92

TURNOVER_DRIFT_FINAL_THIRD = 0.0

# Offside rate per through-ball/forward pass attempt.  Raised from 0.006 so
# offsides clear the benchmark's 3.00 floor once through balls (the main
# offside source) were cut back to a realistic selection rate.
OFFSIDE_BASE = 0.010

# --- Dribble selection -----------------------------------------------------
# Real sides attempt ~15-25 dribbles a match.  The old weights (6.0 in the
# attacking third against a 30.0 pass weight, 2.0 + risk*2 in the middle)
# produced 26.1, right on the ceiling, because every attempt -- successful,
# fouled or lost -- emits a DRIBBLE event.
DRIBBLE_WEIGHT_ATT_BASE = 4.2
DRIBBLE_WEIGHT_ATT_RISK = 1.4
DRIBBLE_WEIGHT_MID_BASE = 1.5
DRIBBLE_WEIGHT_MID_RISK = 0.8
DRIBBLE_WEIGHT_DEF = 0.8
# A recycle / hold is a safe short pass, so it almost never fails.
RECYCLE_PASS_SUCCESS = 0.95
# Passing was too easy: the model completed ~90% of its passes against a
# real 78-87%.  This is safe to lower now that a failed pass no longer
# automatically ends the possession (see LOOSE_BALL_RETAIN) - riskier
# passing costs accuracy without collapsing possession length.
PASS_SUCCESS_SCALE = 0.92
# Real football plays ~1000 passes in 90 minutes - about 5.4s of match
# clock per pass.  At the original action times this model managed only
# ~7.7s per pass, i.e. it simulated a visibly slower game than the real
# one: fewer passes, shots, crosses, corners, blocks and fouls all came
# from the same capped action budget inside the 90-minute clock.  The
# scale is a single knob on that budget rather than a re-tuning of every
# action type.  Swept against football_sim.testing.benchmarks: 0.85 lands
# the match on ~830 passes / ~23 shots / ~2.9 goals / ~9.5 corners with
# xG still inside the real band; 0.72 overshoots goals and xG past what
# real football produces.
ACTION_TIME_SCALE = 0.85
SPACE_CEIL = 0.90
SPACE_FLOOR = 0.15
# chance-quality swing per unit of created space: neutral (1.0) at 0.5,
# ~0.86..1.16 across the risk band.
BUILD_UP_QUALITY_SCALE = 0.32
# how much created space steers the next pass forward (added to the
# pass directness; see passing.choose_target_zone).
BUILD_UP_PASS_PULL = 0.35
# A failed pass only counts as an interception - a defender actively winning
# the ball - when the pass had a low chance of success to begin with.  Above
# this, the failure is read as a misplaced or misweighted pass instead.
#
# This was 0.18, which is far below the ~0.78 success probability of a
# typical pass (``pass_success_probability`` * PASS_SUCCESS_SCALE).  Almost
# no failing pass could ever satisfy ``p_succ < 0.18``, so *every* pass
# turnover was attributed as "lost" and failed passes contributed zero
# interceptions -- the metric read ~9 a match against a real 13-21 while
# possession inflated to 180.  Anything from ~0.70 up is unreachable;
# 0.84 credits the ~30% of failures the defence actually reads.
INTERCEPTION_P_MAX = 0.84
# Ceiling on how many times one side can be flagged offside in a match.
# The per-attempt rates already calibrate to the real aggregate (~4 a match
# across both sides), but a side pinned deep behind a very high line can roll
# the dice often enough to reach 8-10, which no league match produces. The
# cap sits *before* the roll, so for every team under it the random sequence
# is untouched and the aggregate cannot move - only the absurd tail is cut.
MAX_OFFSIDES_PER_TEAM = 5
# Per-action chance, at a *fully* ramped mismatch (foul_boost at its
# ceiling), that the overrun side concedes a breaking-up foul while the
# favourite builds past the midfield line.  Sealed to zero at parity.
UNDERDOG_FOUL_RATE = 0.02
# Contact fouls away from the ball.  Real matches are full of niggly
# fouls that are not failed take-ons (shirt pulls, a late nibble on the
# receiver).  Modelling fouls *only* off dribble-DUELs forced the
# referee to call three of every four challenges a foul to reach the
# real foul count, which starved clean tackles (a side could finish a
# match with none) and left PPDA - whose denominator is tackles - with
# no signal.  A baseline on ordinary possession actions carries the bulk
# of the fouls instead, so a take-on foul can be the minority outcome it
# really is.  Applies to both sides, in the middle and attacking thirds.
CONTACT_FOUL_BASE = 0.0150
# Ceiling on a side's fouls from this path; without it an overrun side
# would keep conceding past any realistic count.
CONTACT_FOUL_CAP = 22
# Real-roster foul correction (see xg.REAL_ROSTER_XG_FACTOR for the
# rationale).  National sides built from the real-world database commit
# noticeably fewer fouls than the real game produces -- the benchmark sits
# at ~20.7 against a real ~24.2 -- while the synthetic ``make_team`` sides
# every regression suite pins are left untouched.  The multiplier scales
# the *decision* probabilities of all three open-play foul paths (contact
# 65%, take-on 31%, through-ball 4%), never the count itself, so the
# ``fouls == FOUL events`` invariant is never at risk.  A synthetic side
# gets exactly 1.0, so its RNG stream and every suite number are
# bit-for-bit unchanged.
REAL_ROSTER_FOUL_MULT = 1.15
# Real-roster yellow-card damping.  Raising the foul count to the real
# ~24 lifted bookings with it (the sim's card model already whistles a
# booking slightly too readily: ~5 fouls per yellow against a real ~7.3),
# which pushed yellows to ~4.9 and would have been the one green number
# this change spoiled.  Damping only the yellow probability for real-roster
# offenders brings the national surface to ~3.5 yellows -- matching the
# real game -- and leaves the straight-red chances (already in band) alone.
# Synthetic offenders get exactly 1.0, so no suite's stream moves.
REAL_ROSTER_CARD_MULT = 0.72
# action -> base time in minutes (scaled by tempo)
# Real average possession lasts ~12-15s and matches contain ~200+
# open-play possessions; the old per-action costs (9-13s) only allowed
# ~120 possessions in 90 minutes, which starved every downstream event
# (shots, crosses, corners, fouls) to ~40% of real rates.
#
# Calibration re-tune: the current action costs pushed possession
# volume so high that matches ran ~31 shots / 3.7 goals with a 40%
# correlated-draw tail.  A uniform 1.15 slows the game to ~27 shots
# and ~2.5 goals, and drops even fixtures to ~28% draws (see
# testing/calibration.py).  Re-tune this alongside
# shooting.GOAL_CONVERSION_FACTOR.
_ACTION_TIME = {    "pass_short": 0.075, "pass_medium": 0.109, "pass_long": 0.161,    "dribble": 0.092, "through": 0.138, "cross": 0.092, "recycle": 0.173,    "hold": 0.138, "shot": 0.069, "end": 0.046,}
# A counter-attack is a fast transition that started in our own half
# (or just past the halfway line) and reaches the final third within
# a small number of actions.  This is the action-count threshold past
# which a possession has clearly developed into a slow buildup, even
# if the caller flagged it as a counter.
_COUNTER_MAX_ACTIONS = 3
# Global shot-appetite multiplier (section 5 "attack weight").  The
# base shoot weights in :func:`choose_action` are tuned to real match
# shot totals (~25 total shots modern league); this scale lets the
# calibration gate tune volume in lockstep without re-touching the
# position/urgency multipliers that shape which runs shoot.
_SHOOT_WEIGHT_SCALE = 0.36
  # was 0.88; shot distance now sets the shape of the
    # map, so this is pure volume.  Swept with MID_LONG_SHOT_WEIGHT against the
    # benchmark's own seed set: 0.36 lands ~24 shots / ~3.0 goals / ~3.1 xG.
_CROSS_WEIGHT_SCALE = 2.25
  # real sides cross ~35-45 times a match, more often than they shoot.
  # Raised from 1.30, which produced only ~20 crosses a match: the wide
  # branches were drowned out by the pass weight, so the model played a
  # narrow, shot-heavy game unlike real football.  2.00 lands ~30-33
  # crosses without inflating goals, and it narrows shot-count variance,
  # so evenly matched sides no longer split as easily into one team
  # monopolising the chances.
# Appetite for speculative efforts from the middle third.  This is the
# dial that sets xG *per shot*: every shot it adds is a low-value long
# effort, so raising it lifts shot volume while pulling the average back
# toward the real ~0.11 from the model's ~0.13.  Cut from 2.6 to 0.8 once
# the final-third shoot weight (below) was repaired: the middle third was
# supplying ~62% of its own shots from beyond 25m and ~27% of ALL shots
# from beyond 32m, against a real ~15% and a shot map that should be
# box-weighted.  Shifting that appetite to the final third keeps the shot
# count and xG per shot realistic while moving the map into the area.
MID_LONG_SHOT_WEIGHT = 0.8
# Final-third shooting appetite.  Paired with MID_LONG_SHOT_WEIGHT this
# sets the *mix* of shots rather than the count: trading a long effort
# for a close-range one holds shots steady while pulling xG per shot up
# toward the real box-heavy profile.  It scales BOTH the counter and the
# open-play final-third shoot weight (the open-play branch used to ignore
# it, so the knob only ever moved counters).  Raised from 1.0 to 8.5 to
# move the shot map from a cross/long-dominated one into the area, which
# is what brings the header share down to a realistic ~1/4 of all shots.
# Trimmed to 6.5 once chance_creation.FINAL_THIRD_DIST_SLOPE was relaxed:
# the wider range spread keeps xG/shot near the real ~0.12, but at full
# appetite the counter/direct styles turned it into shot spam (style-mix
# scoring went 2.88 -> 3.41, past the monte-carlo ceiling).  6.5 holds
# whole-competition scoring near the 2.6 centre with ~22-23 shots.
FINAL_THIRD_SHOOT_SCALE = 6.5
# How much a counter's ``counter_quality`` relieves the pressure the
# ball-carrier faces: a clean break vs a disorganized / high-line
# defence plays at reduced effective pressure.  The relief scales off
# ``(1 - line)``: a deep-recovering block attacks through the space its
# own line concedes (its counter IS the attack), whereas a team that
# already defends high plays its breaks against the opponent's own
# compact line and gains far less from the turnover.
_COUNTER_PRESSURE_RELIEF = 1.1
def _counter_pressure_factor(actions: int, counter_quality: float,                             line: float) -> float:
    """Effective pressure multiplier during a live counter.    A genuine counter hits a *disorganized* defense: the effective    action pressure while the transition is live is the nominal    pressure scaled down by the break's quality.  The lower the    recovering team's defensive line the more of its attack is a    turnover break, so the relief is strongest for back-five blocks    and nearly nil for gegenpressing sides.    """
    if counter_quality <= 0.0:
        return 1.0
    return 1.0 - _COUNTER_PRESSURE_RELIEF * (1.0 - line) * counter_quality
@dataclass
class PossessionResult:
    attacker: int
    duration: float = 0.0
    terminal: str = "turnover"
       # turnover/shot/corner/penalty/offside/
                                     # goal_kick/clearance/throw_in/kickoff
    passes: int = 0
    progressive_passes: int = 0
    touches: int = 0
    final_third_entries: int = 0
    counter: bool = False
    end_zone: Optional[int] = None
        # zone the ball was lost / played
                                          # in when the possession ended
                                          # (attacker's frame)
    space: float = 0.5
               # off-ball space created this sequence;
                                     # see the SPACE_* constants above
    shot: Optional[dict] = None
      # shootmod outcome dict when a shot happened
    events: List[str] = field(default_factory=list)
    note: str = ""
    howler: bool = False
             # True when a defensive mistake made the shot
def _space_add(res: PossessionResult, amt: float) -> None:
    res.space = min(SPACE_CEIL, res.space + amt)
def _space_sag(res: PossessionResult, amt: float) -> None:
    res.space = max(SPACE_FLOOR, res.space - amt)
def build_up_multiplier(res: PossessionResult) -> float:
    """Chance-quality multiplier from a possession's off-ball movement.    1.0 at neutral (space 0.5); >1 when the defence was stretched."""
    return 1.0 + (res.space - SPACE_START) * BUILD_UP_QUALITY_SCALE
def pass_pull(res: PossessionResult) -> float:
    """How strongly created space steers the next pass forward."""
    return BUILD_UP_PASS_PULL * (res.space - SPACE_START)
# Mapping of player positions to action weight multipliers.
# Format: { position: { action: multiplier } }
POSITION_BEHAVIOR = {    "ST": {"shoot": 1.5, "dribble": 1.2, "pass": 0.8, "recycle": 0.7},    "AM": {"through": 1.4, "shoot": 1.3, "pass": 1.1, "recycle": 0.9},    "W":  {"cross": 1.6, "dribble": 1.3, "pass": 1.0, "recycle": 0.8},    "CM": {"pass": 1.3, "recycle": 1.2, "through": 1.1, "shoot": 0.9},    "DM": {"recycle": 1.5, "pass": 1.2, "shoot": 0.5, "dribble": 0.8},    "FB": {"cross": 1.3, "pass": 1.1, "dribble": 1.0, "recycle": 0.9},    "CB": {"pass": 1.1, "recycle": 1.3, "shoot": 0.4, "dribble": 0.7},    "GK": {"pass": 1.2, "recycle": 1.4, "shoot": 0.1, "dribble": 0.5},}
def _time(action: str, tempo: float) -> float:
    base = _ACTION_TIME.get(action, 0.075)
    return base * (1.40 - 0.40 * tempo) * ACTION_TIME_SCALE
def _defensive_howler_probability(chance) -> float:
    """P(a rejected chance turns out to be a defensive mistake, not a    solid recycle).    The attacking move fizzles and the play is recycled -- but a    *weak* back line is exactly the side that mis-controls a bouncing    clearance under pressure, handing the attacker a clean look from    the same spot.  Only the defensive skill gap and the pressure the    move was under matter: an evenly-matched, calm recycle stays a    recycle (small determinism-free base, never deleted by damps), and    the roll is cheap so a howler can't be a wall of randomness.    """
    if chance is None:
        return 0.0
    weak = max(0.0, 60.0 - chance.def_quality) / 100.0
    return 0.015 + weak * 0.08 + chance.pressure * 0.03
def _started_in_own_half(start_zone: int) -> bool:
    """A counter only counts as a counter if the regen was in our own    half (or just past the centre line).  Otherwise it's a slow build."""
    from football_sim.simulation.pitch import ROW_DEF, ROW_MID
    return pitch.row(start_zone) <= ROW_MID
def _is_counter(start_zone: int, actions: int) -> bool:
    """Counter = regen in our own half AND fewer than a few actions in."""
    return _started_in_own_half(start_zone) and actions <= _COUNTER_MAX_ACTIONS
def simulate_possession(sim, attacker: int, start_zone: int,                        counter: bool = False) -> PossessionResult:
    """Run one possession for team ``attacker`` from ``start_zone``."""
    state: MatchState = sim.state
    rng = sim.rng
    tactic = sim.tactic(attacker)
    settings = tactic.settings
    tempo = settings["tempo"]
    # Game-state extremes also move the tempo: an all-out siege hurries
    # every action (cramming more chances into the remaining minutes) while
    # a time-wasting leader dawdles (each action eats more of the clock).
    _xt_mode, _xt_level = score_extremes(state, attacker)
    if _xt_mode == "siege" and _xt_level > 0.0:
        tempo = min(1.0, tempo + 0.10 * _xt_level)
    elif _xt_mode == "waste" and _xt_level > 0.0:
        tempo = max(0.05, tempo - 0.12 * _xt_level)

    style = str(getattr(state.team(attacker), "style", "") or "").lower()
    pos_styles = {"tiki_taka", "possession", "possession_control", "control"}
    direct_styles = {"direct", "counter", "counter_attack", "transition", "long_ball"}
    possession_bias = 0.04 if style in pos_styles else (-0.03 if style in direct_styles else 0.0)
    # Identity gap: technical possession sides should hold the ball more
    # against transition-first teams, who accept lower share for quicker breaks.
    opp_style = str(getattr(state.team(1 - attacker), "style", "") or "").lower()
    if style in pos_styles and opp_style in direct_styles:
        possession_bias += 0.03
    elif style in direct_styles and opp_style in pos_styles:
        possession_bias -= 0.03
    if state.goal_differential(attacker) < 0 and state.clock.minute >= 70:
        opp_tac = sim.tactic(1 - attacker)
        opp_line = opp_tac.settings.get("defensive_line", 0.5)
        opp_form = str(opp_tac.settings.get("formation", ""))
        if opp_line <= 0.25 or opp_form in ("5-4-1", "4-5-1"):
            possession_bias += 0.08
    possession_bias = max(-0.08, min(0.14, possession_bias))
    tempo = clamp01(tempo - possession_bias * 0.25)
    res = PossessionResult(attacker=attacker, counter=False)
    zone = start_zone
    entered_final = pitch.is_attacking_third(zone)
    holder = None
    actions = 0
    shot_taken = False
    progressed_now = False
    # A genuine counter hits a *disorganized* defense: the opponent has
    # just lost the ball, so the press that would apply in open play is
    # not fully set.  counter_quality is computed by the transition
    # engine (high-line exposure, runners, zone) and here it relieves
    # the action pressure while the counter is live — a clean break
    # against a high line is far easier to progress than patient
    # buildup against a settled block.
    from football_sim.simulation.transitions import counter_quality as _cq
    counter_quality = (_cq(state, sim.team(attacker),                           sim.team(1 - attacker), start_zone)                       if counter else 0.0)
    mo_bonus = sim.momentum_bonus(attacker)
    fb = sim.form_bonus(attacker)
    ha = sim.home_advantage(attacker)
    w_pass = sim.weather("pass_penalty")
    recycle_success = clamp01(RECYCLE_PASS_SUCCESS + possession_bias * 0.12)
    while actions < MAX_ACTIONS:
        holder = sim.pick_holder(attacker, zone)
        # Breaking-up contact foul by the defending side: a side concedes
        # cheap fouls trying to stop the favourite *building*, even in
        # phases where it is never dribbled at (the dribble-DUEL path
        # only catches actual attempts).  A flat base rate supplies the
        # ordinary niggly fouls for every side; the mismatch ramp
        # (foul_boost / FOUL_MAX, 0..1) adds extra ones for a side being
        # overrun.
        _frmp = sim.foul_boost(1 - attacker) / sim.FOUL_MAX
        _cfp = CONTACT_FOUL_BASE + _frmp * UNDERDOG_FOUL_RATE
        # Real-roster correction (see REAL_ROSTER_FOUL_MULT): the bulk of
        # the foul count rides on this path, so it carries the lift.
        if getattr(state.team(1 - attacker), "real_roster", False):
            _cfp *= REAL_ROSTER_FOUL_MULT
        if _cfp > 0.0 and actions >= 1 \
                and pitch.row(zone) >= pitch.ROW_MID \
                and state.fouls[1 - attacker] < CONTACT_FOUL_CAP \
                and rng.chance(_cfp, "contact_foul"):
            _dfn = sim.nearest_defender(1 - attacker, zone, holder)
            if _dfn is not None:
                from football_sim.match.referee import tackle_severity
                _sev = tackle_severity(rng, _dfn,                                       sim.tactic(1 - attacker).settings["risk"])
                t = _time("dribble", tempo)
                state.clock.advance(t)
                res.duration += t
                _maybe_injury(state, holder, "tackle")
                res.terminal = foul_terminal(state, attacker, zone, {                    "severity": _sev, "defender": _dfn, "victim": holder,                    "offender": foul_offender(state, 1 - attacker, zone, _dfn),                    "zone": zone})
                if res.terminal == "continue":
                    zone = pitch.zone(pitch.ROW_MID, 1)
                else:
                    break
        is_counter_now = counter and _is_counter(start_zone, actions)
        action_pressure = sim.pressure_on(attacker, zone)
        if counter:            # The disorganization that created the break persists while
            # the ball moves at speed - the opponents only reset once
            # the possession slows down.  counter_quality carries the
            # space/runners that made it a clean break, so use it as a
            # pressure *relief* that decays as the possession lengthens.
            action_pressure *= _counter_pressure_factor(                actions, counter_quality,                sim.tactic(attacker).settings["defensive_line"])
        holder_is_wide = pitch.is_wide(zone)
        decision = choose_action(sim, attacker, zone, is_counter_now,                                 action_pressure, holder, actions)
        res.touches += 1
        if decision == "shoot":
            shot_type = pick_shot_type(sim, attacker, zone, is_counter_now,                                       holder_is_wide)
            assist_type = assist_for(holder, how_came(zone, is_counter_now))
            defenders = sim.defenders_close(1 - attacker, zone, holder)
            press = action_pressure
            chance = build_chance(state, attacker, sim.team(attacker), zone,                                  shot_type, assist_type, holder, press,                                  len(defenders), counter=is_counter_now,                                  build_multiplier=build_up_multiplier(res))
            # Prevent low-value potshots from deep/defensive roles outside box.
            role = holder.current_role or holder.position
            outside_box = chance.distance >= 17.0
            if outside_box and role in ("CB", "FB", "DM", "GK"):
                try:
                    from football_sim.simulation.xg import compute_xg as _compute_xg
                    est_xg = _compute_xg(chance)
                except Exception:
                    est_xg = 0.0
                if est_xg < 0.08:
                    # recycle instead of taking low-value long shot
                    t = _time("recycle", tempo)
                    state.clock.advance(t)
                    res.duration += t
                    _space_sag(res, SPACE_RECYCLE_SAG)
                    zone = pitch.zone(pitch.ROW_MID, 1 if not holder_is_wide else pitch.col(zone))
                    actions += 1
                    continue
            if chance_goes_to_shot(state, chance,                                   sim.volume_damping(attacker),                                   desperation=sim.shot_desperation(attacker),                                   rng=sim.rng):
                t = _time("shot", tempo)
                state.clock.advance(t)
                res.duration += t
                out = shootmod.resolve_shot(sim, attacker, chance)
                res.shot = out
                shot_taken = True
                res.terminal = classify_shot_restart(out)
                res.note = chance.describe()
                break
            else:                # the chance fizzled but the ball stays in play — recycle
                t = _time("recycle", tempo)
                state.clock.advance(t)
                res.duration += t
                res.events.append("MISSED_CHANCE")
                # Defensive howler: a weak back line fumbles the recycle
                # and hands the attacker a tap-in-quality look from the
                # same spot.  Rare, defence-gated, and it converts a
                # would-be nothing into the kind of goal a broadcast
                # would call "a gift".
                if rng.chance(_defensive_howler_probability(chance),                              "defensive_howler"):
                    gift = build_chance(state, attacker, sim.team(attacker),                                        zone, shot_type, "defensive_error",                                        holder, press * 0.4,                                        max(0, len(defenders) - 1),                                        counter=is_counter_now,                                        build_multiplier=build_up_multiplier(res))
                    gift.chance_quality = max(                        gift.chance_quality, 0.42 + (60.0 - chance.def_quality) / 100.0 * 0.10)
                    t = _time("shot", tempo)
                    state.clock.advance(t)
                    res.duration += t
                    out = shootmod.resolve_shot(sim, attacker, gift)
                    res.shot = out
                    res.howler = True
                    shot_taken = True
                    res.terminal = classify_shot_restart(out)
                    res.note = gift.describe() + " (defensive howler)"
                    break
                zone = pitch.zone(pitch.ROW_MID, 1)
                actions += 1
                continue
        elif decision == "cross":
            t = _time("cross", tempo)
            state.clock.advance(t)
            res.duration += t
            c_out = do_cross(sim, attacker, zone, holder, is_counter_now,                             build=build_up_multiplier(res))
            res.events.append("CROSS")
            if c_out["type"] == "chance":
                chance = c_out["chance"]
                if chance_goes_to_shot(state, chance,                                       sim.volume_damping(attacker),                                       desperation=sim.shot_desperation(attacker),                                       rng=sim.rng):
                    t = _time("shot", tempo)
                    state.clock.advance(t)
                    res.duration += t
                    out = shootmod.resolve_shot(sim, attacker, chance)
                    res.shot = out
                    shot_taken = True
                    res.terminal = classify_shot_restart(out)
                    res.note = chance.describe()
                    break
                zone = pitch.zone(pitch.ROW_MID, 1)
                actions += 1
                continue
            elif c_out["type"] == "advance":
                zone = c_out["zone"]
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
            t = _time("dribble", tempo)
            state.clock.advance(t)
            res.duration += t
            d_out = do_dribble(sim, attacker, zone, holder, action_pressure)
            res.events.append("DRIBBLE")
            if d_out["type"] == "advance":
                zone = d_out["zone"]
                # a successful dribble doesn't create a counter on its own
                _space_add(res, SPACE_DRIBBLE_ADVANCE)
            elif d_out["type"] == "foul":
                res.terminal = foul_terminal(state, attacker, zone, d_out)
                if res.terminal == "continue":
                    zone = pitch.zone(pitch.ROW_MID, 1)
                else:
                    break
            elif d_out["type"] == "tackle":
                res.terminal = "turnover"
                break
            elif d_out["type"] == "loose":
                if rng.chance(LOOSE_BALL_RETAIN, "loose_ball_retain"):
                    res.events.append("SECOND_BALL")
                    state.add_event("SECOND_BALL", team=attacker,                                        player=holder.name, zone=zone,                                        note="dribble")
                    _space_sag(res, SPACE_LOOSE_BALL_SAG)
                    actions += 1
                    continue
                defender = d_out.get("defender")
                if defender is not None:
                    defender.count("interceptions", 1)
                    state.add_event("INTERCEPTION", team=1 - attacker,                                        player=defender.name, secondary=holder.name,                                        zone=zone, note="dribble")
                res.events.append("TURNOVER_PASS")
                _space_sag(res, SPACE_TURNOVER_DROP)
                res.terminal = "turnover"
                break
        elif decision == "through":
            t = _time("through", tempo)
            state.clock.advance(t)
            res.duration += t
            t_out = do_through_ball(sim, attacker, zone, holder,                                    action_pressure)
            res.touches += 1
            res.events.append("THROUGH_BALL")
            if t_out["type"] == "success":
                res.progressive_passes += 1
                res.passes += 1
                holder.count("through_balls", 1)
                zone = t_out["zone"]
                progressed_now = True
                _space_add(res, SPACE_THROUGH_BALL)
                # Successful through ball: usually becomes immediate inside-box shot.
                if rng.chance(0.75, "through_ball_shot"):
                    taker = _inside_box_finisher(sim, attacker)
                    ch = build_chance(sim.state, attacker, sim.state.team(attacker), zone,
                                      "through_ball", "through_ball", taker,
                                      action_pressure, 1,
                                      counter=is_counter_now,
                                      build_multiplier=build_up_multiplier(res))
                    ch.assist_player = holder.name
                    res.shot = ch
                    from football_sim.simulation.xg import compute_xg as _cxg
                    res.shot_xg = _cxg(ch)
                    res.terminal = "shot"
                    res.events.append("SHOT")
                    break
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
                target = passmod.choose_target_zone(                    rng, tactic, zone, is_counter_now, holder_is_wide,                    pull=pass_pull(res), sim=sim, attacker=attacker,                    holder=holder)
                pass_type = passmod.passing_length_for(tactic, zone, rng)
                p_succ = passmod.pass_success_probability(                    holder, action_pressure, pass_type, tempo,                    settings["passing_length"], w_pass, mo_bonus + fb + ha, 0.0,                    defender_ability=sim.compressed_defender_ability(attacker))
                p_succ *= PASS_SUCCESS_SCALE
                if rng.chance(p_succ, f"pass_{pass_type}"):
                    res.passes += 1
                    holder.count("passes", 1)
                    progressive = pitch.row(target) > pitch.row(zone)
                    if progressive:
                        res.progressive_passes += 1
                        holder.count("progressive_passes", 1)
                        _space_add(res, SPACE_PROGRESSIVE_PASS)
                    t = _time("pass_" + pass_type, tempo)
                    state.clock.advance(t)
                    res.duration += t
                    state.add_event("PASS", team=attacker, player=holder.name,                                    secondary=target_receiver(sim, attacker, target),                                    zone=zone, outcome="success" if progressive else "lateral",                                    note=pass_type)
                    zone = target
                    if not entered_final and pitch.is_attacking_third(zone):
                        entered_final = True
                        res.final_third_entries += 1
                        _space_add(res, SPACE_FINAL_THIRD_ENTRY)
                    # offside risk on progressive entry with high line
                    if (progressive and pitch.is_attacking_third(zone)                            and state.offsides[attacker] < MAX_OFFSIDES_PER_TEAM):
                        if rng.chance(offside_prob(sim, attacker, zone), "offside"):
                            res.terminal = "offside"
                            res.events.append("OFFSIDE")
                            break
                else:                    # who retrieves?
                    rec = sim.nearest_defender(1 - attacker, zone, holder)
                    # A failed pass is only an *interception* when the
                    # defender actually read it.  ``p_succ`` is the model's
                    # own estimate of how likely the defence was to get to
                    # the ball, so a pass that failed despite a low chance
                    # of success was won by the defender, while one that
                    # failed on a good pass was simply misplaced.  Counting
                    # every failed pass as an interception put the team
                    # total near 35 instead of the real 8-20.
                    won = rec is not None and p_succ < INTERCEPTION_P_MAX
                    state.add_event("PASS", team=attacker, player=holder.name,                                    secondary=rec.name if rec else None,                                    zone=zone,                                    outcome="intercepted" if won else "lost",                                    note=pass_type)
                    # A misdirected pass is not automatically a turnover.
                    # Real football's ~82% completion coexists with
                    # possessions of ~9 passes, which is only consistent if
                    # most failures leave the ball in play for the same
                    # side: it runs out of play, sits up, or bobbles to a
                    # team-mate.  Routing every failure straight to the
                    # other side capped possessions at ~3.5 passes and held
                    # the whole match at ~600 passes against a real ~1000,
                    # and starved everything downstream of ball movement -
                    # shots, crosses, corners, blocks, fouls.
                    if rng.chance(LOOSE_BALL_RETAIN, "loose_ball_retain"):
                        res.events.append("SECOND_BALL")
                        state.add_event("SECOND_BALL", team=attacker,                                        player=holder.name, zone=zone,                                        note=pass_type)
                        # the attack survives but loses its forward edge
                        _space_sag(res, SPACE_LOOSE_BALL_SAG)
                        zone = zone
                        actions += 1
                        continue
                    res.events.append("TURNOVER_PASS")
                    _space_sag(res, SPACE_TURNOVER_DROP)
                    if rec and won:
                        rec.count("interceptions", 1)
                        state.add_event("INTERCEPTION", team=1 - attacker,                                        player=rec.name, secondary=holder.name,                                        zone=zone, note=pass_type)
                    res.terminal = "turnover"
                    break
                # pass types cost stamina
                if pass_type == "long":
                    holder.take_fatigue(0.22 * sim.fatigue_mult())
                elif progressive:
                    holder.take_fatigue(0.16 * sim.fatigue_mult())
            elif decision == "recycle":
                t = _time("recycle", tempo)
                state.clock.advance(t)
                res.duration += t
                state.add_event("RECYCLE", team=attacker, player=holder.name,                                zone=zone)
                # Recycling *is* a pass - a safe one, played backwards or
                # sideways to reset the block.  Logging it only as RECYCLE
                # left ~8% of every possession's actions uncounted, which is
                # a large part of why the match produced ~600 passes against
                # a real ~1000 while the underlying ball movement was
                # closer than the totals suggested.
                recycle = rng.chance(recycle_success, "recycle_ok")
                state.add_event("PASS", team=attacker, player=holder.name,                                zone=zone,                                outcome="lateral" if recycle else "lost",                                note="recycle")
                if recycle:
                    holder.count("passes", 1)
                    res.passes += 1
                    _space_sag(res, SPACE_RECYCLE_SAG)
                    zone = pitch.zone(pitch.ROW_MID,                                      1 if not holder_is_wide else pitch.col(zone))
                else:
                    _space_sag(res, SPACE_TURNOVER_DROP)
                    res.events.append("TURNOVER_PASS")
                    res.terminal = "turnover"
                    break
            else:  # hold
                t = _time("hold", tempo)
                state.clock.advance(t)
                res.duration += t
                holder.take_fatigue(0.04 * sim.fatigue_mult())
                # same reasoning as recycle: keeping the ball is a pass.
                state.add_event("PASS", team=attacker, player=holder.name,                                zone=zone,                                outcome="lateral"                                if rng.chance(recycle_success, "hold_ok")                                else "lost",                                note="hold")
        actions += 1
        # random scrub — possession doesn't last forever
        drift_p = turnover_drift(sim, attacker, zone) * (1.0 - possession_bias * 0.35)
        if actions >= 4 and rng.chance(max(0.004, drift_p), "drift"):
            res.terminal = "turnover"
            break
        if not shot_taken and actions > 12:            # long holds revert to lower risk after a while
            pass
    if not shot_taken and res.terminal not in ("corner", "penalty", "offside",                                               "goal_kick", "clearance",                                               "free_kick", "throw_in"):
        res.terminal = "turnover"
    # Final counter flag: only if it remained a counter throughout
    res.counter = counter and _is_counter(start_zone, actions)
    # Apply possession time to the team.  The duration field is
    # tempo-scaled (every action cost ``_time(action, tempo)`` =
    # ``base * (1.7 - tempo)``), so dividing by the tempo factor
    # yields a tempo-neutral measure: who handled the ball for more
    # actions, not who *played slower*.  Without this, low-tempo
    # parked sides inflate their possession share by recycling
    # slowly in their own half, which produced anti-real stats like
    # "59% possession, 1 shot, 0.08 xG".
    # NOTE: use the (possibly game-state-nudged) tempo that actually
    # accounted ``res.duration``, not the base tactic tempo.
    state.possession_time[attacker] += res.duration / (1.40 - 0.40 * tempo)
    res.end_zone = zone
    return res
def _inside_box_finisher(sim, attacker: int, wide_prefer: bool = False) -> Player:
    team = sim.state.team(attacker)
    pool = [p for p in team.on_pitch() if p.current_role != "GK"]
    if not pool:
        return team.goalkeeper() or team.squad[0]
    def score(p: Player) -> float:
        s = weighted_attr(p, ("finishing", "off_ball_movement", "heading", "positioning"))
        role = p.current_role or p.position
        if role == "ST":
            s += 8.0
        elif role in ("W", "AM"):
            s += 5.0 if wide_prefer else 3.0
        return s
    return max(pool, key=score)


# ---------------------------------------------------------------------------
#  Action selection
# ---------------------------------------------------------------------------
def score_extremes(state, team_idx: int) -> tuple:
    """Late-game behaviour extremes for ``team_idx``.    Returns ``(mode, level)`` with ``mode`` one of ``"siege"``,    ``"waste"`` or ``None`` and ``level`` in 0..1:    * ``"siege"`` — a side chasing the score late throws numbers forward      and plays at the goal: higher shoot/cross/through appetite, plus a      tempo nudge so more actions fit into the remaining minutes.    * ``"waste"`` — a side protecting the lead kills the game: holds and      recycles instead of gambling, and drains the clock on every action.    Both are score-gated and time-ramped, so a hung 0-0 game or a    comfortable early lead never triggers either extreme.    """
    diff = state.goal_differential(team_idx)
    minute = min(state.clock.minute, 90.0)
    if diff < 0:        # siege: ramps from ~68' (2+ behind) / ~75' (1 behind), severity
        # grows with the deficit so a 3-goal mountain in the 88th is
        # thrown everything-and-the-kitchen-sink.
        if diff <= -2:
            t = max(0.0, (minute - 68.0) / 20.0)
        else:
            t = max(0.0, (minute - 75.0) / 15.0)
        seg = min(1.0, t)
        if seg <= 0.0:
            return None, 0.0
        return "siege", min(1.0, seg + min(1.0, -diff) * 0.25)
    if diff > 0:        # waste: a 2-goal cushion starts draining the clock from ~70',
        # a single-goal lead from ~78'.
        if diff >= 2:
            t = max(0.0, (minute - 70.0) / 20.0)
        else:
            t = max(0.0, (minute - 78.0) / 12.0)
        seg = min(1.0, t)
        if seg <= 0.0:
            return None, 0.0
        return "waste", min(1.0, seg + min(1.0, diff - 1) * 0.20)
    return None, 0.0
def choose_action(sim, attacker: int, zone: int, counter: bool,                  pressure: float, holder: Player, actions: int) -> str:
    rng = sim.rng
    tactic = sim.tactic(attacker)
    s = tactic.settings
    r = pitch.row(zone)
    state = sim.state
    weights = {"pass": 30.0, "dribble": 6.0 * DRIBBLE_APPETITE, "recycle": 4.0, "hold": 2.0}
    wif = pitch.is_wide(zone)
    # 1. Base weights by zone
    if r == pitch.ROW_ATT:
        weights["pass"] = 30.0
        weights["recycle"] = 4.0
        # Defensive pressure smothers the desire to shoot.
        # High pressure makes the attacker panic or look for a pass,
        # but never fully deletes the instinct: floor the penalty so a
        # heavily-pressed box still produces shot attempts.
        pressure_penalty = max(0.60, 1.0 - (pressure * 0.5))
        role = holder.current_role or holder.position
        box_bias = 1.0
        if role in ("ST", "W", "AM"):
            box_bias = 1.25
        elif role in ("CM",):
            box_bias = 0.95
        elif role in ("CB", "FB", "DM"):
            box_bias = 0.70
        if counter:
            weights["shoot"] = 13.5 * _SHOOT_WEIGHT_SCALE * pressure_penalty \
            * FINAL_THIRD_SHOOT_SCALE * box_bias
        else:
            weights["shoot"] = ((13.5 + (holder.attr("finishing") - 60) / 100.0 * 2)                                * _SHOOT_WEIGHT_SCALE * pressure_penalty                                * FINAL_THIRD_SHOOT_SCALE * box_bias)
        if wif:
            weights["cross"] = ((3.3 if s["width"] >= 0.55 else 1.7)                                + (6.5 if s["style"] == "wing_play" else 0)) * _CROSS_WEIGHT_SCALE
        else:
            weights["through"] = (THROUGH_WEIGHT_ATT_BASE
                                  + s["risk"] * THROUGH_WEIGHT_ATT_RISK)
            if role in ("ST", "W", "AM"):
                weights["through"] *= 1.15
        weights["dribble"] = (2.0 + s["risk"] * 2) * DRIBBLE_APPETITE
        if role in ("ST", "W", "AM"):
            weights["dribble"] *= 1.10
    elif r == pitch.ROW_MID:
        if wif and s["width"] >= 0.55:
            weights["cross"] = 3.3 * _CROSS_WEIGHT_SCALE
        weights["through"] = (THROUGH_WEIGHT_MID_BASE
                               + s["risk"] * THROUGH_WEIGHT_MID_RISK
                               + s["passing_length"] * THROUGH_WEIGHT_MID_LENGTH)
        weights["dribble"] = (2.0 + s["risk"] * 1) * DRIBBLE_APPETITE
        weights["pass"] = 44.0
        # The middle third supplies the long-range half of the shot map, so
        # its shooting urge sets how much of the tail exists at all.  It was
        # 1.6 against a 38.0 pass weight -- roughly 6% of middle-third
        # possessions -- which left only 2.8% of all shots from beyond 32m
        # against a real-world ~15%, and starved the xG distribution of its
        # entire low-value tail.
        role = holder.current_role or holder.position
        shoot_w = (_SHOOT_WEIGHT_SCALE            * (2.2 + s["risk"] * 2.0 + s["passing_length"] * 0.8               + (holder.attr("long_shots") - 60) / 100.0 * 1.2)            * MID_LONG_SHOT_WEIGHT)
        if role in ("ST", "W", "AM"):
            shoot_w *= 0.75
        elif role in ("CB", "FB", "DM"):
            shoot_w *= 0.45
        weights["shoot"] = shoot_w
        if wif:
            weights["shoot"] *= 0.4
    else:
        weights["pass"] = 56.0
        weights["recycle"] = 3.0
        weights["dribble"] = 1.0 * DRIBBLE_APPETITE
        if s["passing_length"] >= 0.75:
            weights["pass_long"] = 5.0
        # A team chasing a game late will launch one from its own half, and
        # it is a small but real part of the long tail.  Gated on risk and
        # passing length so a patient side never does it, rather than
        # sprinkling screamer-longers through every defensive possession.
        # The weight is deliberately far below the pass weight: these land
        # at ~1-2% of all shots, which is where the defensive-third punt
        # profile in pitch.py expects them.
        if s["risk"] >= 0.70 or s["passing_length"] >= 0.80:
            weights["shoot"] = 1.2 * _SHOOT_WEIGHT_SCALE
    # Signature trait: a long-shot specialist with the ball has a
    # stronger urge to shoot from range (mid third especially, where
    # the alternate is a recycled pass).  Parity-neutral: both teams
    # field specialists in proportion to their attribute vectors.
    if holder is not None:
        from football_sim.players import traits as T
        if T.has(holder, "long_shot_specialist") and "shoot" in weights:
            row_boost = 2.0 if r == pitch.ROW_MID else 1.0
            weights["shoot"] += T.LONG_SHOT_SHOOT_WEIGHT * row_boost
    # --- Rhythm correction: Prevent "Cross-Spam" and "Instant Shots" ---
    # If the possession is too short, penalize terminal actions (shoot/cross).
    # This forces teams to build up play before launching high-risk attacks.
    if actions < 3:
        if "shoot" in weights: weights["shoot"] *= 0.55
        if "cross" in weights: weights["cross"] *= 0.55
        weights["recycle"] *= 1.4
        weights["pass"] *= 1.15
    # 2. Position-based multipliers
    pos_mults = POSITION_BEHAVIOR.get(holder.position, {})
    for action, mult in pos_mults.items():
        if action in weights:
            weights[action] *= mult
    # 3. Urgency and Mentality adjustments
    urgency = state.team_urgency(attacker)
    mentality = s.get("mentality", 0.5)
    # High urgency / Aggressive mentality -> More risk, fewer recycles
    if urgency > 0.7 or mentality > 0.7:
        if "shoot" in weights: weights["shoot"] *= 1.2
        if "through" in weights: weights["through"] *= 1.3
        if "cross" in weights: weights["cross"] *= 1.3
        weights["recycle"] *= 0.6
        weights["hold"] *= 0.5
    # Low urgency / Conservative mentality -> More safety
    elif urgency < 0.3 or mentality < 0.3:
        if "shoot" in weights: weights["shoot"] *= 0.7
        weights["recycle"] *= 1.5
        weights["hold"] *= 1.5
    # 3b. Score extremes: all-out siege vs time-wasting.  These are the
    # late-game *extremes* on top of the gradual urgency/morale drift
    # above, so a 0-3 mountain in the 88th attacks in a way a 1-goal
    # chase at 60' never does, and a 1-0 lead in the 90th parks the bus.
    mode, level = score_extremes(state, attacker)
    if mode == "siege" and level > 0.0:
        if "shoot" in weights: weights["shoot"] *= 1.0 + 1.1 * level
        if "through" in weights: weights["through"] *= 1.0 + 1.0 * level
        if "cross" in weights: weights["cross"] *= 1.0 + 0.8 * level
        if "dribble" in weights: weights["dribble"] *= 1.0 + 0.3 * level
        if "recycle" in weights: weights["recycle"] *= max(0.15, 1.0 - 0.8 * level)
        if "hold" in weights: weights["hold"] *= max(0.1, 1.0 - 0.85 * level)
    elif mode == "waste" and level > 0.0:
        if "shoot" in weights: weights["shoot"] *= max(0.1, 1.0 - 0.75 * level)
        if "through" in weights: weights["through"] *= max(0.2, 1.0 - 0.6 * level)
        if "cross" in weights: weights["cross"] *= max(0.25, 1.0 - 0.5 * level)
        if "recycle" in weights: weights["recycle"] *= 1.0 + 0.9 * level
        if "hold" in weights: weights["hold"] *= 1.0 + 1.0 * level
        if "pass" in weights: weights["pass"] *= 1.0 + 0.35 * level
    # tired players recycle more; urgent teams shoot more
    if holder.fatigue > 60:
        weights["dribble"] *= 0.5
    options = list(weights.keys())
    wts = [weights[o] for o in options]
    idx = rng.weighted(options, wts, f"action_att{attacker}")
    return options[idx] if options[idx] != "pass_long" else "pass"
def pick_shot_type(sim, attacker: int, zone: int, counter: bool,                   wide: bool) -> str:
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
    base = OFFSIDE_BASE + line * 0.020 + risk * 0.012
    if pitch.is_wide(zone):
        base *= 0.5
    return max(0.004, min(0.07, base))
def turnover_drift(sim, attacker: int, zone: int) -> float:
    """Small per-action probability of losing possession without drama.    Now escalated by tempo and risk, and suppressed by relative team quality.    """
    pressure = sim.pressure_on(attacker, zone)
    tech = sim.team(attacker).mean_ability() / 100.0
    tactic = sim.tactic(attacker)
    tempo = tactic.settings["tempo"]
    risk = tactic.settings["risk"]
    # Relative quality gap: How much better is the attacker than the defender?
    # A gap of 20+ points makes the team much more secure.  The defender's
    # ability is gap-compressed so an overmatched side isn't starved of the
    # ball (see MatchSim.compressed_defender_ability).
    defender_ability = sim.compressed_defender_ability(attacker) / 100.0
    quality_gap = tech - defender_ability
    p = TURNOVER_DRIFT_BASE - tech * 0.010 + pressure * TURNOVER_DRIFT_PRESSURE
    # Tempo/Risk penalty: high-speed games are messier.
    p += (tempo * TURNOVER_DRIFT_TEMPO) + (risk * TURNOVER_DRIFT_RISK)
    # Quality gap suppression: dominating teams don't 'drift' as much.
    p -= max(0.0, quality_gap * 0.10)
    # Short-handed drift: with fewer players on the pitch there are fewer
    # reliable outlets, so the ball is given away more often.  Directly
    # from on-pitch counts (red cards / subs set on_pitch), deterministic,
    # and zero at full complement.
    own_n = len(sim.team(attacker).on_pitch())
    opp_n = len(sim.team(1 - attacker).on_pitch())
    if opp_n > own_n:
        p += MAN_DOWN_DRIFT * (opp_n - own_n)
    if pitch.row(zone) == pitch.ROW_ATT:
        p += TURNOVER_DRIFT_FINAL_THIRD
    return max(0.008, min(0.28, p))
# ---------------------------------------------------------------------------
#  Crosses
# ---------------------------------------------------------------------------
def do_cross(sim, attacker: int, zone: int, holder: Player,             counter: bool, build: float = 1.0) -> dict:
    """Cross from a wide zone into the box.    ``build`` is the off-ball movement multiplier (neutral 1.0): a    possession that has stretched the defence gets a better header.    """
    from football_sim.simulation import set_pieces as sp
    state = sim.state
    rng = sim.rng
    deff = state.team(1 - attacker)
    att = state.team(attacker)
    crosser_q = weighted_attr(holder, ("crossing", "vision"))
    cross_penalty = sim.weather("cross_penalty")
    targets = [p for p in att.on_pitch() if p.current_role in ("ST", "AM", "W", "CM")]
    if not targets:
        targets = [p for p in att.on_pitch() if p.current_role != "GK"]
    target = max(targets, key=lambda p: weighted_attr(p, ("heading", "positioning", "aggression")))
    defender = sim.nearest_defender(1 - attacker, zone, holder) or \
        max([p for p in deff.on_pitch() if p.current_role != "GK"],            key=lambda p: weighted_attr(p, ("heading", "jumping")))
    keeper = deff.goalkeeper()
    att_win = weighted_attr(target, ("heading", "jumping", "positioning"))
    def_win = weighted_attr(defender, ("heading", "jumping", "marking"))
    keep_win = weighted_attr(keeper, ("gk_positioning", "gk_handling")) if keeper else 50
    # Chance a cross is turned into a shot attempt.  This was 0.40, and
    # because crosses were also being chosen as a terminal action almost as
    # often as shooting, 46% of every match's shots ended up being headers
    # off a cross -- roughly three times the real share.  Since cross
    # headers are close-range they also dragged total xG to 3.49 and goals
    # to 3.50, both above the calibration ceiling, and pinned the whole
    # shot map onto a single band.  Most real crosses are simply cleared,
    # claimed or headed wide of anyone on target; ~0.22 is the share that
    # actually produces an attempt.
    p_att = CROSS_ATTEMPT_BASE + (crosser_q - 60) / 100.0 * 0.25 + (att_win - def_win) / 100.0 * 0.2 - cross_penalty
    r = rng.rand()
    if r < p_att:
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,                        outcome="completed", secondary=target.name)
        # Completed cross should usually become an inside-box attempt.
        if rng.chance(0.65, "cross_to_shot"):
            from football_sim.teams.team_strength import strengths
            from football_sim.simulation.chance_creation import Chance
            finisher = _inside_box_finisher(sim, attacker, wide_prefer=True)
            def_q = strengths(state.team(1 - attacker))["defense"]
            quality = 0.30 + att_win / 220.0
            quality -= (def_q - att_win) * 0.0028
            quality = max(0.12, min(0.42, quality * max(0.85, build)))
            hd_d = pitch.sample_cross_distance(state.rng)
            hd_a = pitch.sample_geometry(zone, state.rng)[1]
            chance = Chance(taker=finisher, zone=pitch.zone(pitch.ROW_ATT, 1),
                            distance=hd_d, angle=hd_a, body_part="head",
                            shot_type="cross", assist_type="cross",
                            pressure=max(0.20, min(0.85, 0.35 + def_q / 220.0)),
                            defenders_close=2, off_balance=0.1,
                            chance_quality=quality, def_quality=def_q)
            chance.assist_player = holder.name
            return {"type": "chance", "chance": chance}
        # Completed but not finished: retain possession in box.
        return {"type": "advance", "zone": pitch.zone(pitch.ROW_ATT, pitch.col(zone))}
    p_claim = CROSS_GOAL_KICK_BASE + keep_win * CROSS_GOAL_KEEP_SCALE
    if r < p_att + p_claim:
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,                        outcome="claimed", secondary=keeper.name if keeper else None)
        return {"type": "goal_kick", "keeper": keeper}
    if r < p_att + p_claim + 0.15:        # the cross was under-hit or poorly placed, but the attacker recovers it
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,                        outcome="recovered")
        return {"type": "advance", "zone": zone}
    if rng.chance(min(1.0, CROSS_BLOCKED_CORNER_CHANCE * (
            shootmod.REAL_ROSTER_CORNER_MULT
            if getattr(state.team(attacker), "real_roster", False) else 1.0)),
            "cross_blocked_corner"):
        state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,                        outcome="cleared_corner")
        return {"type": "corner"}
    state.add_event("CROSS", team=attacker, player=holder.name, zone=zone,                    outcome="cleared")
    return {"type": "clearance"}
# ---------------------------------------------------------------------------
#  Dribbles & tackles
# ---------------------------------------------------------------------------
def do_dribble(sim, attacker: int, zone: int, holder: Player,               pressure: float) -> dict:
    state = sim.state
    rng = sim.rng
    defender = sim.nearest_defender(1 - attacker, zone, holder)
    if defender is None:
        return {"type": "advance", "zone": advance_zone(zone)}
    ctrl_penalty = sim.weather("control_penalty")
    p_beat = drib.beat_probability(holder, defender, pressure) - ctrl_penalty
    if rng.chance(p_beat, f"dribble_beat"):
        state.add_event("DRIBBLE", team=attacker, player=holder.name,                        secondary=defender.name, zone=zone, outcome="beat")
        holder.count("dribbles_success", 1)
        defender.count("dribbles_faced", 1)
        holder.take_fatigue(0.3)
        return {"type": "advance", "zone": advance_zone(zone)}
    # challenge outcome: clean tackle, or foul. The duel is logged once, then
    # re-labelled if the referee punishes the challenge, so the stats layer can
    # split clean tackles from fouls (a foul is not a possession win).
    duel_ev = state.add_event("DUEL", team=1 - attacker, player=defender.name,                              secondary=holder.name, zone=zone, outcome="tackle")
    if sim.referee():
        from football_sim.match.referee import (tackle_severity,
                                                FOUL_CALL_BASE,
                                                FOUL_CALL_SEVERITY_SCALE)
        from football_sim.players import traits as T
        sev = tackle_severity(rng, defender, sim.tactic(1 - attacker).settings["risk"])
        foul_bonus = sim.foul_boost(1 - attacker)
        if T.has(holder, "draws_fouls"):            # a slippery, low-centre-of-gravity carrier gets the niggly
            # stuff given his way more often than most.
            foul_bonus += T.DRAWS_FOULS_BONUS
        # Real-roster correction (see REAL_ROSTER_FOUL_MULT): the same
        # challenge is whistled a touch more often against a real-roster
        # side.  ``tackle_bonus`` adds straight to the call probability, so
        # express the lift against the base+severity term the referee uses.
        if getattr(state.team(1 - attacker), "real_roster", False):
            foul_bonus += (REAL_ROSTER_FOUL_MULT - 1.0) * (
                FOUL_CALL_BASE + sev * FOUL_CALL_SEVERITY_SCALE)
        if sim.referee().foul_call(rng, sev, pitch.is_attacking_third(zone),                                   team_fouls=state.fouls[1 - attacker],                                   tackle_bonus=foul_bonus,                                   minute=state.clock.minute,                                   fouling_team_is_home=(1 - attacker) == 0):
            duel_ev.outcome = "foul"
            _maybe_injury(state, holder, "tackle")
            return {"type": "foul", "severity": sev, "defender": defender,                    "victim": holder,                    "offender": foul_offender(state, 1 - attacker, zone,                                              defender), "zone": zone}
        if rng.chance(drib.tackle_probability(defender, holder, sim.tactic(1 - attacker).settings["risk"]),                      "tackle_won"):
            defender.count("tackles", 1)
            _maybe_injury(state, holder, "tackle")
            return {"type": "tackle"}
        # The defender went in but did not win the ball cleanly.  The carrier
        # stays on his feet and it squirts loose -- the same situation
        # LOOSE_BALL_RETAIN already models for a misplaced pass.  Returning
        # "tackle" here threw the roll away and lost the ball on every
        # non-foul dribble regardless of the matchup.
        return {"type": "loose", "defender": defender}
    return {"type": "tackle"}
def advance_zone(zone: int) -> int:
    r = min(pitch.ROW_ATT, pitch.row(zone) + 1)
    c = pitch.col(zone)
    return pitch.zone(r, c)
def foul_offender(state, team_idx: int, zone: int, nearest) -> Optional[Player]:
    """Nearest defender usually pulls the trigger, but fouls spread across    the backline so bookings don't pile onto a single player."""
    if nearest is None:
        return None
    if state.rng.chance(0.62, "offender_nearest"):
        return nearest
    pool = [p for p in state.team(team_idx).on_pitch()            if p.current_role != "GK"]
    if not pool:
        return nearest
    return state.rng.choice(pool)
# ---------------------------------------------------------------------------
#  Through balls
# ---------------------------------------------------------------------------
def do_through_ball(sim, attacker: int, zone: int, holder: Player,                    pressure: float) -> dict:
    state = sim.state
    rng = sim.rng
    defender = sim.nearest_defender(1 - attacker, zone, holder)
    vis = holder.effective_attr("vision")
    line = sim.tactic(1 - attacker).settings["defensive_line"]
    long_penalty = sim.weather("longball_penalty")
    p_succ = 0.50 + (vis - 60) / 100.0 * 0.3 - pressure * 0.2 - line * 0.1 - long_penalty
    p_succ = max(0.05, min(0.85, p_succ))
    if rng.chance(p_succ, "through_ball"):
        state.add_event("THROUGH_BALL", team=attacker, player=holder.name,                        secondary=(target_receiver(sim, attacker,                                                   pitch.zone(pitch.ROW_ATT, pitch.col(zone)))),                        zone=zone, outcome="defence_split")
        holder.take_fatigue(0.2)
        return {"type": "success", "zone": pitch.zone(pitch.ROW_ATT, pitch.col(zone))}
    # offside, foul, or intercepted
    if (state.offsides[attacker] < MAX_OFFSIDES_PER_TEAM            and rng.chance(0.03 + line * 0.035, "through_offside")):
        return {"type": "offside"}
    _fm = (REAL_ROSTER_FOUL_MULT
           if getattr(state.team(1 - attacker), "real_roster", False) else 1.0)
    if defender and rng.chance(0.10 * _fm, "through_foul") \
            and state.fouls[1 - attacker] < 26:
        from football_sim.match.referee import tackle_severity
        sev = tackle_severity(rng, defender, 0.6)
        return {"type": "foul", "severity": sev, "defender": defender,                "offender": foul_offender(state, 1 - attacker, zone,                                          defender), "zone": zone}
    if defender:
        defender.count("interceptions", 1)
        state.add_event("INTERCEPTION", team=1 - attacker, player=defender.name,                        secondary=holder.name, zone=zone, note="through_ball")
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
def _maybe_injury(state: MatchState, player: Optional[Player],                  activity: str) -> None:
    """Roll an injury on ``player`` from contact/sprinting; apply severity."""
    if player is None:
        return
    from football_sim.match import injuries as inj
    info = inj.roll_injury(state, player, activity, state.clock.minute)
    if info:
        inj.apply_injury(state, player, info)
def foul_terminal(state: MatchState, attacker: int, zone: int, d: dict) -> str:
    """Resolve a foul: card, penalty, or free kick; returns terminal or    'continue' (advantage played / nothing)."""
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
    state.add_event("FOUL", team=offender_team, player=offender_name, zone=zone,                    note=f"severity {severity:.0%}")
    if in_box:        # a draw-foul artist bundled over in the area wins the
        # tight, nerfed-whistle calls that a plain foul passes up.
        from football_sim.players import traits as T
        victim = d.get("victim")
        draws_fouls_bonus = T.DRAWS_FOULS_BOX_BONUS \
            if victim is not None and T.has(victim, "draws_fouls") else 0.0
        if rng.chance((BOX_FOUL_BASE + state.referee.penalty_tendency * BOX_FOUL_TENDENCY                      + draws_fouls_bonus                      + (state.referee.home_lean - 0.5) * 0.08) * BOX_FOUL_PENALTY_MULT,                      "penalty_award"):
            state.add_event("PENALTY_AWARD", team=attacker, player=offender_name,                            zone=zone, note="foul in box")
            # a box foul can still pick up a knock
            _maybe_injury(state, d.get("defender"), "tackle")
            return "penalty"
        # Non-penalty box fouls are still dead-ball restarts.
        return "free_kick"
    # sanction decision — the same challenge is a card more often after
    # the 70th (late-game stakes), and marginally more often when the
    # offender is the away side.
    card = ref.sanction(rng, severity,                        deliberate=state.context.importance > 0.6,                        desperation=desperation,                        booked=offender is not None                        and offender.yellow_cards >= 1,                        minute=state.clock.minute,                        offender_is_home=offender_team == 0,                        card_scale=REAL_ROSTER_CARD_MULT                        if offender is not None                        and getattr(offender, "real_roster", False) else 1.0)
    note = "serious foul"
    if card == "yellow" and offender is not None and offender.yellow_cards >= 1:
        # A second caution *is* a dismissal.  The old code kept a booked
        # player on the pitch after a second yellow (the "persistent
        # infringement" path) and, once his counter reached 2, made his
        # next caution an automatic red.  That left ~0.6 players a match
        # on the pitch with two yellows -- impossible -- and was the
        # single largest source of the 0.34 reds/match tail: 6.3 fouls a
        # match were committed by already-booked players.  How often a
        # booked player is cautioned again *at all* is now governed by
        # BOOKED_SECOND_YELLOW_SCALE in match/referee.py; once the
        # referee does reach for the card, it has to be the red.
        card = "red"
        note = "second yellow"
    if card == "yellow":
        if offender is not None:
            offender.yellow_cards += 1
        state.yellows[offender_team] += 1
        state.add_event("YELLOW", team=offender_team,                        player=offender_name, note="foul")
        state.register_stoppage("card", 0.35)
    elif card == "red":
        state.reds[offender_team] += 1
        if offender is not None:
            offender.red_card = True
            offender.on_pitch = False
        state.add_event("RED", team=offender_team,                        player=offender_name, note=note)
        state.register_stoppage("card", 0.5)
    return "free_kick"