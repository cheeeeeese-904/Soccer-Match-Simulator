"""Chance creation (section 12 of the blueprint).

Creating a chance and taking a shot are separate ideas.  A brilliant move
can fail before a shot; a scrappy half-chance can still be rifled in.
This module decides *whether* the attacking team generated a real chance
and with what quality.

Realism improvements vs the base loop:

* **Higher base conversion curve.**  Real match data has a fatter goal
  tail than the original 0.42 positional / 0.18 long_shot / 0.62
  counter bases produce — the league-average goals-per-game was sitting
  at ~2.0 when real leagues cluster around 2.5–2.7.  The
  :data:`POSITIONAL_BASE` and :data:`COUNTER_BASE` constants are the
  single knob to lift the curve; the rest of the module is unchanged.

* **Long-shot distance penalty extended.**  A straight-on 30-yard
  effort is harder than a 25-yard angled one; the
  :func:`_long_shot_penalty` helper now rates up to 30m so very long
  efforts cap at the bottom of the conversion band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from football_sim.players.player import Player
from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch
from football_sim.teams.team_strength import strengths


# Relative quality spread (attacker positioning/finishing minus opposing
# defence strength, per point).  Zero when the teams are evenly matched,
# so the calibration gates hold; a 20-point gap swings chance quality by
# ~0.06-0.07 and xG by a similar fraction.  This makes real mismatches
# (top side vs minnow) compress into one-sided chances while leaving
# balanced games untouched.
DEFENSE_QUALITY_CHANCE_FACTOR = 0.0030
DEFENSE_QUALITY_XG_FACTOR = 0.0022
DEFENSE_QUALITY_OFFTARGET_FACTOR = 0.0010


# Base chance_quality for a neutral in-box positional chance.  Real
# shot data: 6-yard headers convert at ~35–40%, 10-yard foot shots
# around 15–20%.  Lifting this from 0.42 to 0.50 nudges the
# league-average goals-per-game from ~2.0 to ~2.5–2.7.  Raised again to
# 0.545 once selection was pulled back onto the box (see
# FINAL_THIRD_DIST_SLOPE): the box is now where the shots come from, so
# its quality sets the volume directly, and the extra sliver only
# restores the shot count the old long-shot bias used to supply.
POSITIONAL_BASE = 0.545

# Base chance_quality for a clean counter / 1v1 with the keeper.  Real
# data: ~30–35% conversion on a clean run on goal.  Lifting from
# 0.62 to 0.68 makes the fattest part of the goal tail fatter
# (counter goals) without breaking the open-play base.
COUNTER_BASE = 0.68

# Base chance_quality for a long-range attempt.
#
# NOTE: ``chance_quality`` gates whether a shot is *pulled off*, it is not
# a conversion probability -- xG is derived separately from the shot
# geometry in ``xg.compute_xg``.  This constant was originally 0.18,
# chosen by analogy with real long-shot *conversion* (~2-3%), which is the
# wrong quantity for its role here: it is then multiplied down further by
# :func:`_long_shot_penalty` (~0.76 at 26m) and by the pressure/defender
# deductions, so a 26m attempt landed below the 0.05 quality floor and
# could never be selected.  Out-of-box shots were arithmetically
# impossible, the median shot sat at 14m and 93% of shots came from inside
# the box.  Set as a *selection* rate instead: graded down by distance and
# angle, this puts roughly a quarter of all shots beyond 18m, which is
# where real leagues sit.
LONG_SHOT_BASE = 0.40

# Distance slope for the pressure/defender damping (see ``ctx`` below) inside
# the *final third*.  The generic value is -0.65: a long effort keeps more of
# its quality than a box look (ctx falls with distance, so the deduction
# shrinks).  Harmless out of the box, but in the final third it inverted the
# shot map: chances there are drawn from a box-heavy distance profile (mean
# ~15m) yet the shots actually taken averaged ~25m, because the damped
# deduction left edge-of-box looks with *more* quality than genuine box looks
# -- so selection skimmed the long chances and ~55% of shots came from beyond
# 22m.  Setting this positive re-imposes the real gradient (farther = worse)
# so selection favours the box, which drops the range share to a real ~33%
# while leaving total volume intact (it is paired with POSITIONAL_BASE and
# possession.FINAL_THIRD_SHOOT_SCALE, which supply the box volume in its
# place).  -0.65 reproduces the legacy behaviour exactly.
#
# A clearly positive value over-corrected: shots piled into the box
# (~61% inside 16.5m, only ~3% beyond 32m), lifting xG/shot to ~0.138
# (real football is ~0.10-0.12) and, with it, the goal rate -- parity
# matches ran ~2.8 and elite matchups blew past 3.4 with a fifth of them
# producing 5+ goals.  A small *negative* value leaves just enough of the
# damped deduction in place to keep a realistic spread of range efforts:
# ~51% inside 16.5m, ~28% from 23m+, ~8% from 32m+, xG/shot ~0.119, which
# pulls parity scoring back onto the 2.5 target and cuts the elite tail.
FINAL_THIRD_DIST_SLOPE = -0.12

# How much an elite back line suppresses *whether* the shot is taken at
# all, not just how it converts.  build_chance deliberately left defence
# out of the take-gate ("defence should sap conversion, not the
# shot-with volume"), which is right for ordinary tiers but makes volume
# climb with quality: better attackers keep adding attempts while elite
# defenders only cut the conversion, so elite-vs-elite fixtures ran to
# 30-36 shots and 4.5+ xG.  A real elite defence makes the striker
# hesitate on the half-chance.  The ramp starts above the value a 0.70
# side actually produces (def_q ~77), so parity fixtures -- and with them
# the calibration and draw-rate gates -- are bit-for-bit unchanged; only
# elite defences (and underdogs attacking one) feel it.
DEF_Q_TAKE_START = 78.0
DEF_Q_TAKE_FULL = 90.0
DEF_Q_TAKE_MAX = 0.04


@dataclass
class Chance:
    taker: Optional[Player] = None
    zone: int = pitch.zone(pitch.ROW_MID, 1)
    distance: float = 18.0
    angle: float = 8.0
    body_part: str = "foot"
    shot_type: str = "positional"     # positional/counter/through_ball/cross/
                                      # individual/long_shot/set_piece/penalty
    assist_type: str = "none"
    pressure: float = 0.3             # 0..1
    defenders_close: int = 0
    off_balance: float = 0.0          # 0..1 (worse when >=)
    chance_quality: float = 0.5       # 0..1 likelihood a proper shot is produced
    def_quality: float = 60.0         # opposing defence strength (0..100)

    def describe(self) -> str:
        return (f"{self.shot_type}/{self.assist_type} "
                f"d={self.distance:.0f}m a={self.angle:.0f}° "
                f"press={self.pressure:.0%}")


def _long_shot_penalty(d: float, a: float) -> float:
    """Multiplier (0..1) on chance_quality for a long-range attempt.

    Real shot data: a straight 30-yard attempt converts around 2% of
    the time; a 6-yard header around 40%.  We approximate this with a
    distance- and angle-based penalty.

    The old version floored this at 0.20 and combined that with
    ``LONG_SHOT_BASE`` (0.18) and a 0.15 selection threshold, which meant a
    25m attempt scored ``0.18 * 0.20 = 0.036`` -- arithmetically
    impossible to be selected.  Out-of-box attempts were therefore never
    taken at all, the median shot sat at 14m, and 93% of shots came from
    inside the box.  The decline is now gradual and its floor is high
    enough that a 25m effort lands near the threshold and is taken on
    merit, while a 42m hoof does not.

    Angle now *rewards* the straight-on screamer and penalises acute
    efforts, matching how players actually shoot: a defender's-team shouts
    for a shot when it is central, not from a tight angle.
    """
    # 1.0 at ~20m, decaying to ~0.12 by the halfway line.
    dist_mult = max(0.0, min(1.0, (45.0 - d) / 25.0))
    # central (0 deg) full value, ~0.67 by 26 deg.
    angle_mult = 0.62 + 0.38 * (1.0 - min(1.0, a / 30.0))
    return max(0.25, dist_mult * angle_mult)


def _central_wide_modulation(zone: int) -> float:
    """Small bump for central box chances (col 1) over wide ones."""
    if not pitch.is_attacking_third(zone):
        return 0.0
    if pitch.col(zone) == 1:
        return 0.06
    return 0.0


def _is_set_piece(shot_type: str) -> bool:
    return shot_type in ("set_piece", "corner_header", "free_kick_direct")


def base_chance_quality_zone(zone: int, shot_type: str) -> float:
    r = pitch.row(zone)
    if shot_type == "counter":
        return COUNTER_BASE
    if shot_type == "long_shot":
        return LONG_SHOT_BASE
    if r == pitch.ROW_ATT:
        return POSITIONAL_BASE + (1 if pitch.col(zone) == 1 else 0.6) * 0.12
    return 0.10  # hopeless angles are basically recycles


def build_chance(state: MatchState, team_idx: int, att_team, zone: int,
                 shot_type: str, assist_type: str, taker: Player,
                 pressure: float, defenders_close: int,
                 counter: bool = False,
                 build_multiplier: float = 1.0) -> Chance:
    """Build a Chance.  ``build_multiplier`` is the off-ball movement
    factor (see possession.SPACE_*): a possession whose runners have
    pulled the defence out of shape produces a higher-quality look than
    one that recycled its way into the same zone.  1.0 = neutral."""
    d, a = pitch.sample_geometry(zone, state.rng)
    body = "head" if shot_type == "cross" and pitch.col(zone) != 1 else "foot"

    off = 0.0
    if shot_type == "counter":
        off = max(0.0, pressure - 0.5) * 0.3

    # Opposing defensive strength goes onto the Chance so the xG and
    # accuracy engines can degrade attempts vs an elite back line.  The
    # chance *quality* gate (does a shot get taken at all) is left alone
    # here: defence should sap conversion, not the shot-with volume.
    def_q = strengths(state.other(att_team))["defense"]

    q = base_chance_quality_zone(zone, shot_type)
    q += (taker.attr("positioning") - 60) / 100.0 * 0.20
    # Pressure and a nearby defender suppress *whether a player shoots* far
    # less from range than in the box: a 25m effort under pressure is still
    # taken.  Both deductions are therefore damped with distance.  This also
    # stops the compounding from pushing every out-of-box attempt through
    # the 0.05 quality floor.
    #
    # Inside the final third the damping is wrong (see
    # FINAL_THIRD_DIST_SLOPE): chances are drawn box-heavy but the damped
    # deductions made long looks *higher* quality than box ones, so selection
    # skimmed them.  There the slope is flipped into a genuine distance
    # penalty so the taken shots mirror the box-heavy profile that created
    # them.
    if pitch.row(zone) == pitch.ROW_ATT:
        ctx = max(0.35, 1.0 + max(0.0, (d - 16.0) / 20.0) * FINAL_THIRD_DIST_SLOPE)
    else:
        ctx = max(0.35, 1.0 - max(0.0, (d - 16.0) / 20.0) * 0.65)
    q -= pressure * 0.25 * ctx
    q -= min(defenders_close, 4) * 0.05 * ctx
    # Off-ball movement: created space multiplies the underlying quality
    # before the long-shot penalty, so a team that has genuinely carved
    # danger finishes the chance off; a possession that never got out of
    # the recycle lane gets the bare base.
    q *= build_multiplier
    q *= (1 - off * 0.6)

    # Long-shot penalty: outside the box, distance and angle matter
    # a lot; otherwise we leave the chance alone.
    if shot_type == "long_shot" or (d > 18.0 and pitch.row(zone) != pitch.ROW_ATT):
        q *= _long_shot_penalty(d, a)

    # Central-vs-wide modulation in the box.
    q += _central_wide_modulation(zone)

    # Fresh-legs edge for a substitute in his first minutes on the pitch
    # (see substitutions.sub_impact_quality).  Bench depth shows up as a
    # bigger, longer-lasting lift; a weaker replacement gets nothing.
    from football_sim.match.substitutions import sub_impact_quality
    q += sub_impact_quality(state, taker)

    # Short-handed attack: fewer runners means the remaining attackers
    # are marked more tightly, so chances off a reduced team's moves are
    # less clean.  Directly from on-pitch counts, zero at 11v11.
    own_n = len(att_team.on_pitch())
    opp_n = len(state.other(att_team).on_pitch())
    if opp_n > own_n:
        q -= 0.10 * (opp_n - own_n)

    # Elite back line: hesitation on the half-chance.  Runs before the
    # floor clamp so a suppressed marginal attempt falls below the
    # attempt threshold instead of being clamped back up.
    if def_q > DEF_Q_TAKE_START:
        ramp = (def_q - DEF_Q_TAKE_START) / (DEF_Q_TAKE_FULL - DEF_Q_TAKE_START)
        q -= min(1.0, ramp) * DEF_Q_TAKE_MAX

    # The floor is deliberately well below the out-of-box selection
    # threshold: at 0.05 it sat exactly on it, so every long-range attempt
    # was either selected or discarded wholesale and the 25m+ tail of the
    # shot map was empty.  A low floor lets the distance/angle penalty
    # actually grade out-of-box attempts.
    q = max(0.02, min(0.98, q))

    return Chance(taker=taker, zone=zone, distance=d, angle=a,
                  body_part=body, shot_type=shot_type, assist_type=assist_type,
                  pressure=pressure, defenders_close=defenders_close,
                  off_balance=off, chance_quality=q, def_quality=def_q)


# Attempt threshold for an ordinary open-play chance.  Left at the
# original 0.38 on purpose: dropping it to 0.32 does raise volume toward
# the real ~25 shots, but it admits *high-quality* chances as well as
# marginal ones, and goals run away (2.3 -> 3.7) with no safe way back -
# clamping the conversion factor to re-absorb them leaves realised goals
# sitting ~30% under xG, which is its own realism failure.  Extra shot
# volume has to come from a marginal-shot mechanism (blocked scrambles,
# weak long efforts), not from this bar.
SHOT_ATTEMPT_THRESHOLD = 0.44

# Real-roster sides generate more marginal chances than the synthetic
# generator the engine is calibrated on (see xg.REAL_ROSTER_XG_FACTOR for
# the full explanation).  A lift of the attempt bar for real-roster
# takers trims that extra shot *volume* -- the attempts removed are the
# marginal ones, so xG/shot holds.
#
# Re-tuned against the real-reference bands on the full national
# benchmark (n=150, seed 2026, all-vs-all pairs).  The previous 1.03 had
# drifted out of band as the rest of the engine grew more shot-happy:
# 29.0 shots, 3.0 goals, 17% draws and 6% 0-0 games, so matches were
# too open and too few finished level.  Sweep of the knob:
#
#   1.03 -> 29.0 shots, 3.0 goals, 17.3% draws, 6.0% 0-0
#   1.06 -> 26.0 shots, 3.0 goals, 20.0% draws, 6.0% 0-0
#   1.09 -> 23.0 shots, 2.5 goals, 26.7% draws, 13.3% 0-0  <- chosen
#   1.12 -> 21.4 shots, 2.3 goals, 27.3% draws, 15.3% 0-0
#   1.15 -> 18.9 shots, 2.1 goals (shots below band)
#
# 1.09 puts every real-reference band in range at once (shots 20-29,
# goals 2.3-3.2, draws 22-31, 0-0 6-15, corners 8-14, SOT 7-10.8, xG
# 2.2-3.3).  Synthetic takers (``real_roster`` False) are untouched, so
# the calibration and regression suites keep their exact numbers.
REAL_ROSTER_ATTEMPT_MULT = 1.09


def chance_goes_to_shot(state: MatchState, chance: Chance,
                        damp: float = 0.0, desperation: float = 0.0,
                        rng=None) -> bool:
    """Convert a created chance into an actual shot attempt (timing +
    decision). Compose with ``taker`` composure/decisions vs pressure.

    ``damp`` is the favourite-shot-selectivity factor (0..1): for a
    dominant side in a one-sided game, that fraction of would-be shots
    is passed up (the chance fizzles and play is recycled), which keeps
    the *decision* smooth and unbiased instead of raising a hard quality
    cliff.  Zero damping draws no randomness, so parity fixtures are
    bit-for-bit identical.

    ``desperation`` is the underdog counterweight (0..1): an overrun
    side that finally breaks into a chance lets fly instead of passing
    it back into the siege, so it still registers real shot volume in a
    hammering.  It only lowers the threshold for *attempting* — the
    chance itself keeps its low quality.  Zero at parity.
    """
    p = chance.chance_quality
    if chance.taker is not None:
        dec = chance.taker.effective_attr("decisions")
        comp = chance.taker.effective_attr("composure")
        p += (dec - 60) / 100.0 * 0.12 + (comp - 60) / 100.0 * 0.08
    # Signature trait: a big-game player keeps his head in big matches
    # (importance >= 0.75 — cups, high-stakes fixtures), pulling the
    # trigger on the half-chance a lesser player would pass back.
    if chance.taker is not None:
        from football_sim.players import traits as T
        imp = getattr(state, "context", None)
        importance = imp.importance if imp is not None else 0.0
        if importance >= 0.75 and T.has(chance.taker, "big_game_player"):
            p += T.BIG_GAME_DECISION_BONUS
    p -= chance.pressure * 0.15
    if chance.shot_type == "long_shot":
        # Players let fly from range far more readily than a 0.15 "quality"
        # bar suggests -- roughly a quarter of real shots are taken from
        # outside the box.  The distance/angle penalty in
        # ``_long_shot_penalty`` is what grades *how good* the attempt is;
        # this threshold only decides whether it is pulled off at all, so
        # it sits low and the penalty does the selecting.
        threshold = 0.050
    elif chance.shot_type == "counter":
        threshold = 0.45   # defenders recover: counters fizzle more often than not
    else:
        threshold = SHOT_ATTEMPT_THRESHOLD
    # Real-roster correction (see REAL_ROSTER_ATTEMPT_MULT): lift the bar
    # for named real-roster takers only; synthetic players unchanged.
    if chance.taker is not None and getattr(chance.taker, "real_roster", False):
        threshold *= REAL_ROSTER_ATTEMPT_MULT
    if desperation > 0.0:
        # a desperate side shoots on sight: drop the attempt threshold.
        threshold -= desperation * threshold
    # Late close-game urgency: only in stoppage of a one-goal 2nd half,
    # allow a small extra willingness. Keep it mild to avoid inflating totals.
    minute = state.clock.minute
    if minute >= 90.0 and state.clock.phase == "2H" and abs(state.score[0] - state.score[1]) <= 1:
        threshold *= 0.95
    if not (max(0.02, min(0.98, p)) >= threshold):
        return False
    if damp > 0.0 and rng is not None:
        # Selective, not blind: a dominant side still pulls the trigger,
        # just less often, so shot *volume* falls smoothly with the gap
        # while shot quality (and therefore SOT% and xG/shot) holds up.
        return not rng.chance(damp, "vol_damp")
    return True
