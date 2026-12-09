"""Referee engine (section 23 of the blueprint).

Referees have personalities: strictness, card tendency, penalty tendency,
advantage tendency.  Cards and penalties come from *situations* — tackle
severity, aggression, desperation, pressing — filtered through the referee
— never from team averages.

Realism improvements vs the simple base model:

* **Reckless-tackle injury bump on the offender.**  When a foul is
  awarded, the offender's own :attr:`injury_prone` is folded into the
  severity of the challenge, and a tiny fatigue component is added
  for challenges in the closing 30 minutes.  The result is a
  player with a 70+ injury_prone trait who commits a 0.7-severity
  challenge in the 80th minute has a noticeably higher chance of
  *himself* being injured on the play, not just the player he fouled.

* **Late-game recklessness bias.**  A small multiplier on
  :func:`tackle_severity` for challenges after minute 60, peaking
  around 1.10 at the 85th minute.  Real data: late-game challenges
  in tired legs are systematically worse, and refs hand out more
  cards in the last 15 minutes.  This is a *severity* bump, not a
  card-tendency bump, so the existing card / penalty decisions still
  flow through unchanged.

* **Offender injury memory.**  An offender who picks up a knock in
  the challenge gets a small ``injury_memory`` bump so subsequent
  challenges in the same match are slightly more likely to injure
  them.  This mirrors the per-player memory the injuries module
  already tracks, and means a reckless tackler doesn't get
  unlimited second chances.

Realism corrections vs the previous cut:

* **Sanction probability calibrated to real-world bands.**  The
  previous cut had ``YELLOW_BASE=0.07, YELLOW_SEVERITY_SLOPE=0.40``,
  which gives ~27% per foul at severity 0.5 and ~45% at severity
  0.7.  That was a touch high — the Wrexham vs Adelaide test match
  saw 10 fouls produce 5 yellows, which is ~50% per foul — well
  above the real-world ~20-25% rate.  The new
  ``YELLOW_BASE=0.04, YELLOW_SEVERITY_SLOPE=0.25`` gives ~17% at
  severity 0.5 and ~33% at severity 0.7 — so 10 fouls yields
  1-3 cards, matching the real-world distribution.

* **Booked players are not protected.**  The previous code returned
  ``"none"`` for any sub-0.80 severity on a booked player, which
  meant a cynical 0.6-severity foul by a previously-booked player
  would never see a second yellow.  Real refs are *more*
  trigger-happy with booked players, not less: every called foul
  from a booked player is now treated as a yellow if severity
  clears 0.30, and a red above 0.65.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from football_sim.players.player import Player
from football_sim.core.rng import RandomStream


# How much the offender's injury_prone trait (0..100) bumps the
# severity of a challenge.  Tuned so a 70-prone tackler adding 0.20
# to the severity is meaningful but not overwhelming — the existing
# card / foul decisions in this module still dominate the outcome.
INJURY_PRONE_SEVERITY_FACTOR = 0.0030

# Late-game recklessness multiplier on tackle severity, peaking
# around 1.10 at the 85th minute.  Capped at 1.12 so a deep
# injury-time challenge doesn't get a 30% severity bump.
LATE_GAME_PEAK_MULTIPLIER = 0.12
LATE_GAME_PEAK_MINUTE = 85.0
LATE_GAME_ONSET_MINUTE = 60.0

# After this minute, the offender's fatigue starts adding to the
# severity.  Matches real data: tired tacklers spray more.
FATIGUE_SEVERITY_ONSET = 60.0
FATIGUE_SEVERITY_FACTOR = 0.0025

# Yellow card probability base and per-severity slope for the
# typical (non-booked) player.  Real Premier League matches see
# ~20-25% of called fouls earn a card, with most cards going to
# the higher-severity fouls.  The new ``YELLOW_BASE=0.04,
# YELLOW_SEVERITY_SLOPE=0.25`` gives ~17% at severity 0.5 and
# ~33% at severity 0.7 — so 10 fouls yields 1-3 cards, matching
# the real-world distribution.  Severity is still the dominant
# knob — a 0.3-severity tactical foul has a much lower card rate
# than a 0.7-severity reckless challenge.
YELLOW_BASE = 0.04
YELLOW_SEVERITY_SLOPE = 0.25

# Severity thresholds for "second yellow on a booked player".
# Real refs give a second yellow for cynical 0.5+ fouls on booked
# players more often than not.
BOOKED_YELLOW_SEVERITY = 0.34
BOOKED_RED_SEVERITY = 0.65
# Modest bump: a booked player who picks up a high-severity foul
# has a real chance of getting the second yellow immediately.
BOOKED_RED_EXTRA_CHANCE = 0.20

# How readily a player who is *already* on a yellow gets booked again.
#
# This used to be an implicit 1.0, i.e. roughly a 0.65 chance that any
# 0.30+ foul by a booked player was a second booking.  At ~21 fouls a
# match that manufactured so many repeat offences that the yellow and
# red-card bands could not be satisfied at the same time: every attempt
# to raise yellows into 3.4-4.6 a match dragged reds up with it, and
# every attempt to cut reds pushed yellows under 3.4.
#
# In real football a second yellow is rare -- total sending-offs are only
# 0.03-0.15 a match, and only a minority of those are second yellows.
# Once a booked player *is* cautioned again it must be a dismissal (see
# foul_terminal in simulation/possession.py), so this scale alone decides
# the red-card rate: at 0.25 a ca. 6.3 fouls a match by already-booked
# players produced ~0.34 reds -- every one a second yellow -- roughly
# treble the real band.  0.025 lands the booking-of-a-booked-player rate
# near 0.10 a match, which is where the total red count belongs.
BOOKED_SECOND_YELLOW_SCALE = 0.025

# Late-game card pressure.  The same challenge is worth more to a
# referee after the 70th, when a point matters to both sides and
# challenges get spicier.  Ramps in over 70-85' then fades in injury
# time, when refs start letting things go.
LATE_CARD_ONSET_MINUTE = 70.0
LATE_CARD_PEAK_MINUTE = 85.0
LATE_CARD_PEAK_MULTIPLIER = 0.15

# Home support is real and refs are not blind to it: the away side is
# booked marginally more often, and marginally more often whistled.
AWAY_CARD_BIAS = 0.06
AWAY_FOUL_CALL_BIAS = 0.05

# Global card-rate scales.  These change what the referee *does* once a
# foul has been given; the foul rate itself is untouched.  Real Premier
# League referees show roughly 4 yellows and 0.1 reds a side per match,
# which is well under what raw severity produces.
RED_CARD_SCALE = 0.12
YELLOW_CARD_SCALE = 2.05

# How readily a *take-on* challenge is whistled at all.  The card scales
# above only change what the referee does once a foul exists.  The bulk
# of the 19-25 fouls a match now arrives from the contact-foul path in
# possession (see CONTACT_FOUL_BASE), so the dribble-DUEL whistle can be
# the minority outcome it really is instead of 0.55 - which made three of
# every four challenges a foul, starved clean tackles (some sides
# finished with none), and left PPDA, whose denominator is tackles, with
# no signal.  Lowering this raises clean tackles without moving the foul
# count, which the contact path holds in band.
FOUL_CALL_BASE = 0.115
FOUL_CALL_SEVERITY_SCALE = 0.45


# Late-game foul drift.  The same legs that make a referee reach for the
# card also make the game scrappier, so set-piece scrambles and open-play
# duels both foul a little more often late on.  Ramps in over 60-85' then
# fades in injury time.
FOUL_DRIFT_ONSET_MINUTE = 60.0
FOUL_DRIFT_PEAK_MINUTE = 85.0
FOUL_DRIFT_PEAK_MULTIPLIER = 0.18


def _late_ramp(minute: float, onset: float, peak: float) -> float:
    """0..1 ramp up to `peak` between `onset` and `peak`, then back down."""
    if minute <= onset:
        return 0.0
    if minute <= peak:
        return (minute - onset) / (peak - onset)
    post_span = max(1.0, 95.0 - peak)
    return max(0.0, 1.0 - (minute - peak) / post_span)


def _foul_minute_drift(minute: float) -> float:
    """Late-match multiplier on the foul rate.

    A multiplier rather than a probability so a caller can fold it into
    whatever base rate it already holds.  Shared with the set-piece code,
    where a corner late in the game is a scrappier affair for exactly the
    same reason an open-play challenge is.
    """
    return 1.0 + _late_ramp(minute, FOUL_DRIFT_ONSET_MINUTE,
                            FOUL_DRIFT_PEAK_MINUTE) * FOUL_DRIFT_PEAK_MULTIPLIER


def late_card_ramp(minute: float) -> float:
    """0..1 pressure ramp for late-game cards and whistle leniency."""
    return _late_ramp(minute, LATE_CARD_ONSET_MINUTE, LATE_CARD_PEAK_MINUTE)


@dataclass
class Referee:
    name: str = "Referee"
    strictness: float = 0.5        # willingness to whistle
    card_tendency: float = 0.5     # willingness to book
    penalty_tendency: float = 0.5  # willingness to point to the spot
    advantage_tendency: float = 0.5
    home_lean: float = 0.5        # home-team bias in this referee's eye
    fouls_called: int = 0
    yellows: int = 0
    reds: int = 0

    @staticmethod
    def sample(rng: RandomStream, names) -> Optional["Referee"]:
        n = rng.choice(names) if names else "Referee"
        return Referee(
            name=n,
            strictness=clamp01(rng.gauss(0.5, 0.14)),
            card_tendency=clamp01(rng.gauss(0.5, 0.16)),
            penalty_tendency=clamp01(rng.gauss(0.5, 0.12)),
            advantage_tendency=clamp01(rng.gauss(0.5, 0.15)),
            home_lean=clamp01(rng.gauss(0.5, 0.10)),
        )

    # ------------------------------------------------------------------
    def foul_call(self, rng: RandomStream, severity: float,
                  in_attacking_third: bool = False,
                  team_fouls: int = 0, tackle_bonus: float = 0.0,
                  minute: float = 0.0,
                  fouling_team_is_home: bool = True) -> bool:
        """P(foul is actually given) from the severity 0..1 of a challenge.

        *tackle_bonus* adds straight to the call probability: it carries
        the matchup context the referee cannot see (an overrun side
        chasing a loose ball, a carrier who earns fouls).  *minute*
        brings the late-game tightening, and an away offender is
        whistled slightly more often than a home one.
        """
        p = FOUL_CALL_BASE + severity * FOUL_CALL_SEVERITY_SCALE + max(0.0, tackle_bonus)
        p *= 0.6 + 0.8 * self.strictness
        if in_attacking_third:
            p *= 0.9   # refs let stuff go in the box, slightly
        if team_fouls > 24:
            # ref "lets it flow" once a team is drawing blood constantly;
            # this keeps abuse / mismatch blowouts off UFO territory
            p *= max(0.40, 1.0 - (team_fouls - 24) * 0.06)
        p *= 1.0 + late_card_ramp(minute) * LATE_CARD_PEAK_MULTIPLIER
        if not fouling_team_is_home:
            p *= 1.0 + AWAY_FOUL_CALL_BIAS
        return rng.chance(clamp01(p), "foul_call")

    def sanction(self, rng: RandomStream, severity: float,
                 deliberate: bool = False, desperation: float = 0.0,
                 booked: bool = False, minute: float = 0.0,
                 offender_is_home: bool = True,
                 card_scale: float = 1.0) -> str:
        """'none' / 'yellow' / 'red'.

        Booked players are not protected — a cynical 0.30+ foul
        goes in the book again, and a 0.65+ foul is a red.  This
        matches real ref behaviour: a player on a yellow is *more*
        likely to be punished for the next foul, not less.

        *minute* raises the stakes after the 70th and an away offender
        is booked slightly more often than a home one.

        *card_scale* damps the **yellow** probability only (both a first
        booking and a second-yellow), leaving the straight-red chances
        alone.  It exists for the real-roster calibration (see
        ``possession.REAL_ROSTER_CARD_MULT``); the default 1.0 leaves every
        existing caller bit-for-bit unchanged.
        """
        late = 1.0 + late_card_ramp(minute) * LATE_CARD_PEAK_MULTIPLIER
        side = 1.0 if offender_is_home else 1.0 + AWAY_CARD_BIAS
        if booked:
            if severity >= BOOKED_RED_SEVERITY and rng.chance(
                    clamp01((0.55 + BOOKED_RED_EXTRA_CHANCE
                             * self.strictness) * RED_CARD_SCALE),
                    "second_yellow_to_red"):
                return "red"
            if severity >= BOOKED_YELLOW_SEVERITY and rng.chance(
                    clamp01((0.45 + self.strictness * 0.20) * late * side
                             * BOOKED_SECOND_YELLOW_SCALE * card_scale),
                    "second_yellow"):
                return "yellow"
            return "none"
        if severity >= 0.75 and rng.chance(
                (0.04 + severity * 0.02) * RED_CARD_SCALE, "red_chance"):
            # rare straight reds
            return "red"
        p_yellow = YELLOW_BASE + severity * YELLOW_SEVERITY_SLOPE \
            * (0.5 + self.card_tendency)
        p_yellow += desperation * 0.10
        p_yellow += (0.10 if deliberate else 0.0)
        p_yellow *= late * side * YELLOW_CARD_SCALE * card_scale
        if rng.chance(p_yellow, "yellow"):
            return "yellow"
        return "none"

    def penalty_bias(self, rng: RandomStream) -> bool:
        return rng.chance(0.25 + self.penalty_tendency * 0.5, "pen_bias")

    def advantage(self, rng: RandomStream) -> bool:
        return rng.chance(self.advantage_tendency, "advantage")


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


# severity of a challenge from the tackler's aggression vs technique,
# modulated by injury_prone and the late-game recklessness bias.
def tackle_severity(rng: RandomStream, tackler: Player,
                    risk_factor: float = 0.5,
                    minute: float = 0.0) -> float:
    """Severity 0..1 of a challenge.

    Base:
      * aggression vs decisions: high-aggression / low-decision tacklers
        are more reckless
      * risk_factor: the attacking team's risk setting (0..1)
      * small RNG jitter

    Modulators (new):
      * **injury_prone**: an injury-prone tackler converts more of
        his aggression into contact.  injury_prone 70 -> +0.21.
      * **late-game recklessness**: a smooth ramp from minute 60 to
        85 peaking at +12% severity, then a small drop in
        injury-time when refs start letting things go.
      * **fatigue**: a tired tackler sprays the challenge more
        (linear, +0.0025/fatigue-point past 60% fatigue).
    """
    agg = tackler.effective_attr("aggression")
    dec = tackler.effective_attr("decisions")
    sev = max(0.0, min(1.0, (agg - dec) / 100.0 * 1.6 + 0.25))
    sev += risk_factor * 0.2
    sev += rng.gauss(0.0, 0.1)

    # injury_prone bump
    inj_tend = float(tackler.personality.get("injury_prone", 0.0))
    sev += inj_tend * INJURY_PRONE_SEVERITY_FACTOR

    # late-game recklessness: 0 at 60', peak ~0.12 at 85', small drop in
    # injury-time when refs start letting things go.
    if minute >= LATE_GAME_ONSET_MINUTE:
        span = LATE_GAME_PEAK_MINUTE - LATE_GAME_ONSET_MINUTE  # 25 min
        if minute <= LATE_GAME_PEAK_MINUTE:
            ramp = (minute - LATE_GAME_ONSET_MINUTE) / span
        else:
            # post-85, ramp down toward 0 by 95'
            post_span = max(1.0, 95.0 - LATE_GAME_PEAK_MINUTE)
            ramp = max(0.0, 1.0 - (minute - LATE_GAME_PEAK_MINUTE) / post_span)
        sev *= 1.0 + ramp * LATE_GAME_PEAK_MULTIPLIER

    # fatigue: tired tacklers spray the challenge more
    if minute >= FATIGUE_SEVERITY_ONSET:
        fat = float(getattr(tackler, "fatigue", 0.0))
        if fat > 60.0:
            sev += (fat - 60.0) * FATIGUE_SEVERITY_FACTOR

    return max(0.0, min(1.0, sev))


def note_offender_injury(tackler: Player) -> None:
    """Bump the offender's per-match injury memory after a challenge.

    Called by the possession / foul code when an offender picks up a
    knock during a challenge.  The :mod:`football_sim.match.injuries`
    module reads this field to slightly raise the offender's
    subsequent injury rate within the same match.
    """
    tackler.personality["injury_memory"] = (
        tackler.personality.get("injury_memory", 0.0) + 1.0
    )
