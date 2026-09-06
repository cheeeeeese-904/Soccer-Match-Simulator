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


@dataclass
class Referee:
    name: str = "Referee"
    strictness: float = 0.5        # willingness to whistle
    card_tendency: float = 0.5     # willingness to book
    penalty_tendency: float = 0.5  # willingness to point to the spot
    advantage_tendency: float = 0.5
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
        )

    # ------------------------------------------------------------------
    def foul_call(self, rng: RandomStream, severity: float,
                  in_attacking_third: bool = False,
                  team_fouls: int = 0) -> bool:
        """P(foul is actually given) from the severity 0..1 of a challenge."""
        p = 0.30 + severity * 0.45
        p *= 0.6 + 0.8 * self.strictness
        if in_attacking_third:
            p *= 0.9   # refs let stuff go in the box, slightly
        if team_fouls > 24:
            # ref "lets it flow" once a team is drawing blood constantly;
            # this keeps abuse / mismatch blowouts off UFO territory
            p *= max(0.40, 1.0 - (team_fouls - 24) * 0.06)
        return rng.chance(p, "foul_call")

    def sanction(self, rng: RandomStream, severity: float,
                 deliberate: bool = False, desperation: float = 0.0,
                 booked: bool = False) -> str:
        """'none' / 'yellow' / 'red'."""
        if booked:
            # a booked player gets managed with a warning; only a clearly
            # cynical challenge earns a second booking
            if severity >= 0.80 and rng.chance(0.18 + self.strictness * 0.10,
                                               "second_yellow"):
                return "red"
            return "none"
        if severity >= 0.75 and rng.chance(0.04 + severity * 0.02,
                                           "red_chance"):
            # rare straight reds
            return "red"
        p_yellow = 0.03 + severity * 0.60 * (0.5 + self.card_tendency)
        p_yellow += desperation * 0.10
        p_yellow += (0.10 if deliberate else 0.0)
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
