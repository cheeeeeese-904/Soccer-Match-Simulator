"""Injuries (section 25 of the blueprint).

Injury probability depends on fatigue, the player's injury tendency
(personality), contact (tackles), sprinting, and the match minute.  Then a
severity is rolled: knock (can continue), carrying (continues with reduced
sharpness), or forced off (substitution).

Realism improvements vs the simple base model:

* An explicit match-minute ramp: published match injury data shows the
  rate roughly *triples* between minute 1 and minute 90, peaking in
  the final 15 minutes.  This is driven by accumulated micro-damage
  and rising fatigue.

* A small ``injury_memory`` (carried in the player's personality dict)
  that nudges risk up for players who already took a knock earlier in
  the match — a known risk factor in the literature.

* The fatigue-80 / high-attr-duel muscular-injury boost is widened to
  match published hamstring-pull multipliers (~6–8x for exhausted
  sprinters, modulated by injury_prone).

* The high-attr-duel threshold is exposed as
  :data:`HIGH_ATTR_DUEL_THRESHOLD` so callers (duels, pressing) don't
  hard-code the value.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from football_sim.players.player import Player
from football_sim.core.match_state import MatchState

INJURY_NAMES = {
    "ankle": "twisted ankle", "hamstring": "tight hamstring",
    "knee": "knee knock", "thigh": "thigh strain", "calf": "calf issue",
    "concussion": "knocked head", "shoulder": "shoulder knock",
}


# Fatigue threshold beyond which muscular-injury risk escalates.
FATIGUE_HIGH_RISK_THRESHOLD = 80.0

# Average of the two contested attributes must clear this for the duel
# to count as a "high-attribute duel" — these are the contests that
# realistically pull muscles when the player is already exhausted.
HIGH_ATTR_DUEL_THRESHOLD = 60.0


def _minute_ramp(minute: float) -> float:
    """Multiplier on the base injury rate as a function of match minute.

    Roughly 1.0 at minute 0, ~2.0 by the 60th, ~3.0 by the 90th.  Peaks
    in the 75–90 window then slightly drops.  Numbers eyeballed from
    published UEFA / Premier League injury datasets.
    """
    m = max(0.0, min(120.0, minute))
    if m <= 60.0:
        return 1.0 + (m / 60.0) * 1.0      # 1.0 -> 2.0
    if m <= 90.0:
        return 2.0 + ((m - 60.0) / 30.0) * 1.0  # 2.0 -> 3.0
    # extra time: stays high but doesn't keep climbing
    return 2.85


def injury_probability(player: Player, activity: str, minute: float,
                       referee_strict: float = 0.5) -> float:
    """Base probability of picking up a knock from ``activity``."""
    inj_tend = player.personality.get("injury_prone", 0.3) / 100.0
    base = 0.004 if activity in ("tackle", "sprint") else 0.001
    base += inj_tend * 0.010
    base += (player.fatigue / 100.0) * 0.008
    base += min(1.0, minute / 90.0) * 0.004
    if activity == "tackle":
        base += 0.012  # contact
    # match-minute ramp
    base *= _minute_ramp(minute)
    # previous-knock memory: a small persistent bump if the player
    # already picked up a knock earlier in this match.
    if player.personality.get("injury_memory", 0) > 0:
        base *= 1.0 + min(0.6, player.personality["injury_memory"] * 0.15)
    return max(0.0, min(0.5, base))


def muscular_risk_boost(player: Player, fatigue: float,
                        is_high_attr_duel: bool) -> float:
    """Return a multiplier (>1) on injury probability when a fatigued
    player is involved in a high-attribute duel.

    Only kicks in once fatigue is over :data:`FATIGUE_HIGH_RISK_THRESHOLD`
    and only for high-attribute duels (those where the contested stats are
    high).  The boost scales with how far past 80% the player is *and* with
    their injury-prone trait, plus a small second-order fatigue term so
    a player at 95%+ fatigue sees a much steeper increase than one at
    82%.  Range: 1.0 (no effect) up to ~7x for an exhausted injury-prone
    sprinter, matching the hamstring-pull literature.
    """
    if not is_high_attr_duel:
        return 1.0
    if fatigue <= FATIGUE_HIGH_RISK_THRESHOLD:
        return 1.0
    inj_tend = player.personality.get("injury_prone", 0.3) / 100.0
    # 0..1 fraction past the 80% threshold
    overshoot = min(1.0, (fatigue - FATIGUE_HIGH_RISK_THRESHOLD)
                    / (100.0 - FATIGUE_HIGH_RISK_THRESHOLD))
    # First-order ramp (1.0 -> 2.5) and a second-order kicker for
    # very high fatigue (multiplies by up to 1.6 at 100% fatigue).
    base_boost = 1.0 + overshoot * 1.5
    kicker = 1.0 + (overshoot ** 2) * 0.6
    # injury_prone 0..1 -> 1.0..2.7
    trait_boost = 1.0 + inj_tend * 1.7
    return base_boost * kicker * trait_boost


def roll_injury(match: MatchState, player: Player, activity: str,
                minute: float) -> Optional[Dict]:
    """Return None (no injury) or a dict with severity and name."""
    p = injury_probability(player, activity, minute)
    if not match.rng.chance(p, f"injury_{activity}"):
        return None
    r = match.rng.rand()
    if r < 0.35:
        severity = "knock"        # plays on
    elif r < 0.70:
        severity = "carrying"     # continues with reduced sharpness
    else:
        severity = "forced_off"   # must be substituted
    name = INJURY_NAMES[match.rng.choice(tuple(INJURY_NAMES.keys()))]
    # record injury memory so subsequent injuries in the same match
    # are slightly more likely.
    player.personality["injury_memory"] = (
        player.personality.get("injury_memory", 0) + 1)
    return {"severity": severity, "name": name}


def apply_fatigue_injury_risk(match: MatchState, player: Player,
                              is_high_attr_duel: bool,
                              activity: str = "tackle",
                              minute: float = 0.0) -> Optional[Dict]:
    """Check whether a high-attr duel in the fatigue danger zone triggers
    a muscular injury.  Returns the injury info dict or None.

    Callers (duels code, pressing code, etc.) should invoke this *in
    addition* to any other injury check, not as a replacement.
    """
    if player.fatigue <= FATIGUE_HIGH_RISK_THRESHOLD:
        return None
    if not is_high_attr_duel:
        return None
    p = injury_probability(player, activity, minute)
    boost = muscular_risk_boost(player, player.fatigue, is_high_attr_duel)
    p *= boost
    p = min(0.5, p)
    if not match.rng.chance(p, f"muscular_injury_{activity}"):
        return None
    # Muscular injuries during high-attr duels are biased toward
    # hamstring / calf / thigh strains.
    muscle_pick = match.rng.choice(("hamstring", "calf", "thigh"))
    return {"severity": "carrying", "name": INJURY_NAMES[muscle_pick]}


def apply_injury(match: MatchState, player: Player, info: Dict) -> str:
    player.injury_status = "carrying" if info["severity"] != "forced_off" else "injured"
    player.injury_name = info["name"]
    if info["severity"] == "knock":
        player.sharpness = max(0.0, player.sharpness - 5)
        return "knock"
    if info["severity"] == "carrying":
        player.sharpness = max(0.0, player.sharpness - 20)
        # carrying an injury costs a little ability
        player.fatigue += 6
        return "carrying"
    player.sharpness = 0.0
    match.add_event("INJURY", team=0 if player in match.home_team.squad else 1,
                    player=player.name, note=info["name"])
    match.register_stoppage("injury_time", 0.8)
    return "forced_off"
