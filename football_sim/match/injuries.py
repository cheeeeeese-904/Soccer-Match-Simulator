"""Injuries (section 25 of the blueprint).

Injury probability depends on fatigue, the player's injury tendency
(personality), contact (tackles), sprinting, and the match minute.  Then a
severity is rolled: knock (can continue), carrying (continues with reduced
sharpness), or forced off (substitution).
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
    return max(0.0, min(0.5, base))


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
    return {"severity": severity, "name": name}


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