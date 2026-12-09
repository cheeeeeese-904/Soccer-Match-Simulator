"""Defensive subsystem (section 16 of the blueprint).

Defenders prevent attacks *before* shots happen: pressure degrades passing
and dribbling, interceptions break build-up, blocks stop shots, and
clearances break momentum.  All of it is based on actual defensive
attributes of the players in the shape.
"""

from __future__ import annotations

from typing import List

from football_sim.players.player import Player
from football_sim.teams.team import Team
from football_sim.simulation import pitch


def nearest_defender(defending_team: Team, zone: int) -> Player:
    """Pick the defender most relevant to the current zone."""
    pitch_players = [p for p in defending_team.on_pitch() if p.position != "GK"]
    if not pitch_players:
        return defending_team.goalkeeper()
    r = pitch.row(zone)
    c = pitch.col(zone)
    best = None
    best_s = -1.0
    for p in pitch_players:
        role = p.current_role
        # CBs and FBs are most relevant in/deep; DMs in middle; FBs wide
        s = 1.0
        if r >= 2:
            if role in ("CB", "GK"):
                s += (p.attr("marking") + p.attr("positioning")) / 100.0
            elif role in ("FB",):
                s += p.attr("interceptions") / 100.0
            else:
                s += p.attr("work_rate") / 200.0
        elif r == 1:
            if role in ("CM", "DM"):
                s += (p.attr("positioning") + p.attr("interceptions")) / 100.0
            elif role in ("FB", "CB"):
                s += p.attr("work_rate") / 100.0
            else:
                s += 0.4
        else:
            if role in ("ST", "W", "AM"):
                s += (p.attr("pressing") if "pressing" in p.attributes else p.attr("work_rate")) / 100.0
                s += p.attr("work_rate") / 100.0
            else:
                s += 0.3
        if s > best_s:
            best_s = s
            best = p
    return best


def defensive_pressure(defending_team: Team, attacking_team: Team,
                       zone: int) -> float:
    """Pressure 0..1 applied on the ball near ``zone``.

    Higher when the defending side presses hard, is fresh, and has good
    positioning players; lower when they have dropped into their own box.
    """
    s = defending_team.tactic.settings
    press = s["pressing"]
    line = s["defensive_line"]
    p = pitch.row(zone)
    players = defending_team.on_pitch()

    pos_avg = sum(p.attr("positioning") for p in players if p.position != "GK") / \
        max(1, sum(1 for p in players if p.position != "GK"))
    wr_avg = sum(p.attr("work_rate") for p in players if p.position != "GK") / \
        max(1, sum(1 for p in players if p.position != "GK"))

    # The pressing *slider* says how much energy the shape commits to
    # chasing, but its effectiveness must come from the actual quality of
    # the front pressers.  A minnow told to press hard generates noise,
    # not pressure; an elite side pressing selectively is stifling.
    # Relative to a 70-rated neutral so balanced games are unchanged.
    front = [p for p in players if p.position != "GK"
             and p.current_role in ("ST", "AM", "W", "CM", "DM")]
    if front:
        vals = [p.attr("pressing") if "pressing" in p.attributes else p.attr("work_rate")
                for p in front]
        press_q = sum(vals) / len(vals)
    else:
        press_q = wr_avg
    press_talent = max(0.40, min(1.6, press_q / 73.0))
    press_eff = press * press_talent

    # Pressure is QUALITY-DRIVEN: how well this side positions, reads play
    # and works carries most of the weight regardless of the tactic slider.
    # The pressing slider only modulates *where* the work is concentrated:
    # a high line meets the ball early, a deep block walls up in front of
    # goal.  The slider alone must never out-rank defensive talent (an
    # elite team in a low block is still a wall).
    base = (press_eff * 0.20
            + pos_avg / 100.0 * 0.46
            + wr_avg / 100.0 * 0.27)
    if p == pitch.ROW_ATT:
        # attacker in the final third -> the block that side of the ball
        base += (1 - line) * 0.18
    elif p == pitch.ROW_DEF:
        # attacker in their own third -> this team is pressing high up
        base += line * 0.18
    return max(0.05, min(0.95, base))


def interception_probability(defender: Player, pressure: float, attacker_ability: float = 60.0) -> float:
    """Probability a defender intercepts a pass.

    Now modulated by the relative quality gap: a world-class defender is
    far more likely to read a pass from a mediocre attacker.
    """
    i = defender.effective_attr("interceptions")
    # Quality gap: defender ability vs attacker ability.
    gap = (i - attacker_ability) / 100.0

    # Base prob + pressure + quality gap.
    p = (i - 45) / 100.0 * 0.6 + pressure * 0.2 + gap * 0.3
    return max(0.02, min(0.55, p))


# Global scale on the block rate.  Real top-5 leagues see roughly 5-9
# blocked shots a match; the shape of the calculation below is sound
# (more bodies and better positioning in the box -> more blocks) but the
# overall level needs a trimmer.
SHOT_BLOCK_SCALE = 1.08


def shot_block_probability(defenders_near: List[Player], zone: int) -> float:
    """Probability a shot is blocked before reaching goal."""
    if not defenders_near:
        return 0.03 * SHOT_BLOCK_SCALE
    mass = 0.0
    for d in defenders_near:
        mass += (d.effective_attr("positioning") * 0.5
                 + d.effective_attr("anticipation") * 0.3
                 + d.effective_attr("defensive_awareness") * 0.2) / 100.0
    n = len(defenders_near)
    # closer to goal, more clustered, more blocks
    base = 0.04 + n * 0.03 + mass * 0.08
    if pitch.is_attacking_third(zone):
        base += 0.03
    return max(0.02, min(0.45, base * SHOT_BLOCK_SCALE))


def clearance_probability(defender: Player, pressure: float) -> float:
    h = defender.effective_attr("heading")
    # clearances most likely when under heavy pressure or with low composure
    return max(0.2, min(0.95, 0.45 + (h - 60) / 100.0 * 0.4))