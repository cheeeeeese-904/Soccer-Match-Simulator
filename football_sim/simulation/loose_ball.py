"""Loose-ball / second-ball phase (section 14 "second balls").

A blocked shot, a parried save, or a cleared corner rarely ends the
phase with a clean restart: the ball drops loose in or around the box,
and the *attacking* side that reacts first gets a second bite — the
rebound tap-in, the poacher's follow-up, the edge-of-box half-volley.

This module decides, deterministically from the positional model,
whether the attacking side re-wins the loose ball and, if it does,
hands the engine a fresh rebound chance.  The base re-win rates are
small so second balls add texture, not shot volume; a re-win that
stays in the box is resolved as a normal chance by the caller (so it
registers real shot/xG/goal stats like any other attempt).
"""

from __future__ import annotations

from typing import Optional

from football_sim.players.player import Player
from football_sim.simulation import pitch
from football_sim.simulation.duels import weighted_attr

# Base probability of the *attacking* side re-winning a loose ball,
# per situation.  A blocked shot bobbles close where strikers hover; a
# cleared corner springs two or three bodies out of the box; a keeper
# parry half the time does not count (the dedicated spill path in
# shooting.py handles the true "keeper spill" rebound separately).
REWIN_BASE = {
    "block": 0.045,
    "save": 0.03,
    "corner_clear": 0.06,
}

# Extra weight when the ball drops in the attacking third: tighter
# to goal, closer to the forwards.
ATT_THIRD_EXTRA = 0.02

# Each attacker already occupying the zone adds a bit of poaching
# presence; each defender subtracts a bit.
ATT_PER_BODY = 0.02
DEF_PER_BODY = 0.02

# Second-ball attempts never chain: once the follow-up is itself a
# "rebound" shot we do not spawn another loose ball from its outcome.
MAX_REWIN = 1

# Share of re-won loose balls that actually end in a shot attempt.  The
# majority get smothered, laid off or skied — real second balls only
# turn into attempts part of the time, so the re-win adds phase texture
# without pumping shot volume.
SHOT_LOOK_ON_RSB = 0.35


def rewin_probability(sim, attacker: int, zone: int, reason: str) -> float:
    """P(the attacking side re-wins the loose ball after ``reason``)."""
    base = REWIN_BASE.get(reason, 0.08)
    if pitch.is_attacking_third(zone):
        base += ATT_THIRD_EXTRA
    # occupancy from the 2D positional model
    from football_sim.simulation.occupancy import lane_counts
    counts = lane_counts(sim, attacker, zone)
    att_in, def_in = counts[zone]
    p = base \
        + ATT_PER_BODY * min(att_in, 4) \
        - DEF_PER_BODY * min(def_in, 5)
    return max(0.02, min(0.5, p))


def _pick_second_ball_man(team, zone: int, preferred: Optional[Player]) -> Player:
    """Who reacts first to the loose ball.  Deterministic: the highest
    positioning/aggression forward near the action, or the original
    taker when the ball was spilled from his own shot."""
    if preferred is not None and preferred.on_pitch:
        return preferred
    cand = [p for p in team.on_pitch() if p.current_role in ("ST", "AM", "W")]
    if not cand:
        cand = [p for p in team.on_pitch() if p.current_role != "GK"]
    return max(cand, key=lambda p: weighted_attr(p, ("positioning", "composure", "ball_control")))


def rebound_chance(sim, attacker: int, zone: int, reason: str,
                   taker: Optional[Player] = None):
    """Build the second-ball chance.  Lower grade than the primary shot:
    the defender has reset a step, the ball is bouncing, the finisher is
    off-balance — this is the poacher's 0.1-0.2 xG follow-up, not a
    golden tap-in."""
    from football_sim.simulation.chance_creation import Chance
    from football_sim.teams.team_strength import strengths
    state = sim.state
    cand_zone = (pitch.zone(pitch.ROW_ATT, 1)
                 if pitch.is_attacking_third(zone) else zone)
    shooter = _pick_second_ball_man(state.team(attacker), zone, taker)
    def_q = strengths(state.team(1 - attacker))["defense"]
    quality = 0.36 \
        + (weighted_attr(shooter, ("positioning", "composure")) - 60) / 100.0 * 0.08 \
        - (def_q - 60.0) * 0.0015
    return Chance(taker=shooter, zone=cand_zone,
                  distance=7.0, angle=9.0, body_part="foot",
                  shot_type="rebound", assist_type=f"second_ball:{reason}",
                  pressure=0.26, defenders_close=2,
                  off_balance=0.20, chance_quality=max(0.26, quality),
                  def_quality=def_q)


def try_second_ball(sim, attacker: int, zone: int, reason: str,
                    label: str, taker: Optional[Player] = None,
                    depth: int = 0) -> Optional["type"]:
    """Roll for a second ball; return a rebound :class:`Chance` if the
    attacking side re-wins it, else ``None`` (status quo restart).

    ``depth`` bounds the recursion: a rebound shot's own blocking/save
    never spawns another loose ball.
    """
    from football_sim.simulation.chance_creation import Chance
    if depth >= MAX_REWIN:
        return None
    if not sim.rng.chance(rewin_probability(sim, attacker, zone, reason),
                          f"second_ball_{label}_{reason}_{depth}"):
        return None
    sim.state.add_event("SECOND_BALL", team=attacker,
                        zone=zone, note=f"{reason} rewon")
    # The ball is loose, but only a minority of recoveries become an
    # actual attempt — the rest are smothered/laid off back into play.
    if not sim.rng.chance(SHOT_LOOK_ON_RSB,
                          f"second_ball_shotlook_{label}_{reason}_{depth}"):
        return None
    return rebound_chance(sim, attacker, zone, reason, taker)