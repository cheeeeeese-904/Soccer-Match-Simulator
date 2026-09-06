"""Substitutions (section 22 of the blueprint).

The AI chooses substitutions based on fatigue, performance, tactical needs,
cards, injuries, the score and the time remaining — then the change actually
alters the team (fatigue reset, ability delta, role shifts).
"""

from __future__ import annotations

from typing import Optional

from football_sim.core.match_state import MatchState
from football_sim.players.player import Player
from football_sim.teams.team import Team
from football_sim.teams.formation import compatibility, OUTFIELD_ORDER


def player_exhaustion(p: Player) -> float:
    return p.fatigue / 100.0 * 0.5 + (0 if p.sharpness >= 50 else (50 - p.sharpness) / 50.0 * 0.3)


def _performance(player: Player, state: MatchState) -> float:
    from football_sim.statistics.ratings import live_rating
    try:
        r = live_rating(player)
    except Exception:
        r = 6.0
    return r - player_exhaustion(player) * 2.5


def choose_tactical_need(team: Team, state: MatchState, team_idx: int) -> str:
    """Role priority we want to strengthen right now."""
    minutes = state.clock.clock_mins if hasattr(state.clock, "clock_mins") else state.clock.minute
    diff = state.goal_differential(team_idx)
    urgency = state.team_urgency(team_idx)
    if diff < 0 and urgency > 0.55:
        # chasing the game: attacking numbers
        return "attacking"
    if diff > 0 and urgency < 0.4:
        # protecting a lead
        return "defensive"
    return "replace"   # like-for-like


def perform_substitution(state: MatchState, team_idx: int,
                         forced_player: Optional[Player] = None) -> bool:
    """Make one substitution for ``team_idx``.  Returns True if done."""
    team = state.team(team_idx)
    if team.used_subs >= 3:
        return False
    if not team.bench:
        return False

    need = choose_tactical_need(team, state, team_idx)

    # who goes off?
    pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
    if not pitch:
        return False
    if forced_player and forced_player in pitch:
        off = forced_player
    else:
        off = min(pitch, key=lambda p: _performance(p, state))

    if len(pitch) > 0 and off.current_role == "GK":
        return False   # goalkeepers are not forced off except injuries

    # who comes on?
    if need == "attacking":
        pref = [r for r in ("ST", "W", "AM") if compatibility(off.current_role, r) > 0 or True]
    elif need == "defensive":
        pref = [r for r in ("CB", "DM", "FB")]
    else:
        pref = [off.current_role]

    best = None
    best_score = -1e9
    for p in team.bench:
        if p.injury_status == "injured":
            continue
        if p in team.subbed_off:
            continue  # a substituted player cannot return
        for role in pref:
            score = compatibility(p.position, role) * p.ability()
            attr_bonus = p.ability() - off.ability()
            score += attr_bonus  # fresh legs usually better than exhausted ones
            score += (p.ability() - 60) / 100.0 * 20
            if score > best_score:
                best_score = score
                best = p

    if best is None:
        best = max(team.bench, key=lambda p: p.ability())

    # swap
    off.on_pitch = False
    best.on_pitch = True
    best.minutes_played = 0.0
    best.fatigue = 0.0
    best.current_role = off.current_role
    if need == "attacking" and best.position in ("ST", "W", "AM"):
        best.current_role = best.position
    team.bench.remove(best)
    team.bench.append(off)
    team.subbed_off.append(off)
    team.used_subs += 1

    state.add_event("SUBSTITUTION", team=team_idx, player=best.name,
                    secondary=off.name,
                    note=f"{best.current_role} on for {off.name}")
    state.register_stoppage("sub", 0.55)
    return True


def halftime_substitutions(state: MatchState) -> None:
    """Managers may refresh a tired area at the break."""
    from football_sim.players import fatigue as F
    for team_idx in range(2):
        team = state.team(team_idx)
        for p in team.on_pitch():
            p.recover(F.recovery(15, p.age, p.attr("stamina")))
        # a very tired starter or a tactical tweak
        pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
        if pitch:
            worst = min(pitch, key=lambda p: (p.fatigue / 100.0) * 0.6 + (0 if p.sharpness < 40 else 0))
            if worst.fatigue >= 62 or worst.sharpness < 30:
                perform_substitution(state, team_idx, forced_player=None)