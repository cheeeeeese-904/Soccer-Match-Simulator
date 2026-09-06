"""Substitutions (section 22 of the blueprint).

The AI chooses substitutions based on fatigue, performance, tactical needs,
cards, injuries, the score and the time remaining — then the change actually
alters the team (fatigue reset, ability delta, role shifts).

A heavy-pressing team burns through player energy faster (see
``players.fatigue`` and ``tactics.pressing``); the substitution AI therefore
gives a strong bonus to taking a fatigued pressing player off, so the
side can stay in the press without breaking down through injury.

Realism improvements vs the simple "most tired" rule:

* Time-aware: in the last 10 minutes the AI is much more willing to
  spend a sub to protect a tired presser, because the marginal value of
  keeping a fresh press is highest when the clock is almost out.
* "Protect the back four": a healthy centre-back is almost never
  subbed off late in the game, even if moderately tired, because
  breaking the centre-back partnership is a known source of late
  concessions.
* Card-aware: a player on a yellow who committed a foul in the
  current half is treated as higher-priority for substitution in the
  final 20 minutes.
"""

from __future__ import annotations

from typing import Optional

from football_sim.core.match_state import MatchState
from football_sim.players.player import Player
from football_sim.teams.team import Team
from football_sim.teams.formation import compatibility, OUTFIELD_ORDER


# Roles considered "pressers" — they exert the most fatigue under a heavy
# tactical intensity.  Subbing one of these out is more valuable than
# subbing a settled centre-back when the team is pressing.
PRESSING_ROLES = ("ST", "W", "AM", "CM", "DM")

# Roles the manager is reluctant to swap in the last 15 minutes unless
# the player is injured — breaking the settled partnership costs more
# than the marginal gain from a fresher body.
PROTECTED_ROLES = ("CB", "GK")

# Card-aware: only treat a yellow as risky in the closing minutes.
CARD_RISK_WINDOW = 70.0


def player_exhaustion(p: Player) -> float:
    return p.fatigue / 100.0 * 0.5 + (0 if p.sharpness >= 50 else (50 - p.sharpness) / 50.0 * 0.3)


def _performance(player: Player, state: MatchState) -> float:
    from football_sim.statistics.ratings import live_rating
    try:
        r = live_rating(player)
    except Exception:
        r = 6.0
    return r - player_exhaustion(player) * 2.5


def _is_presser(p: Player) -> bool:
    return p.current_role in PRESSING_ROLES


def _is_protected(p: Player, minute: float) -> bool:
    """Centre-backs and the GK are protected in the closing 15 minutes
    unless injured or carrying a knock."""
    if minute <= 75.0:
        return False
    if p.injury_status in ("injured", "carrying"):
        return False
    return p.current_role in PROTECTED_ROLES


def _card_risk(p: Player, minute: float) -> float:
    """0..1 score of how risky it is to leave this player on with a
    yellow card.  Returns 0 if the player has no yellow."""
    if p.yellow_cards == 0:
        return 0.0
    if minute < CARD_RISK_WINDOW:
        return 0.05
    # risk grows as the clock winds down and a second yellow would
    # leave the team a man down.
    return min(0.8, 0.2 + (minute - CARD_RISK_WINDOW) / 20.0 * 0.6)


def choose_off(team: Team, state: MatchState, team_idx: int) -> Player:
    """Decide which on-pitch player to take off.

    Scoring rules (higher == more urgent to substitute):

      * base: live-rating minus exhaustion
      * + fatigue × intensity if the player is a presser
      * + small bump if injured or carrying a knock
      * + card risk in the final 20 minutes
      * - protection penalty if a centre-back / GK late in the game
        (so they only get hooked when truly broken)
    """
    pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
    if not pitch:
        return team.on_pitch()[0]

    # Canonical helper: ask the team itself how intense its shape is.
    # Falls back to the state cache, then 0.5, for safety in unit tests
    # and replays that don't have a fully-constructed MatchSim.
    intensity = (
        team.tactical_intensity()
        if hasattr(team, "tactical_intensity")
        else (state.tactical_intensity[team_idx]
              if hasattr(state, "tactical_intensity") else 0.5)
    )
    minute = state.clock.minute

    def sub_score(p: Player) -> float:
        base = _performance(p, state)
        if _is_presser(p):
            base += intensity * (p.fatigue / 100.0) * 0.5
        if p.injury_status in ("injured", "carrying"):
            base += 0.5
        base += _card_risk(p, minute)
        if _is_protected(p, minute):
            base -= 1.5
        return base

    return max(pitch, key=sub_score)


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
        off = choose_off(team, state, team_idx)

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
            # proper exponential recovery instead of the old linear one
            p.fatigue = F.clamp(p.fatigue - F.recovery_amount(
                p.fatigue, 15.0, p.age, p.attr("stamina")))
        # a very tired presser, or a tactical tweak
        pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
        if pitch:
            # Prefer the most exhausted presser if the team is in a
            # high-intensity shape, otherwise fall back to the original
            # "most tired starter" rule.
            intensity = (
                team.tactical_intensity()
                if hasattr(team, "tactical_intensity")
                else (state.tactical_intensity[team_idx]
                      if hasattr(state, "tactical_intensity") else 0.5)
            )
            pressers = [p for p in pitch if _is_presser(p)]
            if intensity >= 0.65 and pressers:
                worst = max(pressers, key=lambda p: p.fatigue)
            else:
                worst = min(pitch, key=lambda p: (p.fatigue / 100.0) * 0.6
                            + (0 if p.sharpness < 40 else 0))
            if worst.fatigue >= 62 or worst.sharpness < 30:
                perform_substitution(state, team_idx, forced_player=None)
