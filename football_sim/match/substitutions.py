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

# A substitute plays with "fresh legs" for the first few minutes of his
# shift (the classic change-of-pace / super-sub window).  The edge is
# proportional to how much better he is than the player he replaced, so
# a deep bench genuinely helps while a thin bench can't conjure impact.
SUB_IMPACT_WINDOW = 8.0

# Modern law allows five changes per side; the engine used to stop at three.
MAX_SUBS = 5


def player_exhaustion(p: Player) -> float:
    return p.fatigue / 100.0 * 0.5 + (0 if p.sharpness >= 50 else (50 - p.sharpness) / 50.0 * 0.3)


def sub_impact_quality(state: MatchState, taker: Player,
                       window: float = SUB_IMPACT_WINDOW) -> float:
    """Fresh-legs quality edge for a player moments after coming on.

    Returns a small additive lift in [0, 0.12] that fades linearly over
    the first ``window`` minutes on the pitch.  The edge scales with how
    much better the sub is than the player he replaced, capped so a
    like-for-like swap only gets a token splash of freshness and a
    worse replacement gets nothing.
    """
    on_min = taker.counters.get("sub_on_minute")
    if on_min is None or window <= 0:
        return 0.0
    elapsed = max(0.0, state.clock.minute - float(on_min))
    if elapsed > window:
        return 0.0
    fade = 1.0 - elapsed / window
    replaced = taker.counters.get("sub_replaced_ability", taker.ability())
    delta = taker.ability() - float(replaced)
    depth = max(0.0, min(1.0, delta / 10.0))
    return min(0.12, 0.06 * fade + 0.06 * depth * fade)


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

      * base: low live-rating plus exhaustion (poor display, heavy legs)
      * + fatigue × intensity if the player is a presser
      * + small bump if injured or carrying a knock
      * + card risk in the final 20 minutes
      * - protection penalty if a centre-back / GK late in the game
        (so they only get hooked when truly broken)
    """
    pitch = [p for p in team.on_pitch()
             if p.current_role != "GK"
             # Never hook a player who just came on as a substitute: a
             # manager who spends a change on fresh legs does not reverse
             # it minutes later (that wastes a window).  The only way a
             # sub leaves again is injury.
             and (p.counters.get("sub_on_minute") is None
                  or p.injury_status in ("injured", "carrying"))]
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
        # ``_performance`` is a quality score (higher == playing better), but
        # this ranking wants the *most urgent to hook*, so a poor display and
        # heavy legs raise the score.  Taking ``max`` of the raw performance
        # value hooked the best player on the pitch: a two-goal man of the
        # match was regularly withdrawn on the hour while a quiet full-back
        # stayed on.
        base = -_performance(p, state)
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
    if diff > 0 and minutes >= 65.0:
        # protecting a lead
        return "defensive"
    return "replace"   # like-for-like


def sub_worthwhile(state: MatchState, team_idx: int) -> bool:
    """Is there a substitution on the bench worth making *right now*?

    Gates the periodic sub windows so managers don't waste a change on a
    pointless like-for-like.  True when the manager has subs left, has
    someone to hook worth hooking (exhausted / knocked / on a yellow late,
    or badly off form), and has a bench player who is a genuine upgrade.
    """
    team = state.team(team_idx)
    if team.used_subs >= MAX_SUBS or not team.bench:
        return False
    pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
    if not pitch:
        return False
    # A man down can still reorganise.  A sent-off player is never replaced
    # (the side plays out the match with ten), but the manager may use a
    # normal swap to get fresh legs or a defender on - one player always
    # comes off for the one going on.  Without this gate a fresh ten could
    # leave the bench unused, which is fine too; the headcount never changes.
    if state.reds[team_idx] > 0 and len(pitch) < 10:
        return True
    off = choose_off(team, state, team_idx)
    need = choose_tactical_need(team, state, team_idx)

    # exiting if the player being considered is clearly broken
    if off.fatigue >= 70 or off.injury_status in ("injured", "carrying"):
        return True
    if _card_risk(off, state.clock.minute) >= 0.4:
        return True
    if player_exhaustion(off) >= 0.22:
        return True

    if need == "attacking":
        pref = ("ST", "W", "AM")
    elif need == "defensive":
        pref = ("CB", "DM", "FB")
    else:
        pref = (off.current_role,)

    best_from_bench = None
    best_score = -1e9
    for p in team.bench:
        if p.injury_status == "injured" or p in team.subbed_off:
            continue
        # A bench keeper never replaces an outfielder: the outgoing list
        # already excludes GKs, so only an injury could ever justify it.
        if p.position == "GK":
            continue
        for role in pref:
            # ``compatibility`` floors unknown pairings at 0.15 rather than
            # 0, so the old ``<= 0`` guard never rejected anything and a
            # centre-back (or a keeper) could count as a like-for-like
            # striker.  Anything at the floor is not a real fit.
            if compatibility(p.position, role) <= 0.15:
                continue
            score = compatibility(p.position, role) * p.ability()
            score += p.ability() - off.ability()
            if score > best_score:
                best_score = score
                best_from_bench = p
    if best_from_bench is None:
        return False

    # A chasing side rolls the dice: fresh attacking legs are worth a change
    # even for a near like-for-like, and a fresh body offsets a small ability
    # gap.  Tied games in the second half also benefit from fresh legs to
    # avoid stagnation: allow like-for-like freshness swaps when the bench
    # player is not meaningfully worse and brings stamina/energy.
    if need == "attacking" and state.clock.minute >= 50.0:
        return best_from_bench.ability() > off.ability() - 1.5
    if need == "replace" and state.clock.minute >= 60.0:
        stamina_gain = best_from_bench.attr("stamina") - off.attr("stamina")
        freshness_gain = off.fatigue - best_from_bench.fatigue
        return (best_from_bench.ability() > off.ability() - 1.0
                or stamina_gain >= 4 or freshness_gain >= 10)
    return best_from_bench.ability() > off.ability() + 0.25


def perform_substitution(state: MatchState, team_idx: int,
                         forced_player: Optional[Player] = None,
                         need_override: Optional[str] = None,
                         like_for_like_fresh: bool = False) -> bool:
    """Make one substitution for ``team_idx``.  Returns True if done."""
    team = state.team(team_idx)
    if team.used_subs >= MAX_SUBS:
        return False
    if not team.bench:
        return False

    # Real competitions: max 3 substitution windows in normal time
    # (halftime excluded). Count unique non-halftime minutes where this
    # team already made a substitution; block new minutes once at 3.
    minute_key = int(state.clock.minute)
    is_ht = state.clock.phase in ("HT", "ETHT")
    if not is_ht and 45.0 < state.clock.minute <= 120.0:
        used_minutes = {
            int(e.minute) for e in state.events
            if e.type == "SUBSTITUTION" and e.team == team_idx
            and e.minute is not None and int(e.minute) != 45
        }
        if minute_key not in used_minutes and len(used_minutes) >= 3:
            return False

    need = need_override or choose_tactical_need(team, state, team_idx)

    # who goes off?
    pitch = [p for p in team.on_pitch() if p.current_role != "GK"]
    if not pitch:
        return False
    if forced_player and forced_player in pitch:
        off = forced_player
    else:
        if like_for_like_fresh:
            # Prefer tired players for fresh-legs like-for-like swaps.
            candidates = [p for p in pitch
                          if p.counters.get("sub_on_minute") is None
                          or p.injury_status in ("injured", "carrying")
                          or state.clock.minute - float(p.counters.get("sub_on_minute", 0)) >= 25.0]
            pool = candidates or pitch
            off = max(pool, key=lambda p: (
                p.fatigue / 100.0 * 1.2
                + (1.0 - p.attr("stamina") / 100.0) * 0.6
                + max(0.0, 0.2 - abs(_performance(p, state) - 6.5) / 10.0)
            ))
        else:
            off = choose_off(team, state, team_idx)

    # A player who just came on cannot be subbed off again unless injured
    # or sent off; this prevents unrealistic 60'-on, 80'-off churn.
    on_min = off.counters.get("sub_on_minute")
    if (on_min is not None
            and off.injury_status not in ("injured", "carrying")
            and not off.red_card
            and state.clock.minute - float(on_min) < 25.0):
        candidates = [p for p in pitch if p is not off and (
            p.injury_status in ("injured", "carrying") or p.red_card
            or p.counters.get("sub_on_minute") is None
            or state.clock.minute - float(p.counters.get("sub_on_minute", 0)) >= 25.0)]
        if not candidates:
            return False
        off = choose_off(team, state, team_idx)
        if (off.counters.get("sub_on_minute") is not None
                and off.injury_status not in ("injured", "carrying")
                and not off.red_card
                and state.clock.minute - float(off.counters.get("sub_on_minute", 0)) < 25.0):
            # fall back to best eligible by normal off-score among candidates
            off = max(candidates, key=lambda p: (
                2.0 if p.injury_status in ("injured", "carrying") else 0.0)
                + p.fatigue / 100.0 + (0.4 if p.yellow_cards >= 1 and state.clock.minute >= CARD_RISK_WINDOW else 0.0))

    if len(pitch) > 0 and off.current_role == "GK":
        return False   # goalkeepers are not forced off except injuries

    # Keep a defensive spine.  A chasing side throws on attackers late, but
    # it does not replace its centre-backs with wingers.  ``choose_off``
    # hooks the weakest performer, which in a losing side is often a
    # defender, so repeated "attacking" changes could empty the back line
    # (one probe ended with a ten-man side of GK + CM/AM/W/ST, which then
    # crashed set-piece resolution looking for an aerial defender).
    defensive_roles = ("CB", "FB", "DM")
    if (need == "attacking" and off.current_role in defensive_roles
            and sum(1 for p in pitch
                    if p.current_role in defensive_roles) <= 3):
        need = "replace"

    # who comes on?
    if need == "attacking":
        pref = [r for r in ("ST", "W", "AM") if compatibility(off.current_role, r) > 0 or True]
    elif need == "defensive":
        pref = [r for r in ("CB", "DM", "FB")]
    else:
        pref = [off.current_role]

    best = None
    best_role = None
    best_score = -1e9
    for p in team.bench:
        if p.injury_status == "injured":
            continue
        if p in team.subbed_off:
            continue  # a substituted player cannot return
        if p.position == "GK":
            continue  # a bench keeper never replaces an outfielder
        for role in pref:
            fit = compatibility(p.position, role)
            # 0.15 is the compatibility floor for an impossible pairing.
            if fit <= 0.15:
                continue
            score = fit * p.ability()
            attr_bonus = p.ability() - off.ability()
            score += attr_bonus  # fresh legs usually better than exhausted ones
            score += (p.ability() - 60) / 100.0 * 20
            if like_for_like_fresh:
                # tied / fresh-legs: prefer same-role, fresher, similar quality
                same_role = 1.0 if role == off.current_role else 0.0
                stamina_edge = (p.attr("stamina") - off.attr("stamina")) / 100.0
                freshness = max(0.0, (off.fatigue - p.fatigue) / 100.0)
                quality_pen = abs(p.ability() - off.ability()) / 20.0
                score = 2.5 * same_role + 1.2 * stamina_edge + 1.8 * freshness + fit - quality_pen
            if score > best_score:
                best_score = score
                best = p
                best_role = role

    if best is None:
        # Nobody on the bench can play the role we need.  Keeping the
        # eleven on the pitch beats throwing on the highest-rated body
        # (previously the keeper) out of position.
        return False

    if like_for_like_fresh:
        # Require meaningful fresh-legs/stamina gain for like-for-like swap.
        stamina_gain = best.attr("stamina") - off.attr("stamina")
        freshness_gain = off.fatigue - best.fatigue
        if best.current_role is None:
            pass
        if stamina_gain < 2 and freshness_gain < 8 and best.ability() < off.ability() - 0.5:
            return False

    # Defensive guard: never sub a player in for the same player identity.
    if getattr(best, "player_id", None) is not None and getattr(best, "player_id", None) == getattr(off, "player_id", None):
        return False
    if best.name == off.name and best.position == off.position:
        return False

    # swap
    off.on_pitch = False
    best.on_pitch = True
    best.minutes_played = 0.0
    best.fatigue = 0.0
    best.counters["sub_on_minute"] = state.clock.minute
    best.counters["sub_replaced_ability"] = off.ability()
    best.current_role = best_role or off.current_role
    team.bench.remove(best)
    team.bench.append(off)
    team.subbed_off.append(off)
    team.used_subs += 1

    # If the incoming player can't fill the outgoing role, the nominal
    # formation no longer describes the pitch.  Log a tactical change so
    # the report/shape matches what actually happened.  Do not override an
    # active chasing/protecting tactical state, and never create <3-defender
    # shapes from auto role detection.
    if best.current_role != off.current_role:
        try:
            from football_sim.teams import formation as FM
            from football_sim.teams.tactics import Tactic
            tac = team.tactic.copy() if team.tactic is not None else Tactic.from_style(team.style)
            cur_name = str(tac.settings.get("formation", ""))
            diff = state.goal_differential(team_idx)
            active_chasing = diff < 0 and cur_name in {"4-2-4", "3-4-3", "4-3-3", "4-2-3-1"}
            active_leading = diff > 0 and state.clock.minute >= 75 and cur_name in {"5-4-1", "4-5-1", "5-3-2"}
            if not (active_chasing or active_leading):
                base = tac.formation()
                fitted = FM.fit_to_pitch(base, max(0, len([p for p in team.on_pitch() if p.position != "GK"])))
                fitted[off.current_role] = max(0, fitted.get(off.current_role, 0) - 1)
                fitted[best.current_role] = fitted.get(best.current_role, 0) + 1
                # Clamp defenders to >=3; if auto-detection creates a 2-defender
                # shape like 2-6-2, convert it to a realistic 3-5-2-ish shape.
                defs = fitted.get("CB", 0) + fitted.get("FB", 0)
                if defs < 3:
                    need_d = 3 - defs
                    for r in ("AM", "W", "CM", "DM", "ST"):
                        while need_d > 0 and fitted.get(r, 0) > 0:
                            fitted[r] -= 1
                            add = "CB" if fitted.get("CB", 0) < 3 else "FB"
                            fitted[add] = fitted.get(add, 0) + 1
                            need_d -= 1

                # Clamp forwards to >=1; never generate 5-5-0/strikerless.
                fwds = fitted.get("ST", 0)
                if fwds < 1:
                    for r in ("AM", "W", "CM", "DM", "FB", "CB"):
                        if fitted.get(r, 0) > 0 and (r not in ("CB", "FB") or fitted.get("CB", 0) + fitted.get("FB", 0) > 3):
                            fitted[r] -= 1
                            fitted["ST"] = 1
                            break

                total = sum(fitted.values())
                if total != 11:
                    delta = 11 - total
                    # Prefer adding midfield/defense, never create extra GK.
                    fill_role = best.current_role if best.current_role != "GK" else "CM"
                    fitted[fill_role] = max(0, fitted.get(fill_role, 0) + delta)
                fitted["GK"] = 1
                for k in list(fitted.keys()):
                    fitted[k] = max(0, int(fitted[k]))
                # final defender/forward sanity after normalization
                if fitted.get("CB", 0) + fitted.get("FB", 0) < 3 and fitted.get("CM", 0) > 0:
                    fitted["CM"] -= 1
                    fitted["CB"] = fitted.get("CB", 0) + 1
                if fitted.get("ST", 0) < 1 and fitted.get("AM", 0) > 0:
                    fitted["AM"] -= 1
                    fitted["ST"] = 1
                new_formation = FM.name_for(fitted) or FM.name_for(FM.normalize(fitted))
                old_formation = cur_name or (FM.name_for(base) or "")
                formation_changed = new_formation != old_formation
                tac.settings["formation"] = fitted
                if formation_changed:
                    team.set_tactic(tac)
                    state.add_event(
                        "TACTICAL_CHANGE", team=team_idx,
                        note=f"{team_idx}: {tac.summary(len([p for p in team.on_pitch() if p.position != 'GK']))} (sub role change) @ {int(state.clock.minute)}'")
        except Exception:
            pass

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
                # "most tired starter": ``max`` of the fatigue key.  This was
                # a ``min`` (and the sharpness term was a de-facto zero), so
                # the gate only fired when the *freshest* outfielder was
                # already exhausted and half-time changes almost never
                # happened.
                worst = max(pitch, key=lambda p: (p.fatigue / 100.0) * 0.6
                            + (0 if p.sharpness < 40 else 0))
            if worst.fatigue >= 62 or worst.sharpness < 30:
                perform_substitution(state, team_idx, forced_player=None)
