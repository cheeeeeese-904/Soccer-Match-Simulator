"""Commentary generator (section 40 of the blueprint).

Two consumption modes:

- :func:`full_commentary` - a play-by-play script for major moments.
- :func:`live_commentary` - chunked feed for the UI / terminal mode.

Reports (intro, half-time, full-time) pull real numbers from the event log
and :mod:`football_sim.statistics.analytics`.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from football_sim.core.events import Event
from football_sim.core.match_state import MatchState
from football_sim.simulation.character import final_character
from football_sim.commentary import events as evt
from football_sim.statistics import analytics as A


def _pick(pool) -> str:
    return random.choice(pool)


def team_name(state: MatchState, idx: int) -> str:
    name = state.team(idx).name
    return name if name else f"Team {idx + 1}"


def match_intro(state: MatchState) -> str:
    h, away = team_name(state, 0), team_name(state, 1)
    c = state.context
    comp = c.competition or "friendly"
    st = ", ".join(x for x in (c.stage, c.season and f"season {c.season}") if x)
    line = f"{h} host {away} in the {comp}" + (f" ({st})" if st else "") + "."
    if c.is_knockout:
        line += " It is knockout football - no room for error."
    return line


def half_time_note(state: MatchState) -> Optional[str]:
    score = [0, 0]
    for e in state.events:
        if e.type == "HALF_TIME":
            score_s = f"{score[0]}-{score[1]}"
            return random.choice((
                "Half-time: {score}. The visitors hold a happy position.",
                "Half-time: {score}. Deserved lead for the hosts.",
                f"Half-time: {score_s}.")).format(score=score_s)
        if e.type in ("GOAL", "PENALTY_GOAL"):
            score[e.team or 0] += 1
    return None


def full_commentary(state: MatchState) -> str:
    chunks = [match_intro(state)]
    for i in range(len(state.events)):
        line = _feed_line(state, i)
        if line:
            chunks.append(line)
    final = full_time_report(state)
    return "\n".join(chunks + [final])


def _feed_line(state: MatchState, i: int) -> Optional[str]:
    """Commentary text for event ``i`` using the *running* scoreline."""
    score = [0, 0]
    events = state.events.events()
    for k in range(min(i + 1, len(events))):
        e = events[k]
        if e.type in ("GOAL", "PENALTY_GOAL"):
            if k == i:
                score[e.team or 0] += 1                      # show score *after* the goal
                return evt.tick(state, e, score=tuple(score))
            score[e.team or 0] += 1
        else:
            if k != i:
                continue
            if e.type == "THROUGH_BALL" and not _is_followed_by_shot(events, i, e.team):
                return None
            if e.type == "HALF_TIME":
                return half_time_note(state)
            if e.type == "KICKOFF" and e.minute >= 45:
                return f"The second half is underway - {score[0]}-{score[1]}."
            return evt.tick(state, e, score=tuple(score))
    return None


def _is_followed_by_shot(events, i: int, team: Optional[int], window: int = 5) -> bool:
    for e in events[i + 1:i + 1 + window]:
        if e.type == "SHOT" and e.team == team:
            return True
        if e.team not in (None, team):
            return False
    return False


def live_commentary(state: MatchState, from_index: int = 0) -> Tuple[List[str], int]:
    """Return commentary ticks for events from ``from_index`` onward."""
    lines: List[str] = []
    idx = from_index
    events = state.events.events()
    score = [0, 0]
    for k in range(min(idx, len(events))):
        e = events[k]
        if e.type in ("GOAL", "PENALTY_GOAL"):
            score[e.team or 0] += 1
    while idx < len(events):
        e = events[idx]
        if e.type in ("GOAL", "PENALTY_GOAL"):
            score[e.team or 0] += 1
            line = evt.tick(state, e, score=tuple(score))  # score after the goal
        elif e.type == "THROUGH_BALL":
            line = evt.tick(state, e, score=tuple(score)) \
                if _is_followed_by_shot(events, idx, e.team) else None
        else:
            line = evt.tick(state, e, score=tuple(score))
        if line:
            lines.append(line)
        idx += 1
    return lines, idx


def full_time_report(state: MatchState) -> str:
    a = A.analyze_match(state)
    h, away = a.teams[0], a.teams[1]
    h_name, aw_name = team_name(state, 0), team_name(state, 1)
    lines = []
    lines.append("")
    lines.append(f"FULL TIME - {h_name} {state.score[0]} {aw_name} {state.score[1]}")
    if state.extra_time_played:
        lines.append("(after extra time)")
    if state.shootout_score is not None:
        lines.append(f"  Penalties: {state.shootout_score[0]}-{state.shootout_score[1]}")
    lines.append(
        f"  Possession {a.possession[0]:.0f}%-{a.possession[1]:.0f}%  -  "
        f"xG {h.xg:.2f}-{a.teams[1].xg:.2f}  -  shots {h.shots}-{a.teams[1].shots}  -  "
        f"on target {h.shots_on_target}-{a.teams[1].shots_on_target}")
    lines.append(f"  Corners {h.corners}-{a.teams[1].corners}  -  fouls {h.fouls}-{a.teams[1].fouls}")
    lines.append(f"  Match character: {final_character(state)}")
    # a sentence on the balance of play
    diff = state.score[0] - state.score[1]
    if diff == 0:
        verdict = "A hard-earned share of the spoils." if (h.shots - away.shots) ** 2 < 9 \
            else "The pair cancel each other out - honours even."
    elif diff > 0:
        verdict = f"{h_name} deservedly take the spoils." if h.xg >= away.xg - 0.3 \
            else f"{h_name} defy the balance of play - goals win football matches."
    else:
        verdict = f"{aw_name} deservedly take the spoils." if away.xg >= h.xg - 0.3 \
            else f"{aw_name} pinch it despite the run of play."
    lines.append(f"  {verdict}")
    lines.append("")
    lines.append(_star_men(state))
    return "\n".join(lines)


def _star_men(state: MatchState) -> str:
    rows = []
    for idx in range(2):
        team = state.team(idx)
        best = max(team.squad, key=lambda p: p.counters.get("rating", 0.0),
                   default=None)
        if best and best.counters.get("rating", 0.0) > 0:
            rows.append(f"{team.name}: {best.name} "
                        f"(rating {best.counters['rating']:.1f})")
    if not rows:
        return ""
    return "Star men - " + "  -  ".join(rows)


def headline(state: MatchState) -> str:
    h, away = team_name(state, 0), team_name(state, 1)
    s = f"{state.score[0]}-{state.score[1]}"
    lead_h = state.score[0] > state.score[1]
    if state.extra_time_played:
        return f"{h} edge {away} {s} in extra time" if lead_h \
            else f"{away} edge {h} {s} in extra time"
    if state.shootout_score:
        return f"Drama on penalties as winner decided ({s})"
    if state.score == [0, 0]:
        return f"Stalemate: {h} 0-0 {away}"
    if state.score[0] == state.score[1]:
        return f"{h} and {away} share the points {s}"
    return f"{h} defeat {away} {s}" if lead_h else f"{away} stun {h} {s}"