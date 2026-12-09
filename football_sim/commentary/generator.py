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
    """Return a half-time line with the *real* running score.

    Realism correction: the previous version tallied the score
    *inside* the ``if e.type == "HALF_TIME"`` branch and returned
    immediately, so the printed score was always ``0-0`` regardless
    of what had actually happened in the first half.  We now build
    the running score first, *then* format the line on the first
    HALF_TIME event we encounter.
    """
    score = [0, 0]
    disallowed = A.disallowed_goal_events(state)
    for idx, e in enumerate(state.events):
        if (e.type in ("GOAL", "PENALTY_GOAL") and e.team in (0, 1)
                and idx not in disallowed):
            score[e.team] += 1
        if e.type == "HALF_TIME":
            score_s = f"{score[0]}-{score[1]}"
            # The lead clause must follow the scoreline: a fixed pool once
            # produced "Half-time: 0-2. Deserved lead for the hosts." when
            # the *visitors* were two up.
            line = f"Half-time: {score_s}."
            if score[0] > score[1]:
                line += random.choice((
                    " Deserved lead for the hosts.",
                    " The hosts have the edge.",
                ))
            elif score[1] > score[0]:
                line += random.choice((
                    " The visitors hold a happy position.",
                    " The visitors lead at the break.",
                ))
            else:
                line += random.choice((
                    " An even first half.",
                    " All square at the break.",
                ))
            return line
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
    """Commentary text for event ``i`` using the *running* scoreline.

    Walks the log up to (and including) ``i`` to compute the score
    so the printed score always reflects the moment being described.
    The previous version had the running-score loop inside a branch
    that returned on the goal, which worked but was hard to read;
    this version makes the loop explicit and uses a single
    ``k < i+1`` range.
    """
    score = [0, 0]
    events = state.events.events()
    if i >= len(events):
        return None
    # walk up to *and* including i, counting any goals that stood.  A goal
    # chalked off by VAR is still in the log, so counting raw GOAL events
    # left every later scoreline one goal too high.
    disallowed = A.disallowed_goal_events(state)
    for k in range(i + 1):
        # The current goal is announced before its review, so it must be
        # counted in its own line; any earlier overturned goal must not be.
        if k in disallowed and k != i:
            continue
        e = events[k]
        if e.type in ("GOAL", "PENALTY_GOAL") and e.team in (0, 1):
            score[e.team] += 1
    e = events[i]
    if e.type in ("GOAL", "PENALTY_GOAL"):
        # ``score`` is the *post-goal* tally by the time we get here
        return evt.tick(state, e, score=tuple(score))
    if e.type == "THROUGH_BALL" and not _is_followed_by_shot(events, i, e.team):
        return None
    if e.type == "HALF_TIME":
        return half_time_note(state)
    if e.type == "KICKOFF" and e.minute >= 45:
        return f"The second half is underway - {score[0]}-{score[1]}."
    return evt.tick(state, e, score=tuple(score))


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
    disallowed = A.disallowed_goal_events(state)
    score = [0, 0]
    for k in range(min(idx, len(events))):
        if k in disallowed:
            continue
        e = events[k]
        if e.type in ("GOAL", "PENALTY_GOAL"):
            score[e.team or 0] += 1
    # A goal is announced before the review, so show the temporary score
    # and roll it back when the overturn lands.
    pending_disallowed: List[int] = []
    while idx < len(events):
        e = events[idx]
        if e.type in ("GOAL", "PENALTY_GOAL"):
            score[e.team or 0] += 1
            if idx in disallowed:
                pending_disallowed.append(e.team or 0)
            line = evt.tick(state, e, score=tuple(score))  # score after the goal
        elif (e.type == "VAR_OVERTURN"
              and "disallowed" in (e.note or "")
              and pending_disallowed):
            score[pending_disallowed.pop()] -= 1
            line = evt.tick(state, e, score=tuple(score))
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
    char = final_character(state)
    # The stored title shouts the internal label ("BETA ROVERS CONTROL");
    # that belongs in the timeline data, not a prose full-time report.
    if char.upper().endswith(" CONTROL"):
        owner = char[:-len(" control")]
        owner_idx = None
        for idx in range(2):
            if team_name(state, idx).upper() == owner.upper():
                owner = team_name(state, idx)
                owner_idx = idx
                break
        # A side can dominate the ball *or* the chance count and still lose.
        # "In control" would contradict the result, and "saw plenty of the
        # ball" is a lie when the possession share went the other way (a
        # 42%-58% side can still own the shot count and the CONTROL label).
        lost = (owner_idx is not None
                and state.score[owner_idx] < state.score[1 - owner_idx])
        if lost:
            if a.possession[owner_idx] > a.possession[1 - owner_idx]:
                char = f"{owner} saw plenty of the ball"
            else:
                char = f"{owner} had the better of the play"
        else:
            char = f"{owner} in control"
    else:
        char = char.lower()
    lines.append(f"  Match character: {char}")
    # a sentence on the balance of play.  Knockout ties ignore xG
    # comparison for the verdict because cup football is decided by
    # goals, not by who had more of the ball.
    diff = state.score[0] - state.score[1]
    if diff == 0:
        if state.shootout_score is not None:
            sw = state.shootout_score
            wn = 0 if sw[0] > sw[1] else 1
            verdict = (f"{team_name(state, wn)} win the shootout "
                       f"{max(sw)}-{min(sw)}.")
        elif state.context.is_knockout:
            verdict = "Cup tie still undecided - the second leg or extra time awaits."
        else:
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
        # Only players who actually appeared: an unused substitute keeps a
        # 6.0 baseline rating, which could out-rank a real, poor display.
        played = [p for p in team.squad
                  if p.on_pitch or p.minutes_played > 0.0]
        best = max(played, key=lambda p: p.counters.get("rating", 0.0),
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
    # When the sentence names the away side first, the score must be written
    # winner-first too: "Beta Rovers stun Alpha United 1-6" read as Beta 1,
    # Alpha 6 when Beta had actually won 6-1.
    wsc = s if state.score[0] > state.score[1] \
        else f"{state.score[1]}-{state.score[0]}"
    lead_h = state.score[0] > state.score[1]
    if state.shootout_score is not None:
        sw = state.shootout_score
        wn = 0 if sw[0] > sw[1] else 1
        return (f"{team_name(state, wn)} win {max(sw)}-{min(sw)} on penalties "
                f"after {s}")
    if state.extra_time_played:
        if state.score[0] == state.score[1]:
            return f"{h} and {away} still level at {s} after extra time"
        return f"{h} edge {away} {wsc} in extra time" if lead_h \
            else f"{away} edge {h} {wsc} in extra time"
    if state.score == [0, 0]:
        return f"Stalemate: {h} 0-0 {away}"
    if state.score[0] == state.score[1]:
        # Knockout ties don't "share points" — they go to extra time
        # or penalties instead.
        if state.context.is_knockout:
            return f"{h} and {away} all square at {s} - knockout continues"
        return f"{h} and {away} share the points {s}"
    return f"{h} defeat {away} {wsc}" if lead_h else f"{away} stun {h} {wsc}"
