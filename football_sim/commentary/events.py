"""Per-event commentary ("tick") generation (section 40 of the blueprint).

Turns a raw :class:`Event` into one line of commentary, using the template
pools and a bit of match context (score, minute, teams).  The generator
(:mod:`~.generator`) decides which events are worth mentioning; this module
decides *how* they are phrased.
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

from football_sim.core.events import Event
from football_sim.core.clock import minute_label
from football_sim.core.match_state import MatchState
from football_sim.commentary import templates as T


def _team_name(state: MatchState, idx: Optional[int]) -> str:
    if idx is None:
        return ""
    return state.team(idx).name


def _other(state: MatchState, idx: int) -> str:
    return _team_name(state, 1 - idx)


def _bind(template: str, state: MatchState, e: Event, score: Optional[Tuple[int, int]]) -> str:
    sp = score if score is not None else (state.score[0], state.score[1])
    score_s = f"{sp[0]}-{sp[1]}"
    player = e.player or "They"
    shot = _shot_word(e)
    zone = _zone_text(e)
    return template.format(player=player, team=_team_name(state, e.team),
                           other=_other(state, e.team or 0),
                           assist=e.secondary or "", xg=e.xg or 0.0,
                           score=score_s, shot=shot, zone=zone)


def _shot_word(e: Event) -> str:
    note = e.note or ""
    if "head" in note or e.outcome == "header":
        return "header"
    if note.startswith("long_shot") or "long_shot" in note:
        return "long-range strike"
    if note.startswith("set_piece"):
        return "set-piece strike"
    return "shot"


def _zone_text(e: Event) -> str:
    note = e.note or ""
    import re
    m = re.search(r"d=(\d+)m", note)
    if not m:
        return ""
    d = int(m.group(1))
    if d <= 8:
        return "right in front of goal"
    if d <= 14:
        return "inside the box"
    if d <= 18:
        return "just outside the box"
    return "from distance"


def _pick(pool) -> str:
    return random.choice(pool)


def tick(state: MatchState, e: Event,
         score: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """Return a commentary line for ``e``, or None if not commentable.

    ``score`` overrides ``state.score`` (e.g. running score during a live
    feed); otherwise the final scoreline is used.
    """
    t = e.type
    if t == "PENALTY_GOAL":
        return _minute_prefix(e) + _bind(_pick(T.PENALTY_GOAL_POOL), state, e, score)
    if t == "GOAL":
        # An own goal is logged for the side that benefits, but ``player`` is
        # the defender who put it in his own net.  Without this branch the
        # GOAL_POOL celebrated him as {team}'s scorer.
        if "own_goal" in (e.note or ""):
            return _minute_prefix(e) + _bind(_pick(T.OWN_GOAL_POOL), state, e, score)
        if e.secondary and e.secondary != e.player:
            return _minute_prefix(e) + _bind(_pick(T.GOAL_WITH_ASSIST), state, e, score)
        return _minute_prefix(e) + _bind(_pick(T.GOAL_POOL), state, e, score)
    if t == "PENALTY_AWARD":
        return _minute_prefix(e) + _bind(_pick(T.PENALTY_AWARD_POOL), state, e, score)
    if t == "PENALTY_MISS":
        return _minute_prefix(e) + _bind(_pick(T.PENALTY_MISS_POOL), state, e, score)
    if t == "PENALTY_SAVED":
        return _minute_prefix(e) + _bind(_pick(T.PENALTY_SAVED_POOL), state, e, score)
    if t == "SAVE" and (e.xg or 0.0) >= 0.15:
        return _minute_prefix(e) + _bind(_pick(T.SAVE_BIG_POOL), state, e, score)
    if t == "POST":
        return _minute_prefix(e) + _bind(_pick(T.POST_POOL), state, e, score)
    if t == "MISS" and (e.xg or 0.0) >= 0.15:
        return _minute_prefix(e) + _bind(_pick(T.MISS_BIG_POOL), state, e, score)
    if t == "YELLOW":
        return _minute_prefix(e) + _bind(_pick(T.CARD_YELLOW_POOL), state, e, score)
    if t == "RED":
        return _minute_prefix(e) + _bind(_pick(T.CARD_RED_POOL), state, e, score)
    if t == "VAR_OVERTURN":
        if "penalty" in (e.note or ""):
            return _minute_prefix(e) + _bind(_pick(T.VAR_PENALTY_POOL), state, e, score)
        return _minute_prefix(e) + _bind(_pick(T.VAR_GOAL_POOL), state, e, score)
    if t == "VAR_CHECK" and ("goal" in (e.note or "") or "hand" in (e.note or "")):
        # A review is logged the moment the referee is called to the screen,
        # *before* the decision.  Announcing "the goal stands" here meant an
        # overturned goal was called standing and then ruled out on the
        # next line.  Only say it stands when that is the recorded outcome;
        # when it is overturned the VAR_OVERTURN line tells the story.
        if e.data.get("overturn"):
            return None
        return _minute_prefix(e) + _bind(_pick(T.VAR_STANDING_POOL), state, e, score)
    if t == "INJURY":
        return _minute_prefix(e) + _bind(_pick(T.INJURY_POOL), state, e, score)
    if t == "SUBSTITUTION":
        return _minute_prefix(e) + _bind(_pick(T.SUBSTITUTION_POOL), state, e, score)
    if t == "THROUGH_BALL" and e.outcome == "defence_split":
        return _minute_prefix(e) + _bind(_pick(T.THROUGH_BALL_POOL), state, e, score)
    if t == "CROSS" and e.outcome == "completed":
        return _minute_prefix(e) + _bind(_pick(T.CROSS_BIG_POOL), state, e, score)
    if t == "MATCH_CHARACTER":
        note = (e.note or "").strip()
        if not note:
            return None
        # The opening label is logged at kickoff solely to seed the
        # timeline; nothing has "turned" yet, and the raw label leaked as
        # "0' The match has turned: OPEN."
        if (e.minute or 0.0) <= 0.5:
            return None
        low = note.lower()
        if low.endswith(" control") and e.team in (0, 1):
            return _minute_prefix(e) + (
                f"{state.team(e.team).name} are controlling the game.")
        prose = {
            "open": "The game is opening up.",
            "one-sided": "The contest is becoming one-sided.",
            "chaotic": "It is turning into a chaotic contest.",
            "defensive": "Both sides are sitting deep.",
            "counterattacking": "The game is being played on the counter.",
            "end-to-end": "It is end to end now.",
        }.get(low)
        if prose:
            return _minute_prefix(e) + prose
        return None
    return None


def _minute_prefix(e: Event) -> str:
    return f"{minute_label(e.minute)} "


def minute_marker(e: Event) -> str:
    return f"[{int(e.minute)}]"