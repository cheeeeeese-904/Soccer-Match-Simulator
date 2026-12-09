"""Event log (section 33 of the blueprint).

Every meaningful thing that happens is recorded as an :class:`Event`.
Statistics, ratings, commentary and explainability all read from this log —
nothing is invented after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

EVENT_TYPES = (
    "KICKOFF", "POSSESSION_START", "PASS", "THROUGH_BALL", "CROSS",
    "DRIBBLE", "DUEL", "TACKLE", "INTERCEPTION", "CLEARANCE", "BLOCK",
    "RECYCLE", "SHOT", "GOAL", "SAVE", "MISS", "POST", "DEFLECTED",
    "REBOUND", "SECOND_BALL", "COUNTERPRESS",
    "OFFSIDE", "FOUL", "YELLOW", "RED", "PENALTY_AWARD", "PENALTY_GOAL",
    "PENALTY_MISS", "CORNER", "FREE_KICK", "THROW_IN", "GOAL_KICK",
    "SUBSTITUTION", "INJURY", "VAR_CHECK", "TACTICAL_CHANGE",
    "HALF_TIME", "FULL_TIME", "EXTRA_TIME_START", "SHOOTOUT",
    "MATCH_CHARACTER",
)


@dataclass
class Event:
    minute: float
    type: str
    team: Optional[int] = None   # 0 = home, 1 = away, None = neutral
    player: Optional[str] = None
    secondary: Optional[str] = None
    zone: Optional[int] = None
    outcome: Optional[str] = None
    note: str = ""
    xg: Optional[float] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def display(self) -> str:
        parts = [f"{int(self.minute)}'", self.type]
        if self.team is not None:
            parts.append(["H", "A"][self.team])
        if self.player:
            parts.append(self.player)
        if self.secondary:
            parts.append(f"-> {self.secondary}")
        if self.xg is not None:
            parts.append(f"xG {self.xg:.2f}")
        if self.outcome:
            parts.append(f"[{self.outcome}]")
        if self.note:
            parts.append(f"({self.note})")
        return " ".join(parts)


# How a shot's resolution event names the outcome of the SHOT logged just
# before it.  The shot is recorded first with no outcome; the keeper's save,
# the block, the woodwork or the goal lands immediately afterwards.
SHOT_RESOLUTIONS = {
    "GOAL": "goal",
    "PENALTY_GOAL": "goal",
    "PENALTY_MISS": "missed",
    "SAVE": "saved",
    "MISS": "missed",
    "BLOCK": "block",
    "POST": "post",
    "DEFLECTED": "deflected",
}


class EventLog:
    def __init__(self) -> None:
        self._events: List[Event] = []

    def add(self, event: Event) -> Event:
        self._events.append(event)
        outcome = SHOT_RESOLUTIONS.get(event.type)
        if outcome is not None:
            # Back-fill the outcome onto the shot this event resolves, so every
            # consumer reads one source of truth instead of guessing at the
            # next event in the log.  Without this a converted big chance still
            # looks "spurned" and the block counter stays at zero.
            for prev in reversed(self._events[:-1]):
                if prev.type == "SHOT" and prev.outcome is None:
                    if abs((prev.minute or 0.0) - (event.minute or 0.0)) < 0.05:
                        prev.outcome = outcome
                    break
                if prev.type in ("PASS", "RECYCLE", "DRIBBLE", "THROUGH_BALL"):
                    break
        return event

    def add_event(self, minute, type_, team=None, player=None,
                  secondary=None, zone=None, outcome=None, note="",
                  xg=None, data=None) -> Event:
        return self.add(Event(minute=minute, type=type_, team=team, player=player,
                              secondary=secondary, zone=zone, outcome=outcome,
                              note=note, xg=xg, data=data or {}))

    def __iter__(self):
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __getitem__(self, i):
        return self._events[i]

    def events(self) -> List[Event]:
        return self._events

    def by_type(self, *types) -> List[Event]:
        return [e for e in self._events if e.type in types]

    def by_player(self, player_name: str) -> List[Event]:
        return [e for e in self._events if e.player == player_name
                or e.secondary == player_name]

    def count(self, type_: str, team: Optional[int] = None) -> int:
        n = 0
        for e in self._events:
            if e.type == type_ and (team is None or e.team == team):
                n += 1
        return n