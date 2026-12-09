"""Match clock (section 8 of the blueprint).

Time is modelled as continuous minutes.  The clock advances in possession
durations and knows about the natural match phases (half time, stoppage
time, extra time, penalty shootout).  The engine sets the moment when each
period ends (including calculated stoppage time values).
"""

from __future__ import annotations

from dataclasses import dataclass

PHASES = ("1H", "HT", "2H", "AC", "ET1", "ET2", "PENS", "FT")


@dataclass
class MatchClock:
    minute: float = 0.0            # absolute match minute
    phase: str = "1H"
    # where the current period ends (set by the engine when cutting time)
    period_end: float = 45.0
    has_overtime: bool = False

    def advance(self, minutes: float) -> None:
        self.minute += minutes

    def display(self) -> str:
        m = int(round(self.minute))
        if self.phase in ("ET1", "ET2"):
            return f"{m}' ET"
        if self.phase == "PENS":
            return "PENS"
        return f"{m}'"

    def phase_label(self) -> str:
        return {
            "1H": "First Half", "HT": "Half Time", "2H": "Second Half",
            "AC": "Added Time", "ET1": "Extra Time 1", "ET2": "Extra Time 2",
            "PENS": "Penalties", "FT": "Full Time",
        }[self.phase]


def minute_label(minute: float) -> str:
    """Event minute the way broadcasters show it.

    The clock is continuous from 0.0, so an event inside the opening
    minute (t < 1.0 -- a goal 40-50 seconds in, which happens in ~3-4%
    of matches) stores a fractional minute.  Reports used to truncate it
    with ``int()`` and print ``0'``; broadcaster convention is to show
    the opening minute as ``1'``.  Clamping the floor to 1 also agrees
    with :meth:`MatchClock.display`, which rounds those early events to
    1', while leaving every later minute exactly as it was.
    """
    return f"{max(1, int(minute or 0.0))}'"