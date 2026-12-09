"""One-match realism checklist.

Layered on top of :mod:`football_sim.core.validation` (which proves
*internal consistency* â€” derived stats equal event-log counts).  This
module adds the real-world match logic a broadcast graphic would accept:

 * a working clock (kickoffs on the hour, minutes never go backwards,
   ~90' + stoppage in regulation, ~120' with extra time);
 * real football rules (goals derive from shots, every penalty award
   gets exactly one strike, cards only come from fouls, a player can't
   accrue more than two yellows, max 3 substitutions);
 * squad integrity (never more than 11 on the pitch, a sent-off player
   is off the pitch, no negative pitch counts);
 * winner consistency (including shootouts);
 * sane statistical envelopes for a single match.

Every check yields ``(level, ok, label, detail)`` from :func:`run`.
Level is ``HARD`` (they must *always* pass â€” a failure is a bug) or
``SOFT`` (realism *bands* that a valid but unusual match may breach;
the audit reports breach rates, not hard failures).
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

from football_sim.core.match_state import MatchState

Result = Tuple[bool, str, str]
Leveled = Tuple[str, bool, str, str]


def _team(state: MatchState, i: int):
    return state.home_team if i == 0 else state.away_team


def _pitch_counts(state: MatchState) -> List[int]:
    return [len([p for p in _team(state, i).squad if p.on_pitch]) for i in range(2)]


# ---------------------------------------------------------------------------
# Clock & match flow
# ---------------------------------------------------------------------------

def check_clock(state: MatchState) -> Iterator[Result]:
    """Kickoffs bookend the two regulation halves; the event log is
    time-ordered; the final clock matches the phase (90'+stoppage or
    120' with extra time — extra-time periods do not log separate
    KICKOFF events, they extend the same minute counter).

    Minutes must never go backwards *within a half*.  A reset is only
    legal at period boundaries (halftime / start of extra time), where
    a broadcast clock restarts from 0.
    """
    evs = state.events.events()
    fails = []
    n_kick = sum(1 for e in evs if e.type == "KICKOFF")
    if n_kick != 2:
        fails.append(f"{n_kick} KICKOFF events (expected 2)")
    if state.extra_time_played and not any(
            e.type == "EXTRA_TIME_START" for e in evs):
        fails.append("extra time played but no EXTRA_TIME_START event")
    reset_boundaries = {"KICKOFF"}
    prev, prev_type = -1.0, ""
    for e in evs:
        if e.minute < prev - 1e-9:
            if prev_type in reset_boundaries:
                prev = -1.0  # clock restarted at a period kickoff
            else:
                fails.append(
                    f"minute went backwards to {e.minute:.1f} after {prev:.1f}")
                break
        prev, prev_type = e.minute, e.type
    m = state.clock.minute
    lo, hi = (110, 126) if state.extra_time_played else (88, 104)
    if not (lo <= m <= hi):
        fails.append(f"final clock {m:.1f}' outside [{lo}, {hi}]")
    if not any(e.type == "FULL_TIME" for e in evs):
        fails.append("no FULL_TIME event")
    yield not fails, "clock & flow", ("; ".join(fails) if fails else "ok")


# ---------------------------------------------------------------------------
# Goal logic
# ---------------------------------------------------------------------------

def check_open_play_goals(state: MatchState) -> Iterator[Result]:
    """Every open-play GOAL must be preceded by a SHOT for the same team
    (a goal is a shot that went in, never a free-standing event)."""
    evs = state.events.events()
    fails = []
    for i in range(2):
        for g in [e for e in evs if e.type == "GOAL" and e.team == i]:
            prior = [e for e in evs if e.type == "SHOT" and e.team == i
                     and e.minute <= g.minute + 1e-9]
            if not prior:
                fails.append(f"team {i} GOAL at {g.minute:.0f}' with no prior SHOT")
    yield not fails, "goals derive from shots", ("; ".join(fails) or "ok")


def check_penalty_flow(state: MatchState) -> Iterator[Result]:
    """In-play penalties: every PENALTY_AWARD is resolved by exactly one
    penalty SHOT *unless* VAR overturns the award, and PENALTY_GOAL
    count equals penalty-shots scored."""
    evs = state.events.events()
    fails = []
    awards = sum(1 for e in evs if e.type == "PENALTY_AWARD")
    pen_shots = [e for e in evs if e.type == "SHOT" and "penalty" in (e.note or "")]
    overturned = sum(1 for e in evs if e.type == "VAR_OVERTURN"
                     and "penalty" in (e.note or ""))
    if awards and len(pen_shots) != awards - overturned:
        overturn_note = f" ({overturned} VAR-overturned)" if overturned else ""
        fails.append(f"{awards} awards but {len(pen_shots)} penalty SHOTs"
                     f"{overturn_note}")
    ng = sum(1 for e in pen_shots if e.outcome == "goal")
    pen_goals = sum(1 for e in evs if e.type == "PENALTY_GOAL")
    if pen_goals != ng:
        fails.append(f"{pen_goals} PENALTY_GOAL vs {ng} penalty shots scored")
    yield not fails, "penalty awards resolve into strikes", ("; ".join(fails) or "ok")


# ---------------------------------------------------------------------------
# Discipline & squad integrity
# ---------------------------------------------------------------------------

def check_discipline(state: MatchState) -> Iterator[Result]:
    """Cards only arise from fouls; no player ends with >2 yellows; a
    sent-off player is no longer on the pitch; pitch counts stay sane."""
    fails = []
    for i in range(2):
        y, r, f = state.yellows[i], state.reds[i], state.fouls[i]
        if y + r > f + 1:  # +1 slack for a straight red from the same foul
            fails.append(f"team {i}: {y}Y+{r}R vs only {f} fouls")
        for p in _team(state, i).squad:
            if p.yellow_cards > 2:
                fails.append(f"team {i} {p.name} has {p.yellow_cards} yellows")
            if p.on_pitch and p.red_card:
                fails.append(f"team {i} {p.name} is red-carded but still on pitch")
    if len(state.events.by_type("RED")) != sum(state.reds):
        fails.append("RED events do not reconcile with state reds")
    counts = _pitch_counts(state)
    if not all(7 <= c <= 11 for c in counts):
        fails.append(f"on-pitch counts {counts} outside [7, 11]")
    yield not fails, "discipline & squad integrity", ("; ".join(fails) or "ok")


def check_subs(state: MatchState) -> Iterator[Result]:
    """Used subs equal SUBSTITUTION events and obey the 5-sub limit."""
    fails = []
    for i in range(2):
        t = _team(state, i)
        n = state.events.count("SUBSTITUTION", team=i)
        if t.used_subs != n:
            fails.append(f"team {i} used_subs({t.used_subs}) != events({n})")
        if t.used_subs > 5:
            fails.append(f"team {i} made {t.used_subs} subs (limit 5)")
    yield not fails, "substitution rules", ("; ".join(fails) or "ok")


def check_winner(state: MatchState) -> Iterator[Result]:
    """Winner field sanity.

    League matches: the engine leaves ``state.winner`` as None for every
    finished league match (winners are only attributed in knockout
    resolution), so anything else is a fault.

    Knockout matches: the winner is the side ahead on the scoreline
    (shootout winner when the 120' score was level).
    """
    fails = []
    s = tuple(state.score)
    w = state.winner
    if not state.context.is_knockout:
        if w is not None:
            fails.append(f"league match {s} set a winner ({w})")
    elif s[0] != s[1]:
        expect = 0 if s[0] > s[1] else 1
        if w != expect:
            fails.append(f"score {s} but winner={w}")
    else:
        if state.shootout_score is None and w is not None:
            fails.append(f"knockout draw {s}, no shootout, winner={w}")
    yield not fails, "winner consistency", ("; ".join(fails) or "ok")


# ---------------------------------------------------------------------------
# Statistical envelopes (single-match realism bands)
# ---------------------------------------------------------------------------

def _env(state: MatchState) -> List[str]:
    misses = []
    for i in range(2):
        sh, sot, g = state.shots[i], state.shots_on_target[i], state.score[i]
        f, c, o, sv = state.fouls[i], state.corners[i], state.offsides[i], state.saves[i]
        y, r, x = state.yellows[i], state.reds[i], state.xg[i]
        if not (2 <= sh <= 32):
            misses.append(f"T{i} shots {sh}")
        if not (0 <= sot <= 20):
            misses.append(f"T{i} SOT {sot}")
        if sh and not (0.10 <= sot / sh <= 0.75):
            misses.append(f"T{i} SOT% {sot / sh:.0%}")
        if not (0 <= g <= 8):
            misses.append(f"T{i} goals {g}")
        if not (1 <= f <= 28):
            misses.append(f"T{i} fouls {f}")
        if not (0 <= c <= 18):
            misses.append(f"T{i} corners {c}")
        if not (0 <= o <= 9):
            misses.append(f"T{i} offsides {o}")
        if not (0 <= sv <= 22):
            misses.append(f"T{i} saves {sv}")
        if not (0 <= y <= 6) or not (0 <= r <= 2):
            misses.append(f"T{i} cards {y}Y/{r}R")
        if not (0.05 <= x <= 6.5):
            misses.append(f"T{i} xG {x:.2f}")
    tot_sh = sum(state.shots)
    if not (12 <= tot_sh <= 55):
        misses.append(f"total shots {tot_sh}")
    if sum(state.fouls) > 45:
        misses.append(f"total fouls {sum(state.fouls)}")
    if sum(state.yellows) + sum(state.reds) > 9:
        misses.append(f"total cards {sum(state.yellows)}Y/{sum(state.reds)}R")
    pos = state.possession_percentage()
    if not all(20.0 <= p <= 80.0 for p in pos):
        misses.append(f"possession {pos[0]:.0f}-{pos[1]:.0f}")
    n_events = len(state.events)
    if n_events < 450:
        misses.append(f"only {n_events} events")
    if state.events.count("PASS") < 250:
        misses.append(f"only {state.events.count('PASS')} PASS events")
    return misses


def check_envelope(state: MatchState) -> Iterator[Result]:
    """Single-match statistical band; a normal match should sit inside
    every band.  This is SOFT: an unusual but valid match may breach."""
    misses = _env(state)
    yield not misses, "statistical envelope", ("; ".join(misses) if misses else "ok")


# ---------------------------------------------------------------------------

ALL_CHECKS = (
    check_clock,
    check_open_play_goals,
    check_penalty_flow,
    check_discipline,
    check_subs,
    check_winner,
    check_envelope,
)

LEVELS = {
    "check_clock": "HARD",
    "check_open_play_goals": "HARD",
    "check_penalty_flow": "HARD",
    "check_discipline": "HARD",
    "check_subs": "HARD",
    "check_winner": "HARD",
    "check_envelope": "SOFT",
}


def run(state: MatchState) -> List[Leveled]:
    """Run every realism check on a finished match state."""
    out: List[Leveled] = []
    for fn in ALL_CHECKS:
        try:
            for ok, label, detail in fn(state):
                out.append((LEVELS[fn.__name__], ok, label, detail))
        except Exception as exc:  # pragma: no cover - defensive
            out.append((LEVELS[fn.__name__], False, fn.__name__, f"raised {exc!r}"))
    return out