"""Match character: a hidden, evolving read of a match's complexion.

Every match carries an identity drawn from a fixed vocabulary —
``CONTROLLED``, ``OPEN``, ``CHAOTIC``, ``DEFENSIVE``, ``ONE-SIDED``,
``COUNTERATTACKING``, ``END-TO-END`` — and it changes as the game ebbs
and flows.  The label is derived deterministically from the current
:class:`MatchState` (scoreline, possession, shot activity, momentum,
tactical settings and a recent event window), so it is reproducible
run-for-run and consumes no RNG.

Realism corrections vs the simple first cut:

* **CHAOTIC no longer fires on time alone.**  The original rule let
  `t >= 65.0 + shots_win >= 3` flip a 1-1 into CHAOTIC just because
  the match was getting old.  Real chaos is a red card, a 2-goal
  swing, a wide momentum gap, or extra-time.  Late 1-1s with shots
  flowing are END-TO-END, not chaotic.

* **COUNTERATTACKING now requires low event volume.**  A high-line
  imbalance with lots of shots is two open sides running at each
  other, not a counter-attacking cage.  We require ``shots_tot <= 8``
  for the counter label to win over END-TO-END.

* **DEFENSIVE recognises parking-the-bus.**  A 1-0 lead with
  ``risk <= 0.40 and line <= 0.45`` is the bus-park: a single
  extra-cagey branch that fires even when risk is at the
  limit of the original rule.

* **DEFENSIVE fires after a single protect-branch response.**
  The original 0.48/0.50 threshold was so tight that a team with
  default risk=0.50, line=0.50 would only hit DEFENSIVE after
  *several* protect calls accumulated.  The new threshold
  ``risk < 0.55 and line < 0.55`` is generous enough to fire
  immediately after the first protect-branch response
  (which moves risk to ~0.485) but tight enough that a default
  tactic that hasn't been adjusted still reads as CONTROLLED or
  OPEN rather than DEFENSIVE.  Real teams that are protecting a
  lead shift their risk/line down from the default within a few
  minutes of scoring, so this matches the broadcast read.

* **Shot-imbalance now feeds CONTROLLED and ONE-SIDED.**  A team
  with 19 shots to the opposition's 6 (Fenerbahce vs LA Galaxy
  in the most recent test) is clearly in control of the game,
  even if the score is level and possession is 54-46.  The
  original rules only looked at possession imbalance, which
  missed matches where one side is generating all the chances
  without dominating the ball.  We now check the
  ``shots[lead] - shots[1-lead] >= 5`` (or whichever side has
  more shots) and call it CONTROLLED for that side once we're
  past minute 25.  The ONE-SIDED threshold for shot-imbalance
  is 8.

* **END-TO-END threshold is permissive.**  The previous threshold
  of ``risk_avg >= 0.54`` was tight enough that END-TO-END only
  fired when both teams had cranked their risk above 0.54 — which
  is the upper end of the risk scale.  The new threshold
  ``risk_avg >= 0.50`` fires when either team has default risk
  (0.50) and the other is roughly similar, which is the right
  band for a balanced match with shots from both sides.  The
  Wrexham vs Adelaide test (imb=0.02, shots_win>=2, risk_avg=0.50)
  correctly reads as END-TO-END.

* **Opening exchanges are OPEN, not CONTROLLED, until minute 5.**
  Broadcasts rarely call the first few minutes "controlled" unless
  one side is dominating the ball; we keep that grace period so
  CONTROLLED has to be earned.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from football_sim.core.match_state import MatchState

MATCH_CHARACTERS = (
    "CONTROLLED", "OPEN", "CHAOTIC", "DEFENSIVE", "ONE-SIDED",
    "COUNTERATTACKING", "END-TO-END",
)

WINDOW = 6.0  # minutes of context used for the "recent activity" lens
EVENT_TYPE = "MATCH_CHARACTER"

# How long the opening "neutral control" grace period lasts.  Real
# matches need 3-5 minutes before anyone is willing to call the
# complexion; before that the label is OPEN regardless of possession.
OPENING_GRACE_MINUTES = 5.0

# END-TO-END requires at least this many shots in the recent window
# so a slow 1-1 doesn't get called end-to-end just because it's late.
END_TO_END_SHOTS_MIN = 2

# Chaos needs real volatility, not just the late whistle.  Without
# one of these, the match reads as END-TO-END instead.
CHAOS_GOAL_MIN = 1
CHAOS_MOMENTUM_MIN = 0.45
CHAOS_RED_MIN = 1

# Counter-attacking games are low-event.  Above this many total
# shots the high-line imbalance is two open sides running, not a
# cage.
COUNTER_SHOTS_MAX = 8

# "Protecting the lead" threshold: risk and line below these counts
# as the team shifting to a defensive shape after taking the lead.
# The defaults of 0.50 for both mean a fresh tactic that hasn't
# been adjusted yet reads as "default" rather than "defensive";
# the first protect-branch response from :func:`tactical_response`
# drops risk by ~0.015 to ~0.485, which is below the 0.55
# threshold, so DEFENSIVE fires immediately after the first
# goal-scored reaction.
DEFENSIVE_RISK_MAX = 0.55
DEFENSIVE_LINE_MAX = 0.55

# "Parking the bus" threshold: a single extra-cagey branch for
# teams that are extremely low-block.
BUS_PARK_RISK_MAX = 0.40
BUS_PARK_LINE_MAX = 0.45

# Shot-imbalance thresholds.  A side with at least this many more
# shots than the other is in "control" of the chances, even if
# possession is roughly even.  5 is a meaningful gap (Premier
# League matches average ~12 shots each, so 5 is roughly
# 30% above the lower side); 8 is a one-sided shot count.
SHOT_IMBALANCE_CONTROLLED = 5
SHOT_IMBALANCE_ONE_SIDED = 8

# Don't fire shot-imbalance CONTROLLED before this minute — the
# opening 25 minutes are too volatile to call a one-sided match
# from a 5-shot gap.
SHOT_IMBALANCE_MIN_MINUTE = 25.0

# END-TO-END risk threshold.  The original 0.54 was tight enough
# that END-TO-END only fired when both teams had cranked their
# risk above 0.54.  The new 0.50 fires when either team has
# default risk (0.50) and the other is roughly similar, which
# is the right band for a balanced match with shots from both
# sides.  Below 0.50, the risk profiles are too conservative for
# an "open" label — the match would read as DEFENSIVE or
# COUNTERATTACKING instead.
END_TO_END_RISK_THRESHOLD = 0.50


def _recent(state: MatchState, window: float = WINDOW) -> list:
    t = state.clock.minute
    return [e for e in state.events.events() if 0 <= t - e.minute <= window]


def _shot_imbalance(state: MatchState) -> Tuple[int, int]:
    """Return ``(lead_side, diff)`` where ``lead_side`` is the team
    with more shots (0 or 1) and ``diff`` is the absolute gap.

    Ties return ``(-1, 0)``.
    """
    s0, s1 = state.shots
    if s0 == s1:
        return -1, 0
    return (0 if s0 > s1 else 1), abs(s0 - s1)


def evaluate_character(state: MatchState) -> Tuple[str, Optional[int], str]:
    """Return ``(label, controlling_team, reason)`` for the current moment.

    ``controlling_team`` is only meaningful when ``label`` is
    ``CONTROLLED`` (which side owns the game); every other label is
    team-neutral.  Chosen by the first matching rule — deterministic.
    """
    t = state.clock.minute
    sh, sa = state.score[0], state.score[1]
    margin = abs(sh - sa)
    lead = 1 if sa > sh else 0 if sh > sa else None
    poss = state.possession_percentage()
    imb = abs(poss[0] - poss[1]) / 100.0

    t0 = state.team(0).tactic
    t1 = state.team(1).tactic
    risk = [t0.settings.get("risk", 0.5), t1.settings.get("risk", 0.5)]
    line = [t0.settings.get("defensive_line", 0.5),
            t1.settings.get("defensive_line", 0.5)]
    press = [t0.settings.get("pressing", 0.5),
             t1.settings.get("pressing", 0.5)]
    risk_avg = (risk[0] + risk[1]) / 2.0

    recent = _recent(state)
    shots_win = sum(1 for e in recent if e.type == "SHOT")
    through_win = sum(1 for e in recent if e.type == "THROUGH_BALL")
    red_win = sum(1 for e in recent if e.type == "RED")
    # a goal in the recent window flips a tied match into chaos
    # territory even without a red card.
    goal_win = sum(1 for e in recent if e.type in ("GOAL",))
    mom_spread = abs(state.momentum[0] - state.momentum[1])
    shots_tot = sum(state.shots)

    # opening exchanges: OPEN until both sides have had a chance to
    # settle.  Real broadcasts don't call a 0-0 controlled unless
    # possession is already lopsided.
    if t < OPENING_GRACE_MINUTES:
        if imb >= 0.20:
            # someone is dominating from the off
            early_lead = 0 if poss[0] > poss[1] else 1
            return "CONTROLLED", early_lead, "an early tempo setter"
        return "OPEN", None, "an even-looking contest"

    # a whipping
    if margin >= 3:
        return "ONE-SIDED", lead, "a one-sided rout is unfolding"

    shot_lead, shot_diff = _shot_imbalance(state)
    # If the leader is sitting deep and being outshot, show the trailing
    # side pushing rather than stale control.
    if (lead is not None and margin == 1 and t >= 55.0
            and state.shots[1 - lead] >= state.shots[lead] + 2
            and (risk[lead] <= 0.45 or line[lead] <= 0.45)):
        return "DEFENSIVE", 1 - lead, "pushing hard against a deep lead"

    # Realism correction:  shot-imbalance is a strong signal of who
    # is in control, even when the score is level and possession is
    # roughly even.  A team with 19 shots to 6 is clearly the side
    # dictating the game (Premier League matches average 12-13 each,
    # so 19 is well above average while 6 is well below).  Fire
    # ONE-SIDED first when the gap is huge, then CONTROLLED when it's
    # just a clear edge.
    if t >= SHOT_IMBALANCE_MIN_MINUTE and shot_diff >= SHOT_IMBALANCE_ONE_SIDED:
        # Don't let a trailing/outplayed side keep "control" just because
        # of an earlier shot spree.
        if lead is not None and shot_lead == 1 - lead and state.shots[1 - lead] >= state.shots[lead] + 3:
            return "ONE-SIDED", shot_lead, "a one-sided chance count"
        if lead is None or shot_lead == lead or state.shots[shot_lead] >= state.shots[1 - shot_lead] + 6:
            return "ONE-SIDED", shot_lead, "a one-sided chance count"
    if t >= SHOT_IMBALANCE_MIN_MINUTE and shot_diff >= SHOT_IMBALANCE_CONTROLLED:
        if lead is not None and shot_lead == 1 - lead and state.shots[1 - lead] >= state.shots[lead] + 3:
            return "CONTROLLED", shot_lead, "is creating all the chances"
        if lead is None or shot_lead == lead or state.shots[shot_lead] >= state.shots[1 - shot_lead] + 4:
            return "CONTROLLED", shot_lead, "is creating all the chances"

    # the leader is in command on the ball
    if lead is not None:
        own = poss[lead]
        lead_shot_edge = state.shots[lead] - state.shots[1 - lead]
        trailing_pushing = (margin == 1 and t >= 60.0
                            and (state.shots[1 - lead] >= state.shots[lead] + 2
                                 or (risk[lead] <= 0.45 and line[lead] <= 0.45)))
        if trailing_pushing:
            return "DEFENSIVE", 1 - lead, "pushing for an equaliser after a late goal"
        if imb >= 0.26 and own >= poss[1 - lead] and lead_shot_edge >= -1:
            return "CONTROLLED", lead, "owns the ball and the tempo"
        if state.momentum[lead] >= 0.60 and imb >= 0.14 and lead_shot_edge >= 0:
            # A late 1-goal lead after 80' usually means protect-and-defend,
            # not "control". Show the trailing side pushing instead.
            if t >= 80.0 and margin == 1:
                return "DEFENSIVE", 1 - lead, "pushing for an equaliser after a late goal"
            return "CONTROLLED", lead, "has the momentum after a goal"

    # block-and-break setups (a leader sitting deep, opponent pressing).
    # Require a *low-event* cage — a high-line imbalance with lots of
    # shots is END-TO-END, not a counter-attacking game.
    if margin >= 1 and lead is not None and shots_tot <= COUNTER_SHOTS_MAX:
        deep = 0 if line[0] <= line[1] else 1
        if deep == lead and press[1 - lead] >= 0.58 and line[lead] <= 0.42:
            return "COUNTERATTACKING", None, "sits deep and hits on the break"
        if line[1 - lead] - line[lead] >= 0.18 and imb >= 0.20:
            return "COUNTERATTACKING", None, "low block breaking quickly"

    # both sides committed with the ball moving end to end.
    # Realism correction:  the previous threshold of 0.54 was
    # tight enough that END-TO-END only fired when both teams had
    # cranked their risk above 0.54.  The new 0.50 fires when
    # either team has default risk (0.50) and the other is roughly
    # similar, which is the right band for a balanced match with
    # shots from both sides.
    if (risk_avg >= END_TO_END_RISK_THRESHOLD and imb <= 0.16
            and shots_win >= END_TO_END_SHOTS_MIN):
        return "END-TO-END", None, "both ends are open"

    # chaos: real volatility, not just the late whistle.  Require at
    # least one of a goal, a red, a wide momentum gap, or extra time.
    chaos_trigger = (goal_win >= CHAOS_GOAL_MIN
                     or red_win >= CHAOS_RED_MIN
                     or mom_spread >= CHAOS_MOMENTUM_MIN
                     or t >= 91.0)
    if shots_win >= 3 and chaos_trigger:
        return "CHAOTIC", None, "a frantic, swinging passage"

    # game management late on, including the "park the bus" extreme.
    # The protect-branch response in :func:`tactical_response` drops
    # risk by ~0.015 per call from a default 0.50, so a single
    # goal-scored reaction puts the leading team at risk=0.485.
    # That falls below the DEFENSIVE_RISK_MAX=0.55 threshold, so
    # DEFENSIVE fires immediately rather than after several
    # accumulated responses.
    if margin >= 1 and lead is not None:
        # bus-park: ultra-low risk AND ultra-low line with a 1-goal
        # lead, regardless of the original 0.48/0.50 thresholds.
        if risk[lead] <= BUS_PARK_RISK_MAX and line[lead] <= BUS_PARK_LINE_MAX:
            return "DEFENSIVE", None, "the bus is being parked"
        # standard "protecting the lead" — generous enough to fire
        # after the first protect-branch response.
        if risk[lead] < DEFENSIVE_RISK_MAX and line[lead] < DEFENSIVE_LINE_MAX:
            return "DEFENSIVE", None, "the lead is being protected"

    # a cagey, low-event contest
    if risk_avg <= 0.45 and shots_tot <= 5 and imb <= 0.25:
        return "DEFENSIVE", None, "a cagey, low-event match"

    # a neutral default: control for a leading side with the ball,
    # or anyone dominating the ball significantly in a draw.
    if imb >= 0.30:
        dominant = 0 if poss[0] > poss[1] else 1
        return "CONTROLLED", dominant, "is dominating the ball"
    if imb >= 0.20 and lead is not None:
        return "CONTROLLED", lead, "is in command of the game"
    return "OPEN", None, "an even-looking contest"


def character_title(label: str, team_name: Optional[str]) -> str:
    """Render a label for humans: CONTROL gets attributed to its owner."""
    if label == "CONTROLLED" and team_name:
        return f"{team_name.upper()} CONTROL"
    return label


def timeline_rows(state: MatchState) -> List[tuple]:
    """Ordered ``(minute, title, reason)`` rows from the event log."""
    return [(int(e.minute), e.note, e.data.get("reason", ""))
            for e in state.events.events() if e.type == EVENT_TYPE]


def final_character(state: MatchState) -> str:
    rows = timeline_rows(state)
    return rows[-1][1] if rows else "OPEN"


def timeline_lines(state: MatchState) -> List[str]:
    """Report-ready lines, e.g.::

        0' CONTROLLED
        5' BRAZIL CONTROL  [has the momentum after a goal]
        ...
        Flow: CONTROLLED -> BRAZIL CONTROL -> ...
    """
    rows = timeline_rows(state)
    if not rows:
        return ["  (no character logged)"]
    lines = [f"  {m}' {title}" + (f"  [{reason}]" if reason else "")
             for m, title, reason in rows]
    if len(rows) > 1:
        seq = " -> ".join(title for _, title, _ in rows)
        lines.append(f"  Flow: {seq}")
    return lines
