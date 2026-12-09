"""Derived match analytics (section 34 of the blueprint).

Every number here is *derived from the event log* — chains are rebuilt from
possession markers, xG is summed from shot events, defensive work is counted
from logged duels/blocks/clearances/interceptions. Nothing is fabricated.

The pipeline: :func:`analyze_match` → :class:`MatchAnalytics` → the printed
tables :func:`analytics_table` and :func:`player_table` (or the UI).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.core.events import Event, EventLog
from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch

# Events that open a fresh attacking "chain".
CHAIN_STARTS = ("POSSESSION_START", "KICKOFF", "CORNER", "FREE_KICK",
                "PENALTY_AWARD", "THROW_IN", "GOAL_KICK")

_SHOT_D = re.compile(r"d=(\d+)m")


# ---------------------------------------------------------------------------
#  Chains
# ---------------------------------------------------------------------------

@dataclass
class Chain:
    team: int
    source: str                # open / counter / set_piece / penalty / restart
    events: List[Event] = field(default_factory=list)
    event_indices: List[int] = field(default_factory=list)

    @property
    def passes(self) -> int:
        return sum(1 for e in self.events if e.type == "PASS")

    @property
    def progressive_passes(self) -> int:
        return sum(1 for e in self.events
                   if e.type == "PASS" and e.outcome == "success")

    @property
    def crosses(self) -> int:
        return sum(1 for e in self.events if e.type == "CROSS")

    @property
    def through_balls(self) -> int:
        return sum(1 for e in self.events if e.type == "THROUGH_BALL")

    @property
    def shots(self) -> int:
        return sum(1 for e in self.events if e.type == "SHOT")

    @property
    def goals(self) -> int:
        return sum(1 for e in self.events
                   if e.type in ("GOAL", "PENALTY_GOAL"))

    @property
    def xg(self) -> float:
        return sum(e.xg or 0.0 for e in self.events if e.type == "SHOT")

    def xg_for(self, team_idx: int) -> float:
        """xG from shots ``team_idx``'s own players took.

        Identical to :attr:`xg` apart from ignoring the other side's shots.
        An own goal is struck inside the *opponent's* corner chain but the
        xG belongs to the team it benefited, so chain-owner attribution put
        that xG in the wrong team's set-piece bucket and left the other with
        a negative "pens/restarts" residual.
        """
        return sum(e.xg or 0.0 for e in self.events
                   if e.type == "SHOT" and e.team == team_idx)

    @property
    def entered_final_third(self) -> bool:
        return any(e.zone is not None and pitch.is_attacking_third(e.zone)
                   for e in self.events)

    @property
    def star(self) -> float:
        return self.xg


def build_chains(state: MatchState) -> List[Chain]:
    chains: List[Chain] = []
    for idx, e in enumerate(state.events.events()):
        if e.type in CHAIN_STARTS:
            if e.type == "POSSESSION_START":
                source = "counter" if e.data.get("counter") else "open"
                team = e.team
            elif e.type == "KICKOFF":
                source, team = "open", e.team
            elif e.type == "CORNER":
                source, team = "set_piece", e.team
            elif e.type == "FREE_KICK":
                source, team = "set_piece", e.team
            elif e.type == "PENALTY_AWARD":
                source, team = "penalty", e.team
            elif e.type == "THROW_IN":
                source, team = "open", e.team
            else:  # GOAL_KICK
                source, team = "open", e.team
            chains.append(Chain(team=team, source=source))
        elif chains:
            if e.team is not None:
                chains[-1].events.append(e)
                chains[-1].event_indices.append(idx)
    return chains


# ---------------------------------------------------------------------------
#  Per-shot helpers
# ---------------------------------------------------------------------------

def _shot_distance(e: Event) -> Optional[float]:
    m = _SHOT_D.search(e.note or "")
    if m:
        return float(m.group(1))
    if e.zone is not None:
        return pitch.distance(e.zone)
    return None


def _shot_type(e: Event) -> str:
    return (e.note or "").split("/")[0].strip() or "positional"


# ---------------------------------------------------------------------------
#  Match analytics
# ---------------------------------------------------------------------------

@dataclass
class TeamAnalytics:
    # possession & passing
    possession: float = 0.0
    passes_completed: int = 0
    passes_attempted: int = 0
    progressive_passes: int = 0
    crosses: int = 0
    crosses_success: int = 0
    through_balls: int = 0
    pass_completion: float = 0.0
    # attacking
    sequences: int = 0
    avg_passes_per_sequence: float = 0.0
    final_third_entries: int = 0
    shots: int = 0
    shots_on_target: int = 0
    goals: int = 0
    xg: float = 0.0
    xg_open: float = 0.0
    xg_set_piece: float = 0.0
    xg_counter: float = 0.0
    xag: Dict[str, float] = field(default_factory=dict)   # xG by source pattern
    big_chances: int = 0
    goals_from_big_chances: int = 0
    shots_outside_box: int = 0
    shots_inside_box: int = 0
    headers: int = 0
    # chance quality
    avg_shot_xg: float = 0.0
    goals_above_xg: float = 0.0
    # defending
    recoveries: int = 0
    tackles: int = 0
    # Every take-on challenge the side committed to: a challenge it stopped
    # (``tackles``) plus one that beat it.  Reported as "Tackles"; keeping it
    # separate leaves ``tackles`` to mean the clean/stopped challenges that
    # PPDA's denominator has always used.
    tackle_attempts: int = 0
    interceptions: int = 0
    pass_interceptions: int = 0
    blocks: int = 0
    duels_won: int = 0
    duels_lost: int = 0
    goals_conceded: int = 0
    xg_against: float = 0.0
    saves: int = 0
    opp_passes_allowed: int = 0
    clearances: int = 0
    # discipline
    fouls: int = 0
    yellows: int = 0
    reds: int = 0
    offsides: int = 0
    corners: int = 0

    @property
    def ppda(self) -> Optional[float]:
        """Opponent passes allowed per defensive action (lower = press harder).

        The denominator counts every defensive action a side makes, including
        the passes it *reads* and turns over without an explicit interceptor
        event (a deep block forces plenty of those), so a deep block no longer
        looks passive just because it is rarely dribbled at.
        """
        act = (self.tackles + self.interceptions + self.pass_interceptions
               + self.blocks + self.clearances)
        if act <= 0:
            return None
        return self.opp_passes_allowed / act

    def merge(self, other: "TeamAnalytics") -> None:
        for k, v in other.__dict__.items():
            if k == "_opp_passes":
                continue
            if isinstance(getattr(self, k, 0), float) and isinstance(v, (int, float)):
                setattr(self, k, getattr(self, k) + v)
            elif isinstance(getattr(self, k, 0), int) and isinstance(v, (int, float)):
                setattr(self, k, getattr(self, k) + int(v))
            elif isinstance(getattr(self, k, 0), dict) and isinstance(v, dict):
                d = getattr(self, k)
                for kk, vv in v.items():
                    d[kk] = d.get(kk, 0.0) + vv


@dataclass
class MatchAnalytics:
    score: Tuple[int, int] = (0, 0)
    possession: List[float] = field(default_factory=lambda: [50.0, 50.0])
    momentum: List[float] = field(default_factory=lambda: [0.5, 0.5])
    teams: List[TeamAnalytics] = field(
        default_factory=lambda: [TeamAnalytics(), TeamAnalytics()])

    def other(self, i: int) -> TeamAnalytics:
        return self.teams[1 - i]


def analyze_match(state: MatchState) -> MatchAnalytics:
    a = MatchAnalytics(score=tuple(state.score),
                       possession=state.possession_percentage(),
                       momentum=list(state.momentum))
    _analyze_events(a, state)
    for idx in range(2):
        _analyze_team_totals(a, state, idx)
    for idx in range(2):
        t = a.teams[idx]
        t.goals_conceded = state.score[1 - idx]
        t.opp_passes_allowed = a.teams[1 - idx].passes_completed
        t.avg_shot_xg = t.xg / t.shots if t.shots else 0.0
        t.goals_above_xg = round(t.goals - round(t.xg, 2), 3)
    return a


def _analyze_team_totals(a: MatchAnalytics, state: MatchState, idx: int) -> None:
    t = a.teams[idx]
    t.possession = a.possession[idx]
    t.goals = state.score[idx]
    t.saves = state.saves[idx]
    t.fouls = state.fouls[idx]
    t.yellows = state.yellows[idx]
    t.reds = state.reds[idx]
    t.offsides = state.offsides[idx]
    t.corners = state.corners[idx]
    t.xg = state.xg[idx]
    t.shots = state.shots[idx]
    t.shots_on_target = state.shots_on_target[idx]
    t.xg_against = state.xg[1 - idx]

    # --- chains -----------------------------------------------------------
    all_chains = build_chains(state)
    chains = [c for c in all_chains if c.team == idx]
    t.sequences = len(chains)
    open_xg = counter_xg = setp_xg = 0.0
    sum_short = 0
    for c in chains:
        if c.entered_final_third:
            t.final_third_entries += 1
        sum_short += c.passes
    # Bucket by the team that actually took each shot rather than by the
    # chain's owner, so the open/set-piece/counter split still reconciles to
    # t.xg when the two differ (own goals, which are struck in the
    # opponent's chain but credited to the side they benefit).
    disallowed_goals = disallowed_goal_events(state)
    evs = state.events.events()
    for c in all_chains:
        c_xg = c.xg_for(idx)
        if c_xg <= 0:
            continue
        # Exclude xG belonging to disallowed goals.
        disallowed_xg = 0.0
        for ei in c.event_indices:
            if ei in disallowed_goals and evs[ei].team == idx:
                disallowed_xg += float(evs[ei].xg or 0.0)
        c_xg = max(0.0, c_xg - disallowed_xg)
        if c.source == "open":
            open_xg += c_xg
        elif c.source == "counter":
            counter_xg += c_xg
        elif c.source == "set_piece":
            setp_xg += c_xg
    t.xg_open, t.xg_counter, t.xg_set_piece = open_xg, counter_xg, setp_xg
    if t.sequences:
        t.avg_passes_per_sequence = sum_short / t.sequences
    t.avg_shot_xg = t.xg / t.shots if t.shots else 0.0
    # Base the gap on the xG *as displayed* (two decimals) so that a row
    # reading "xG 2.71" cannot sit next to "Goals above xG -0.70" - the raw
    # subtraction rounded to a different cent than the xG did (2.7054 -> xG
    # 2.71 but 2 - 2.7054 formatted as -0.70 after an intermediate round).
    t.goals_above_xg = round(t.goals - round(t.xg, 2), 3)
    if t.passes_attempted:
        t.pass_completion = t.passes_completed / t.passes_attempted * 100.0


def _analyze_events(a: MatchAnalytics, state: MatchState) -> None:
    """Single pass over the event log, distributing to the owning team."""
    t_teams = a.teams
    disallowed_goals = disallowed_goal_events(state)
    for i, e in enumerate(state.events.events()):
        if e.team is None:
            continue
        team = t_teams[e.team]
        opp = t_teams[1 - e.team]
        if e.type == "PASS":
            team.passes_attempted += 1
            if e.outcome in ("success", "lateral"):
                team.passes_completed += 1
                if e.outcome == "success":
                    team.progressive_passes += 1
            elif e.outcome in ("intercepted", "lost"):
                # a completed interception is counted from the INTERCEPTION
                # event itself; either way the turnover is a recovery for
                # the side that won the ball.  A pass merely *lost* carries
                # no interceptor event, so the defence still gets credit for
                # reading it (used by the PPDA denominator).
                opp.recoveries += 1
                if e.outcome == "lost":
                    opp.pass_interceptions += 1
        elif e.type == "INTERCEPTION":
            team.interceptions += 1
        elif e.type == "CROSS":
            team.crosses += 1
            # ``completed`` in do_cross means the delivery produced a headed
            # chance, not that it found a teammate, so counting only that
            # reported a ~10% completion rate against the real ~25%.  A cross
            # that reaches an attacker is either ``completed`` or
            # ``recovered`` (the attacker collects an under-hit ball); the two
            # together land on the real completion rate.  ``cleared_corner``
            # is a defender putting it behind, so it belongs with the other
            # defensive clearances rather than disappearing.
            if e.outcome in ("completed", "recovered"):
                team.crosses_success += 1
            elif e.outcome in ("claimed", "cleared", "cleared_corner"):
                opp.clearances += 1
                opp.recoveries += 1
        elif e.type == "THROUGH_BALL":
            team.through_balls += 1
        elif e.type == "DUEL":
            if e.outcome == "foul":
                # a committed challenge punished by the referee — it is not a
                # clean possession win, so it counts as a lost duel, not a
                # tackle/recovery (the foul itself is tracked separately).
                team.duels_lost += 1
            else:
                team.duels_won += 1
                team.tackles += 1
                team.tackle_attempts += 1
                team.recoveries += 1
        elif e.type == "DRIBBLE" and e.outcome == "beat":
            opp.duels_lost += 1
            # The defender committed to the take-on and was beaten.  Counting
            # only the challenges a side *stopped* made a side under siege
            # read as having made no tackles at all (0-23 in a 1-4), because
            # a weak defender is beaten before the tackle roll ever happens.
            opp.tackle_attempts += 1
        elif e.type == "CLEARANCE":
            team.clearances += 1
            team.recoveries += 1
        elif e.type == "BLOCK":
            # A blocked attempt is still a shot attempt (counted in
            # state.shots) but it carries no xG and never goes on target.
            # It is logged as BLOCK, not SHOT, so we must classify it here
            # to keep inside/outside and any shot-volume-derived views in
            # sync with the match totals.
            if i in disallowed_shots:
                continue
            opp.blocks += 1
            opp.recoveries += 1
            d = _shot_distance(e)
            if d is None:
                if "penalty" in (e.note or ""):
                    team.shots_inside_box += 1
                else:
                    team.shots_outside_box += 1
            elif d > 18.0:
                team.shots_outside_box += 1
            else:
                team.shots_inside_box += 1
        elif e.type == "SHOT":
            d = _shot_distance(e)
            if d is None:
                # A penalty is struck from twelve yards, so it belongs inside
                # the box; a set piece with no logged location is treated as
                # coming from distance.  Either way every shot is accounted
                # for, so the two buckets reconcile with the shot total.
                if "penalty" in (e.note or ""):
                    team.shots_inside_box += 1
                else:
                    team.shots_outside_box += 1
            elif d > 18.0:
                team.shots_outside_box += 1
            else:
                team.shots_inside_box += 1
            if e.outcome == "block":
                opp.blocks += 1
                opp.recoveries += 1
            st = _shot_type(e)
            team.xag[st] = team.xag.get(st, 0.0) + (e.xg or 0.0)
            if (e.xg or 0.0) >= 0.30:
                team.big_chances += 1
            if "head" in (e.note or ""):
                team.headers += 1
        elif e.type in ("GOAL", "PENALTY_GOAL"):
            if i in disallowed_goals:
                continue
            if (e.xg or 0.0) >= 0.30:
                team.goals_from_big_chances += 1


# ---------------------------------------------------------------------------
#  Report output
# ---------------------------------------------------------------------------

def displayed_xg_buckets(t: TeamAnalytics) -> Tuple[float, float, float, float]:
    """Open, set-piece, counter and pens/restart xG exactly as printed.

    Each cell is rounded independently, so four rounded rows can miss the
    rounded total by a cent ("0.75 + 0.00 + 0.02 + 0.76" against "xG 1.52").
    Deriving the catch-all from the printed total keeps the table
    reconcilable; if independent rounding pushes it a cent below zero the
    cent is taken out of the largest bucket instead of printing "-0.01".
    """
    total = round(t.xg, 2)
    op = round(t.xg_open, 2)
    sp = round(t.xg_set_piece, 2)
    cn = round(t.xg_counter, 2)
    rest = round(total - op - sp - cn, 2)
    if rest < 0.0:
        vals = [op, sp, cn]
        i = max(range(3), key=lambda j: vals[j])
        vals[i] = round(vals[i] + rest, 2)
        op, sp, cn = vals
        rest = 0.0
    # IEEE keeps a negative zero, and "-0.0 < 0.0" is False, so a cell that
    # rounds to -0.00 off a tiny negative value slipped past the guard and
    # printed as "-0.00" in the table.  Normalise every cell.
    op, sp, cn, rest = (0.0 if v == 0.0 else v for v in (op, sp, cn, rest))
    return op, sp, cn, rest


def _residual_xg(t: TeamAnalytics) -> float:
    """xG not explained by the open/set-piece/counter buckets (penalties,
    direct restarts, rounding).  Snap float noise to zero so reports never
    show a ``-0.00`` cell."""
    return displayed_xg_buckets(t)[3]


def analytics_table(a: MatchAnalytics) -> str:
    t0, t1 = a.teams
    H, A = t0, t1
    rows = [
        ("Score", f"{a.score[0]}", f"{a.score[1]}"),
        ("Possession", f"{a.possession[0]:.0f}%", f"{a.possession[1]:.0f}%"),
        ("xG", f"{H.xg:.2f}", f"{A.xg:.2f}"),
        ("Shots", str(H.shots), str(A.shots)),
        ("On target", str(H.shots_on_target), str(A.shots_on_target)),
        ("Inside box", str(H.shots_inside_box), str(A.shots_inside_box)),
        ("Outside box", str(H.shots_outside_box), str(A.shots_outside_box)),
        ("Big chances", str(H.big_chances), str(A.big_chances)),
        ("Corners", str(H.corners), str(A.corners)),
        ("Fouls", str(H.fouls), str(A.fouls)),
        ("Yellows", str(H.yellows), str(A.yellows)),
        ("Reds", str(H.reds), str(A.reds)),
        ("Offsides", str(H.offsides), str(A.offsides)),
        ("Saves", str(H.saves), str(A.saves)),
        ("Passes", f"{H.passes_completed}/{H.passes_attempted}",
         f"{A.passes_completed}/{A.passes_attempted}"),
        ("Pass completion", f"{H.pass_completion:.0f}%", f"{A.pass_completion:.0f}%"),
        ("Progressive passes", str(H.progressive_passes), str(A.progressive_passes)),
        ("Through balls", str(H.through_balls), str(A.through_balls)),
        ("Crosses", f"{H.crosses_success}/{H.crosses}", f"{A.crosses_success}/{A.crosses}"),
        ("Recoveries", str(H.recoveries), str(A.recoveries)),
        ("Tackles", str(H.tackle_attempts), str(A.tackle_attempts)),
        ("Interceptions", str(H.interceptions), str(A.interceptions)),
        ("Clearances", str(H.clearances), str(A.clearances)),
        ("Blocks", str(H.blocks), str(A.blocks)),
        ("xG open play", f"{displayed_xg_buckets(H)[0]:.2f}",
         f"{displayed_xg_buckets(A)[0]:.2f}"),
        ("xG set pieces", f"{displayed_xg_buckets(H)[1]:.2f}",
         f"{displayed_xg_buckets(A)[1]:.2f}"),
        ("xG counters", f"{displayed_xg_buckets(H)[2]:.2f}",
         f"{displayed_xg_buckets(A)[2]:.2f}"),
        ("xG pens/restarts", f"{displayed_xg_buckets(H)[3]:.2f}",
         f"{displayed_xg_buckets(A)[3]:.2f}"),
        ("Goals above xG", f"{H.goals_above_xg:+.2f}", f"{A.goals_above_xg:+.2f}"),
    ]
    lines = [f"{'Stat':<18}{'Home':>10}{'Away':>10}"]
    lines.append("-" * 40)
    for label, h, away in rows:
        lines.append(f"{label:<18}{h:>10}{away:>10}")
    return "\n".join(lines)


def disallowed_goal_events(state: MatchState) -> set:
    """Indices of GOAL/PENALTY_GOAL events later overturned by VAR."""
    evs = state.events.events()
    dis = set()
    pending: List[int] = []
    for idx, e in enumerate(evs):
        if e.type in ("GOAL", "PENALTY_GOAL"):
            pending.append(idx)
        elif e.type == "VAR_OVERTURN" and "disallowed" in (e.note or ""):
            if pending:
                dis.add(pending.pop())
    return dis


def disallowed_goal_shot_events(state: MatchState) -> set:
    """SHOT event indices corresponding to goals later disallowed by VAR."""
    evs = state.events.events()
    dis_goals = disallowed_goal_events(state)
    dis_shots = set()
    for g_idx in dis_goals:
        g = evs[g_idx]
        for i in range(g_idx - 1, -1, -1):
            e = evs[i]
            if e.type == "SHOT" and e.team == g.team:
                # same player when available; otherwise nearest prior shot by team
                if not g.player or e.player == g.player:
                    dis_shots.add(i)
                    break
                # fallback: if close in time, accept
                if g.minute is not None and e.minute is not None and abs(float(g.minute) - float(e.minute)) <= 1.0:
                    dis_shots.add(i)
                    break
    return dis_shots


def _is_big_chance_xg(xg: float) -> bool:
    return float(xg or 0.0) >= 0.30


def _apply_disallowed_goal_adjustments(state: MatchState, ta: List[TeamAnalytics]) -> None:
    """Roll back stats/xG for goals disallowed by VAR.

    Match state score/shots/SOT/xG and player counters are rolled back in
    engine; analytics/report buckets derived from the event log are rolled
    back here so all report views stay consistent.
    """
    evs = state.events.events()
    pending: List[int] = []
    for idx, e in enumerate(evs):
        if e.type in ("GOAL", "PENALTY_GOAL"):
            pending.append(idx)
        elif e.type != "VAR_OVERTURN" or "disallowed" not in (e.note or ""):
            continue
        if not pending:
            continue
        g_idx = pending.pop()
        g = evs[g_idx]
        team_idx = g.team if g.team in (0, 1) else None
        if team_idx is None:
            continue
        t = ta[team_idx]
        xg = float((g.xg if g.xg is not None else (e.data or {}).get("xg", 0.0)) or 0.0)
        is_big = _is_big_chance_xg(xg)
        is_pen = g.type == "PENALTY_GOAL" or "penalty" in (g.note or "")

        # Shot/SOT/xG rollback for disallowed goal attempt.
        t.shots = max(0, t.shots - 1)
        t.shots_on_target = max(0, t.shots_on_target - 1)
        t.xg = max(0.0, t.xg - xg)
        if is_big:
            t.big_chances = max(0, t.big_chances - 1)
            t.goals_from_big_chances = max(0, t.goals_from_big_chances - 1)

        # Inside/outside box rollback.
        if is_pen:
            t.shots_inside_box = max(0, t.shots_inside_box - 1)
        else:
            d = _shot_distance(g)
            if d is None:
                t.shots_inside_box = max(0, t.shots_inside_box - 1)
            elif d > 18.0:
                t.shots_outside_box = max(0, t.shots_outside_box - 1)
            else:
                t.shots_inside_box = max(0, t.shots_inside_box - 1)

        # xG bucket rollback.
        stype = _shot_type(g)
        if stype in t.xag:
            t.xag[stype] = max(0.0, t.xag.get(stype, 0.0) - xg)
        if is_pen or stype == "set_piece":
            t.xg_set_piece = max(0.0, t.xg_set_piece - xg)
        elif stype == "counter":
            t.xg_counter = max(0.0, t.xg_counter - xg)
        else:
            t.xg_open = max(0.0, t.xg_open - xg)


def player_table(state: MatchState) -> str:
    """Per-player shot involvement with xG/goals from the log."""
    xg_by: Dict[str, float] = {}
    goals_by: Dict[str, int] = {}
    saves_by: Dict[str, int] = {}
    disallowed = disallowed_goal_events(state)
    for n, e in enumerate(state.events):
        if e.type == "SHOT":
            # An own-goal attempt is logged as a shot for the side that
            # benefits, but the named player is the defender who put it
            # through his own net.  Crediting him with the xG (and, below,
            # the goal) gave the player table a phantom goal that his
            # counters did not have.
            if "own_goal" not in (e.note or ""):
                xg_by[e.player] = xg_by.get(e.player, 0.0) + float(e.xg or 0.0)
        if e.type in ("GOAL", "PENALTY_GOAL") and n not in disallowed:
            if "own_goal" not in (e.note or ""):
                goals_by[e.player] = goals_by.get(e.player, 0) + 1
        if e.type == "SAVE":
            saves_by[e.player] = saves_by.get(e.player, 0) + 1
    names = set(xg_by) | set(goals_by) | set(saves_by)
    if not names:
        return "(no shot involvement)"
    lines = [f"{'Player':<28}{'xG':>7}{'Goals':>8}{'Saves':>8}"]
    lines.append("-" * 51)
    for n in sorted(names, key=lambda x: (-(xg_by.get(x, 0.0) + goals_by.get(x, 0.0)), x)):
        lines.append(f"{n:<28}{xg_by.get(n, 0.0):>7.2f}{goals_by.get(n, 0):>8}{saves_by.get(n, 0):>8}")
    return "\n".join(lines)


def best_sequences(state: MatchState, n: int = 5) -> List[Chain]:
    """Highest-xG chains, for match reports and highlights."""
    chains = build_chains(state)
    chains.sort(key=lambda c: c.star, reverse=True)
    return [c for c in chains if c.star > 0][:n]