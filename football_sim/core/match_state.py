"""Match state (section 6 of the blueprint).

One object that carries everything about a running match: the two teams,
the clock, the score, the event log, possession, momentum, pressure,
weather, referee, outstanding stoppage-time triggers, and tournament
context (aggregate scores, importance, rivalry).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from football_sim.core.clock import MatchClock
from football_sim.core.events import EventLog, Event
from football_sim.teams.team import Team


@dataclass
class MatchContext:
    competition: str = "Friendly"
    stage: str = ""                    # e.g. "Round of 16", "Matchday 5"
    importance: float = 0.5            # 0..1
    rivalry: float = 0.0               # 0..1
    aggregate: Optional[List[int]] = None   # two-legged aggregate [h,a]
    is_knockout: bool = False
    venue: Optional[str] = None
    tournament_rule: str = "normal"    # normal / extra_time / penalties
    season: int = 0
    notes: str = ""


@dataclass
class MatchState:
    home_team: Team
    away_team: Team
    context: MatchContext = field(default_factory=MatchContext)
    clock: MatchClock = field(default_factory=MatchClock)
    score: List[int] = field(default_factory=lambda: [0, 0])
    events: EventLog = field(default_factory=EventLog)
    possession_time: List[float] = field(default_factory=lambda: [0.0, 0.0])
    # Match-clock minute of each team's most recent shot attempt, and
    # the opponent's shot total at that moment.  Used by the siege
    # (starvation relief) logic in the engine: a team is "under siege"
    # only when BOTH a time drought AND an opponent shot barrage have
    # happened, so normally-shooting teams (parity games) never trigger
    # it — it only fires for genuinely pinned-down sides.
    last_shot_minute: List[float] = field(default_factory=lambda: [0.0, 0.0])
    last_shot_opp_shots: List[int] = field(default_factory=lambda: [0, 0])
    last_goal_minute: float = -999.0
    momentum: List[float] = field(default_factory=lambda: [0.5, 0.5])
    xg: List[float] = field(default_factory=lambda: [0.0, 0.0])
    shots: List[int] = field(default_factory=lambda: [0, 0])
    shots_on_target: List[int] = field(default_factory=lambda: [0, 0])
    corners: List[int] = field(default_factory=lambda: [0, 0])
    fouls: List[int] = field(default_factory=lambda: [0, 0])
    yellows: List[int] = field(default_factory=lambda: [0, 0])
    reds: List[int] = field(default_factory=lambda: [0, 0])
    offsides: List[int] = field(default_factory=lambda: [0, 0])
    saves: List[int] = field(default_factory=lambda: [0, 0])
    possession_battles: List[int] = field(default_factory=lambda: [0, 0])
    weather: "Weather" = None
    weather_modifiers: dict = field(default_factory=dict)
    referee: Optional["Referee"] = None
    rng: Optional[object] = field(default=None, repr=False)

    # snapshot of each team's tactic at kickoff (the team objects'
    # ``tactic`` attributes are mutated in place as the match evolves,
    # so analysis needs this to know what they opened with)
    opening_tactics: List = field(default_factory=lambda: [None, None])

    # stoppage-time triggers accumulated during the period
    stoppage_triggers: dict = field(default_factory=dict)
    # phase bookkeeping
    phase_start_time: float = 0.0
    # penalties shootout result: None, or list of 10 outcomes
    shootout: Optional[List[Event]] = None
    shootout_score: Optional[List[int]] = None
    extra_time_played: bool = False
    match_over: bool = False
    winner: Optional[int] = None       # 0/1/None with winner info
    seed: int = 0
    debug: bool = False

    # ------------------------------------------------------------------
    def team(self, idx: int) -> Team:
        return self.home_team if idx == 0 else self.away_team

    def opponent(self, idx: int) -> Team:
        return self.away_team if idx == 0 else self.home_team

    def other(self, team: Team) -> Team:
        return self.home_team if team is self.away_team else self.away_team

    def credit_minutes(self, minutes: float) -> None:
        """Book the players on the pitch for ``minutes`` of match time.

        The possession loop owns the only place match time is known to pass,
        so it calls this with the clock delta of each possession chunk.
        Substitutes start their own count at zero (see
        :func:`football_sim.match.substitutions.perform_substitution`), so
        the totals end up as the real minutes each player contributed.
        """
        if minutes <= 0.0:
            return
        for idx in (0, 1):
            for p in self.team(idx).on_pitch():
                p.minutes_played += minutes

    def goal_differential(self, idx: int) -> int:
        return self.score[idx] - self.score[1 - idx]

    def add_event(self, type_, team=None, player=None, secondary=None,
                  zone=None, outcome=None, note="", xg=None, data=None) -> Event:
        minute = self.clock.minute
        if type_ in ("GOAL", "PENALTY_GOAL"):
            last = getattr(self, "last_goal_minute", -999.0)
            if minute <= last + 1.0:
                # Cooldown: never log two goals on the same integer minute.
                minute = last + 1.01
            self.last_goal_minute = max(last, minute)
        return self.events.add_event(minute=minute, type_=type_,
                                     team=team, player=player, secondary=secondary,
                                     zone=zone, outcome=outcome, note=note,
                                     xg=xg, data=data or {})

    def credit_conceded(self, team_idx: int, delta: int = 1) -> None:
        """Record goals against on the keeper currently between the posts.

        ``statistics.ratings`` penalises a keeper for ``conceded``, but
        nothing ever populated the counter: a keeper who shipped six could
        still finish among his side's best players in a 6-0 defeat.
        Crediting each goal against the on-pitch keeper also handles a
        mid-match change in goal correctly.
        """
        gk = self.team(team_idx).goalkeeper()
        if gk is not None:
            gk.count("conceded", delta)

    def score_goal(self, team_idx: int, player_name: str, assist=None,
                   xg=None, note="", kind="GOAL") -> Event:
        self.score[team_idx] += 1
        self.credit_conceded(1 - team_idx)
        e = self.add_event(kind, team=team_idx, player=player_name,
                           secondary=assist, xg=xg, note=note, outcome="goal")
        self.last_goal_minute = max(getattr(self, "last_goal_minute", -999.0), self.clock.minute)
        self.bump_momentum(team_idx, +0.25)
        self.bump_momentum(1 - team_idx, -0.18)
        self.register_stoppage("goal", 0.55)
        self.register_stoppage("celebrate", 0.5)
        return e

    def bump_momentum(self, team_idx: int, delta: float) -> None:
        """Move momentum for ``team_idx``; the opponent partially swings
        against it (negative for the favourite's boost, double for a slump)."""
        other_strength = 0.5 if delta >= 0 else 1.0
        self.momentum[team_idx] = max(0.0, min(1.0, self.momentum[team_idx] + delta))
        self.momentum[1 - team_idx] = max(0.0, min(
            1.0, self.momentum[1 - team_idx] - delta * other_strength))

    def possession_percentage(self) -> List[float]:
        tick_total = self.possession_time[0] + self.possession_time[1]
        if tick_total <= 0:
            tick_pct = [50.0, 50.0]
        else:
            tick_pct = [self.possession_time[0] / tick_total * 100,
                        self.possession_time[1] / tick_total * 100]
        # Blend ball-control ticks with completed-pass share so possession
        # reflects both time on ball and pass volume (avoids 50-50 when
        # one team clearly completes more passes).
        pass_att = 0
        pass_comp = [0, 0]
        for e in self.events:
            if e.type != "PASS":
                continue
            t = e.team if e.team in (0, 1) else None
            if t is None:
                continue
            pass_att += 1
            if e.outcome in ("success", "lateral", "completed", "progressive"):
                pass_comp[t] += 1
        pass_total = pass_comp[0] + pass_comp[1]
        if pass_att <= 0 or pass_total <= 0:
            return tick_pct
        pass_pct = [pass_comp[0] / pass_total * 100,
                    pass_comp[1] / pass_total * 100]
        return [tick_pct[0] * 0.5 + pass_pct[0] * 0.5,
                tick_pct[1] * 0.5 + pass_pct[1] * 0.5]

    def register_stoppage(self, category: str, weight: float = 1.0) -> None:
        self.stoppage_triggers[category] = self.stoppage_triggers.get(category, 0.0) + weight

    def team_urgency(self, idx: int) -> float:
        """How urgent team ``idx`` feels: 0 (coasting) .. 1 (desperate)."""
        diff = self.goal_differential(idx)
        t = self.clock.minute
        time = min(t, 90.0) / 90.0
        imp = self.context.importance
        if diff > 0:
            base = 0.15 + 0.10 * imp
        elif diff == 0:
            base = 0.45 + 0.10 * time
        else:
            base = min(1.0, 0.55 + (time * 0.35) + (-diff) * 0.12)
        tot = max(min(base, 1.0), 0.0)
        return tot

    def pressure(self, idx: int) -> float:
        """Pressure scalar 0..1 from scoreline/minute/importance/rivalry."""
        diff = self.goal_differential(idx)
        urgency = self.team_urgency(idx)
        rival = self.context.rivalry * 0.25
        return max(0.0, min(1.0, (urgency * 0.75) + rival))

    def team_morale(self, idx: int) -> float:
        m = self.momentum[idx] * 60 + self.team(idx).morale * 0.4
        return max(0.0, min(100.0, m))

    def siege_level(self, idx: int, start_min: float = 8.0,
                    peak_min: float = 16.0,
                    min_opp_shots: int = 10) -> float:
        """0..1 siege relief for ``idx``: ramps from 0 once the team has
        gone ``start_min`` minutes without a shot while the *opponent has
        also pounded ``min_opp_shots`` shots in**, saturating at
        ``peak_min``.  A fully pinned-down side (long drought + heavy
        opposition barrage) gets the full break; a team that is shooting
        normally gets exactly zero — and a team merely quiet for a
        stretch while the match is even never triggers it, which keeps
        parity fixtures untouched.  ``min_opp_shots`` is deliberately
        high: only a one-sided barrage (real mismatches pile up 15-30
        opponent shots) counts as a siege, so even close games stay
        inert."""
        since = self.clock.minute - self.last_shot_minute[idx]
        if since < start_min:
            return 0.0
        opp_shots = self.shots[1 - idx] - self.last_shot_opp_shots[idx]
        if opp_shots < min_opp_shots:
            return 0.0
        denom = max(0.01, peak_min - start_min)
        return min(1.0, (since - start_min) / denom)