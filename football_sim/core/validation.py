"""Validation engine (section 56 of the blueprint).

After (or during) a match, dozens of invariants are checked.  Every
derived statistic must equal what the event log actually produced — the
simulator is invalid if any invariant breaks.
"""

from __future__ import annotations

from typing import List, Tuple

from football_sim.core.match_state import MatchState

# ---------------------------------------------------------------------------
#  Invariant list
# ---------------------------------------------------------------------------


def check_possession(state: MatchState):
    s = state.possession_percentage()
    return abs(sum(s) - 100.0) < 0.01, f"possession sums to {sum(s):.2f}"


def check_goals_leq_shots(state: MatchState):
    out = []
    for i in range(2):
        g = state.score[i]
        sh = state.shots[i]
        ok = g <= sh
        out.append((ok, f"team {i} goals({g}) <= shots({sh})"))
    return out


def check_sot_leq_shots(state: MatchState):
    out = []
    for i in range(2):
        ok = state.shots_on_target[i] <= state.shots[i]
        out.append((ok, f"team {i} SOT({state.shots_on_target[i]}) <= shots({state.shots[i]})"))
    return out


def check_goals_leq_sot(state: MatchState):
    out = []
    for i in range(2):
        # every goal (open play, counter or penalty) is a shot on target
        ok = state.score[i] <= state.shots_on_target[i]
        out.append((ok, f"team {i} goals({state.score[i]}) <= SOT({state.shots_on_target[i]})"))
    return out


def check_xg_sum(state: MatchState):
    from football_sim.statistics.match_stats import xg_from_events
    calc = xg_from_events(state)
    for i in range(2):
        ok = abs(calc[i] - state.xg[i]) < 0.001
        yield ok, f"team {i} xG sums to recorded xG ({calc[i]:.3f} vs {state.xg[i]:.3f})"


def check_saves(state: MatchState):
    for i in range(2):
        opp_sot = state.shots_on_target[1 - i]
        saves = state.saves[i]
        yield saves <= opp_sot, f"team {i} saves({saves}) <= opp SOT({opp_sot})"


def check_sot_equals_goals_plus_saves(state: MatchState):
    out = []
    for i in range(2):
        # SOT should always equal goals + saves for that team's shots
        # Note: saves are for the OPPONENT
        ok = state.shots_on_target[i] == state.score[i] + state.saves[1 - i]
        out.append((ok, f"team {i} SOT({state.shots_on_target[i]}) == goals({state.score[i]}) + opp_saves({state.saves[1-i]})"))
    return out


def check_corners_from_events(state: MatchState):
    for i in range(2):
        n = state.events.count("CORNER", team=i)
        yield state.corners[i] == n, f"team {i} corners({state.corners[i]}) == events({n})"


def check_fouls_from_events(state: MatchState):
    for i in range(2):
        n = state.events.count("FOUL", team=i)
        yield state.fouls[i] == n, f"team {i} fouls({state.fouls[i]}) == events({n})"


def check_cards_from_events(state: MatchState):
    for i in range(2):
        y = state.events.count("YELLOW", team=i)
        r = state.events.count("RED", team=i)
        yield state.yellows[i] == y, f"team {i} yellows({state.yellows[i]}) == events({y})"
        yield state.reds[i] == r, f"team {i} reds({state.reds[i]}) == events({r})"


def check_offsides_from_events(state: MatchState):
    for i in range(2):
        n = state.events.count("OFFSIDE", team=i)
        yield state.offsides[i] == n, f"team {i} offsides({state.offsides[i]}) == events({n})"


def check_goal_events(state: MatchState):
    for i in range(2):
        g = state.events.count("GOAL", team=i) + state.events.count("PENALTY_GOAL", team=i)
        disallowed = sum(1 for e in state.events
                         if e.type == "VAR_OVERTURN" and e.team == i
                         and "disallowed" in (e.note or ""))
        yield state.score[i] == g - disallowed, (
            f"team {i} score({state.score[i]}) == goal events({g} - {disallowed})")


def check_subs_used(state: MatchState):
    for t, team in enumerate((state.home_team, state.away_team)):
        n = state.events.count("SUBSTITUTION", team=t)
        yield team.used_subs == n, (
            f"team {t} used_subs({team.used_subs}) == events({n})")


def check_possession_time_nonneg(state: MatchState):
    yield all(p >= 0 for p in state.possession_time), "possession time non-negative"


def check_xi_size(state: MatchState):
    for t, team in enumerate((state.home_team, state.away_team)):
        pitch = [p for p in team.squad if p.on_pitch]
        yield len(pitch) <= 11, f"team {t} has {len(pitch)} on pitch (max 11)"


def check_no_player_over_concentration(state: MatchState):
    """Sanity: no player should appear in astonishing numbers of events."""
    for t, team in enumerate((state.home_team, state.away_team)):
        for p in team.squad:
            n = len(state.events.by_player(p.name))
            if n > 400:  # very generous upper bound
                yield False, f"player {p.name} in {n} events (suspicious)"


ALL_CHECKS = (
    check_possession, check_goals_leq_shots, check_sot_leq_shots,
    check_goals_leq_sot, check_sot_equals_goals_plus_saves, check_xg_sum, check_saves, check_corners_from_events,
    check_fouls_from_events, check_cards_from_events, check_offsides_from_events,
    check_goal_events, check_subs_used, check_possession_time_nonneg,
    check_xi_size, check_no_player_over_concentration,
)


def validate(state: MatchState) -> List[Tuple[bool, str]]:
    problems: List[Tuple[bool, str]] = []
    for check in ALL_CHECKS:
        try:
            result = check(state)
            if isinstance(result, bool):
                result = [(result, check.__doc__ or "")]
            elif (isinstance(result, tuple) and len(result) == 2
                  and isinstance(result[0], bool)):
                result = [result]
            for ok, msg in result:
                if not ok:
                    problems.append((ok, f"{check.__name__}: {msg}"))
        except Exception as exc:  # pragma: no cover - defensive
            problems.append((False, f"{check.__name__} raised {exc!r}"))
    return problems


def is_valid(state: MatchState) -> bool:
    return not validate(state)


def assert_valid(state: MatchState) -> None:
    problems = validate(state)
    if problems:
        raise ValueError(f"Validation failed ({len(problems)}): "
                         + "; ".join(msg for _, msg in problems[:20]))