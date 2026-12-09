"""Penalty shootout (section 44 of the blueprint).

Individual players take the kicks — penalty ability, composure and fatigue
matter, as does the pressure of the scoreline and the kick number.  The
order of takers matters: teams send their best takers early, but pressure
builds.
"""

from __future__ import annotations

from typing import Dict

from football_sim.core.match_state import MatchState
from football_sim.simulation.duels import weighted_attr

ROUNDS = 5


def best_takers(team, n: int = 5) -> list:
    pool = [p for p in team.on_pitch() if p.current_role != "GK" and not p.red_card]
    pool = sorted(pool, key=lambda p: weighted_attr(p, ("finishing", "composure", "shot_power")),
                  reverse=True)
    if len(pool) < n:
        extras = [p for p in team.squad if p not in pool and not p.red_card]
        pool += extras[: n - len(pool)]
    return pool[:n]


def _take_kick(state: MatchState, team_idx: int, taker, kick_no: int,
               sq: list) -> str:
    rng = state.rng
    pressure = 0.3 + kick_no * 0.02 + abs(sq[0] - sq[1]) * 0.05
    p_goal = (0.78
              + (taker.effective_attr("finishing") - 60) / 100.0 * 0.12
              + (taker.effective_attr("composure") - 60) / 100.0 * 0.08)
    p_goal -= pressure * 0.13
    p_goal -= taker.fatigue / 100.0 * 0.04

    keeper = state.team(1 - team_idx).goalkeeper()
    save_bias = max(0.0, (keeper.effective_attr("gk_reflexes") - 55) / 100.0 * 0.12)

    r = rng.rand()
    if r >= p_goal:
        outcome = "miss" if rng.chance(0.4, "shootout_miss") else "save"
    else:
        outcome = "goal"
    return outcome


def shootout(state: MatchState, home_first: bool = True) -> Dict:
    """Run the shootout, log SHOOTOUT events, set score/winner on state."""
    home, away = state.home_team, state.away_team
    takers_home = best_takers(home, 11)
    takers_away = best_takers(away, 11)

    score = [0, 0]
    results: list = []
    kick_order: list = []
    home_idx = 0
    kick_no = 0
    # helper to advance a team's taker pointer without repeating a taker
    ptr = [0, 0]
    used = [set(), set()]

    def next_taker(team_idx: int):
        pool = takers_home if team_idx == 0 else takers_away
        if not pool:
            squad = [p for p in state.team(team_idx).squad if not p.red_card]
            return squad[0] if squad else state.team(team_idx).goalkeeper()
        for _ in range(len(pool)):
            t = pool[ptr[team_idx] % len(pool)]
            ptr[team_idx] += 1
            if t.player_id not in used[team_idx]:
                used[team_idx].add(t.player_id)
                return t
        return pool[ptr[team_idx] % len(pool)]

    while kick_no < ROUNDS * 2:
        for team_idx in (0, 1):
            taker = next_taker(team_idx)
            outcome = _take_kick(state, team_idx, taker, kick_no, score)
            if outcome == "goal":
                score[team_idx] += 1
            results.append(outcome)
            kick_order.append((team_idx, taker.name))
            state.add_event("SHOOTOUT", team=team_idx, player=taker.name,
                            outcome=outcome)
            kick_no += 1
        # after each full round check for an unbeatable lead
        if score[0] != score[1]:
            rounds_done = kick_no // 2
            remaining = ROUNDS - rounds_done
            if score[0] > score[1] + remaining or score[1] > score[0] + remaining:
                break

    # sudden death if tied after 5 rounds
    while score[0] == score[1]:
        for team_idx in (0, 1):
            taker = next_taker(team_idx)
            outcome = _take_kick(state, team_idx, taker, kick_no, score)
            if outcome == "goal":
                score[team_idx] += 1
            results.append(outcome)
            kick_order.append((team_idx, taker.name))
            state.add_event("SHOOTOUT", team=team_idx, player=taker.name,
                            outcome=outcome)
            kick_no += 1
            if score[0] != score[1]:
                break

    state.shootout_score = score
    state.shootout = results
    state.winner = 0 if score[0] > score[1] else 1
    return {"score": score, "winner": state.winner, "results": results,
            "order": kick_order}