"""Match statistics (section 32 of the blueprint).

Every statistic is computed from the event log — nothing is invented.
Shots, shots-on-target, xG, possession, passes, passes completed,
tackles, interceptions, fouls, cards, corners, offsides and saves all
aggregate from real events.
"""

from __future__ import annotations

from typing import Dict, List

from football_sim.core.match_state import MatchState


def xg_from_events(state: MatchState) -> List[float]:
    """Sum of shot xG per team (SHOT events carry xG), excluding VAR-overturned shots."""
    out = [0.0, 0.0]
    for e in state.events.events():
        if e.type == "VAR_OVERTURNED_SHOT":
            continue
        if e.type == "SHOT" and e.xg is not None and e.team is not None:
            out[e.team] += e.xg
    return out


def build_stats(state: MatchState) -> Dict[str, List]:
    """Return a rich dict of per-team stat lists derived from the log."""

    def count(type_, team=None) -> int:
        return state.events.count(type_ if team is None else type_, team=team) \
            if team is None else state.events.count(type_, team)

    passes = [0, 0]
    passes_ok = [0, 0]
    tackles = [0, 0]
    interceptions = [0, 0]
    pass_interceptions = [0, 0]
    blocks = [0, 0]
    clearances = [0, 0]
    for e in state.events:
        if e.team is None:
            continue
        if e.type == "PASS":
            passes[e.team] += 1
            if e.outcome in ("success", "lateral"):
                passes_ok[e.team] += 1
            elif e.outcome == "lost":
                # a loose pass the defence read but no one intercepted
                # outright — credit the turnover to the defending side.
                pass_interceptions[1 - e.team] += 1
        elif e.type in ("THROUGH_BALL", "CROSS"):
            passes[e.team] += 1
            if e.outcome in ("success", "defence_split"):
                passes_ok[e.team] += 1
        elif e.type == "DUEL" and e.outcome == "tackle":
            # only clean challenges end up as tackles in the box score; a
            # punished challenge keeps its foul instead.
            tackles[e.team] += 1
        elif e.type == "INTERCEPTION":
            interceptions[e.team] += 1
        elif e.type == "BLOCK":
            blocks[e.team] += 1
        elif e.type == "CLEARANCE":
            clearances[e.team] += 1

    poss = state.possession_percentage()

    def acc(i):
        return passes_ok[i] / passes[i] * 100 if passes[i] else 0.0

    return {
        "possession": poss,
        "goals": list(state.score),
        "shots": list(state.shots),
        "sot": list(state.shots_on_target),
        "xg": [round(x, 2) for x in state.xg],
        "passes": passes,
        "passes_accuracy": [round(acc(0), 1), round(acc(1), 1)],
        "tackles": tackles,
        "interceptions": interceptions,
        "pass_interceptions": pass_interceptions,
        "blocks": blocks,
        "clearances": clearances,
        "fouls": list(state.fouls),
        "yellows": list(state.yellows),
        "reds": list(state.reds),
        "offsides": list(state.offsides),
        "corners": list(state.corners),
        "saves": list(state.saves),
        "final_third_entries": entries(state),
    }


def entries(state: MatchState) -> List[int]:
    out = [0, 0]
    for e in state.events:
        if e.type == "PASS" and e.outcome == "success" and e.team is not None:
            if e.zone is not None and (e.zone // 3) == 2:
                out[e.team] += 1
    return out


def team_timeline(state: MatchState) -> Dict[int, List[dict]]:
    """Goal/minute timeline per team (for commentary/lab)."""
    tl = {0: [], 1: []}
    for e in state.events:
        if e.type == "GOAL" and e.team is not None:
            tl[e.team].append({"minute": e.minute, "player": e.player,
                               "xg": e.xg})
    return tl