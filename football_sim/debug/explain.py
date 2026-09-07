"""Match forensics (blueprint §57).

``explain(match, ...)`` answers "why did this happen" by walking the event
log and pulling out the causal calls that shaped a result: goal chains,
xG contributions, tactical changes, cards, keeper saves, momentum swings.
"""

from __future__ import annotations

from typing import List, Tuple

from football_sim.core.match_state import MatchState
from football_sim.simulation import pitch
from football_sim.simulation.character import final_character, timeline_lines


def _team_name(st: MatchState, idx: int) -> str:
    return (st.home_team.name if idx == 0 else st.away_team.name) or ("H" if idx == 0 else "A")


_RESTART = ("KICKOFF", "POSSESSION_START", "CORNER", "FREE_KICK",
            "PENALTY_AWARD", "THROW_IN", "GOAL_KICK")


def _opener(e) -> str:
    if e.type == "POSSESSION_START":
        z = pitch.zone_label(e.zone) if e.zone is not None else "? "
        return f"  Possession start ({z.lstrip() if isinstance(z, str) else z})"
    name = e.type.replace("_", " ").title()
    return f"  {name}"


def _human_shot_type(t: str) -> str:
    return {"positional": "", "set_piece": "set piece",
            "through_ball": "through ball", "counter": "counter",
            "cross": "cross", "long_shot": "long shot",
            "individual": "solo run", "penalty": "penalty"}.get(t, t)


def _shot_line(st: MatchState, e) -> str:
    d = e.data or {}
    qual = []
    st_text = _human_shot_type(d.get("shot_type") or "")
    if st_text:
        qual.append(st_text)
    body = d.get("body_part")
    if body == "head":
        qual.append("header")
    elif body and body != "foot":
        qual.append(body)
    if d.get("blocked"):
        qual.append("blocked")
    if (e.note or "").startswith("penalty"):
        qual.append("penalty")
    x = d.get("xg")
    if not isinstance(x, (int, float)):
        x = e.xg
    xg = f"xG {x:.2f}" if isinstance(x, (int, float)) else ""
    who = f" ({e.player})" if e.player else ""
    return (f"  {_team_name(st, e.team)}: shot{who}"
            + (f" {xg}" if xg else "")
            + (f" [{', '.join(qual)}]" if qual else ""))


def _chain(opener: str, passes: int, last_pass, notable: List[str],
           shot: List[str], scorer: str = "") -> List[str]:
    out = []
    if opener:
        out.append(opener)
    if passes:
        head = f"{passes}-pass move"
        if scorer:
            head += f", finished by {scorer}"
        if last_pass and last_pass.player and last_pass.player != scorer:
            head += f" (set up by {last_pass.player})"
        out.append(f"  {head}")
    out.extend(f"  {n}" for n in notable)
    out.extend(shot)
    return out


def goal_report(st: MatchState) -> List[str]:
    """One block per goal: the attacking chain that produced it, with the
    running scoreline and VAR disallowances."""
    evs = st.events.events()

    # which scored GOAL events were later overturned by VAR?
    disallowed = set()
    pending: List[int] = []
    for idx, e in enumerate(evs):
        if e.type in ("GOAL", "PENALTY_GOAL"):
            pending.append(idx)
        elif e.type == "VAR_OVERTURN" and "disallowed" in (e.note or ""):
            if pending:
                disallowed.add(pending.pop())

    lines: List[str] = []
    shot: List[str] = []
    opener = ""
    passes = 0
    last_pass = None
    notable: List[str] = []
    actual = [0, 0]
    for idx, e in enumerate(evs):
        if e.type in _RESTART:
            opener = _opener(e)
            shot = []
            passes = 0
            last_pass = None
            notable = []
        elif e.type in ("PASS", "THROUGH_BALL", "CROSS"):
            passes += 1
            last_pass = e
        elif e.type == "THROUGH_BALL" and e.outcome == "defence_split":
            notable.append(f"through ball by {e.player}")
        elif e.type == "CROSS" and e.outcome == "completed":
            notable.append(f"cross by {e.player}")
        elif e.type == "DRIBBLE" and e.outcome == "beat":
            notable.append(f"run by {e.player}")
        elif e.type == "SHOT":
            shot.append(_shot_line(st, e))
        elif e.type in ("GOAL", "PENALTY_GOAL"):
            team = e.team if e.team in (0, 1) else 0
            if idx in disallowed:
                lines.append(f"VAR disallows a {_team_name(st, team)} 'goal' "
                             f"({e.player}) - {e.note}")
            else:
                pre = f"{actual[0]}-{actual[1]}"
                actual[team] += 1
                post = f"{actual[0]}-{actual[1]}"
                # Realism correction:  suppress the "(assist X)" tag
                # when X is the same player as the scorer.  This
                # happens when the scorer is also the crosser or
                # the assister of his own goal (e.g. a corner
                # taken short, or a Fred-on-Fred goal where Fred
                # both crossed and finished).  Real broadcasts
                # never tag a player as "assisting himself".
                assist = ""
                if (e.secondary and e.player
                        and e.secondary != e.player):
                    assist = f" (assist {e.secondary})"
                lines.append(f"{pre} -> {post}  {int(e.minute)}' "
                             f"{_team_name(st, team)} goal ({e.player}){assist}")
            lines.extend(_chain(opener, passes, last_pass, notable, shot,
                                scorer=e.player or ""))
            opener = ""
            shot = []
            passes = 0
            last_pass = None
            notable = []
    return lines or ["No goals."]


def turning_points_report(st: MatchState) -> List[str]:
    """Tactical changes, reds, and goals that shifted momentum.

    Realism correction vs the simple base cut:  previously this
    function returned ``[]`` whenever no TACTICAL_CHANGE event had
    fired (which under the diff-gated checkpoint logic happens for
    the bulk of matches).  That left the analyse output's
    "Turning points / tactical" section reading
    ``(none logged)`` even when the scoreline had clearly
    changed.  We now fall back to the goals themselves — a goal is
    the canonical "turning point" — so the section is never empty
    unless the match was truly 0-0 with no reds and no tactical
    changes.
    """
    lines: List[str] = []
    last_note = ["", ""]
    # tactical changes are the most "why did this happen" log entry
    for e in st.events.events():
        if e.type == "TACTICAL_CHANGE":
            key = e.team if e.team in (0, 1) else 0
            if e.note and e.note != last_note[key]:
                lines.append(f"  Tactical change: {e.note}")
                last_note[key] = e.note
    if not lines:
        # no tactical changes — fall back to goals and reds as the
        # natural "turning points" of the match
        for e in st.events.events():
            if e.type in ("GOAL", "PENALTY_GOAL") and e.team in (0, 1):
                lines.append(
                    f"  Goal: {int(e.minute)}' {_team_name(st, e.team)} "
                    f"({e.player})"
                )
            elif e.type == "RED" and e.team in (0, 1):
                lines.append(
                    f"  Red card: {int(e.minute)}' {_team_name(st, e.team)} "
                    f"({e.player})"
                )
    return lines


def key_events(st: MatchState) -> List[str]:
    lines = [f"Possession: {st.possession_percentage()[0]:.0f}-{st.possession_percentage()[1]:.0f}",
             f"Shots {st.shots[0]}-{st.shots[1]}  SOT {st.shots_on_target[0]}-{st.shots_on_target[1]}",
             f"xG {st.xg[0]:.2f}-{st.xg[1]:.2f}  Corners {st.corners[0]}-{st.corners[1]}",
             f"Fouls {st.fouls[0]}-{st.fouls[1]}  Cards {sum(st.yellows)}Y/{sum(st.reds)}R",
             f"Offsides {st.offsides[0]}-{st.offsides[1]}  Saves {sum(st.saves)}"]
    kinds = {}
    for e in st.events.events():
        kinds[e.type] = kinds.get(e.type, 0) + 1
    top = sorted(kinds.items(), key=lambda kv: -kv[1])[:8]
    lines.append("Event mix: " + ", ".join(f"{k} {v}" for k, v in top))
    return lines


def explain(st: MatchState) -> str:
    block = ["Score:  {h} {sh} - {sa} {a}".format(
        h=_team_name(st, 0), a=_team_name(st, 1), sh=st.score[0], sa=st.score[1]),
        "",
        "--- Goals (with attack chains) ---"]
    block += goal_report(st)
    block += ["", "--- Turning points / tactical ---"]
    block += turning_points_report(st) or ["  (no goals, reds, or tactical changes)"]
    block += ["", "--- Match character ---"]
    block += timeline_lines(st)
    block += ["", "--- Match stats ---"]
    block += key_events(st)
    if st.shootout_score is not None:
        block.append(f"Shootout: {st.shootout_score[0]}-{st.shootout_score[1]}")
    return "\n".join(block)


def shot_list(st: MatchState) -> List[str]:
    rows = []
    for e in st.events.events():
        if e.type != "SHOT":
            continue
        d = e.data or {}
        team = _team_name(st, e.team).ljust(8)
        rows.append(f"{int(e.minute)}' {team} xG {d.get('xg', 0):.2f}  "
                    f"{d.get('shot_type', '?')}" + (" (blocked)" if d.get("blocked") else ""))
    return rows
