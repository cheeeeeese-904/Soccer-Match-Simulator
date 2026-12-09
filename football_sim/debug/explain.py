"""Match forensics (blueprint §57).

``explain(match, ...)`` answers "why did this happen" by walking the event
log and pulling out the causal calls that shaped a result: goal chains,
xG contributions, tactical changes, cards, keeper saves, momentum swings.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from football_sim.core.clock import minute_label
from football_sim.core.match_state import MatchState
from football_sim.debug.analyst import analyst_report
from football_sim.simulation import pitch
from football_sim.simulation.character import final_character, timeline_lines
from football_sim.statistics import analytics as A


def _team_name(st: MatchState, idx: int) -> str:
    return (st.home_team.name if idx == 0 else st.away_team.name) or ("H" if idx == 0 else "A")


_RESTART = ("KICKOFF", "POSSESSION_START", "CORNER", "FREE_KICK",
            "PENALTY_AWARD", "THROW_IN", "GOAL_KICK")


def _disallowed_goals(st: MatchState) -> dict:
    """Map each disallowed GOAL/PENALTY_GOAL index to its VAR reason.

    Returned as a dict rather than a set: the overturn event carries the
    *reason* ("goal disallowed (goal_offside)"), and the goal event's own
    note is the raw ``Chance.__repr__`` ("set_piece/cross d=7m ...").  The
    verdict line has to quote the former - printing the goal's note leaked
    the internal chance description into the report.
    """
    evs = st.events.events()
    dis: dict = {}
    pending: List[int] = []
    for idx, e in enumerate(evs):
        if e.type in ("GOAL", "PENALTY_GOAL"):
            pending.append(idx)
        elif e.type == "VAR_OVERTURN" and "disallowed" in (e.note or ""):
            if pending:
                dis[pending.pop()] = _var_reason(e.note or "")
    return dis


def _var_reason(note: str) -> str:
    """"goal disallowed (goal_offside)" -> "offside in the buildup"."""
    m = re.search(r"\((\w+)\)", note)
    if not m:
        return note
    situation = m.group(1)
    if situation.endswith("_offside"):
        return "offside in the buildup"
    if situation.endswith("_handball"):
        return "handball in the buildup"
    return situation.replace("_", " ")


def _opener(e) -> str:
    if e.type == "POSSESSION_START":
        z = pitch.zone_label(e.zone) if e.zone is not None else "? "
        return f"  Possession start ({z.lstrip() if isinstance(z, str) else z})"
    name = e.type.replace("_", " ").title()
    return f"  {name}"


def _human_shot_type(t: str) -> str:
    # Every value the Chance builders can emit has to be spelled out here:
    # the fallback returns the raw string, so an unmapped type leaks
    # snake_case into the report ("[free_kick_direct]").  Free kicks are
    # now logged as their own restart, which surfaced the direct branch -
    # "free_kick_direct" - that earlier reports almost never reached.
    return {"positional": "", "set_piece": "set piece",
            "through_ball": "through ball", "counter": "counter",
            "cross": "cross", "long_shot": "long shot",
            "individual": "solo run", "penalty": "penalty",
            "free_kick_direct": "direct free kick",
            "corner_header": "corner", "own_goal": "own goal",
            "rebound": "rebound"}.get(t, t)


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
        if (passes == 1 and scorer and last_pass and last_pass.player
                and last_pass.player != scorer):
            # One pass is the assist itself; "1-pass move, finished by X"
            # reads like a debugging counter.  Let the pass be the setup.
            out.append(f"  finished by {scorer} (set up by {last_pass.player})")
        else:
            head = f"{passes}-pass move"
            if scorer:
                head += f", finished by {scorer}"
            if last_pass and last_pass.player and last_pass.player != scorer:
                head += f" (set up by {last_pass.player})"
            out.append(f"  {head}")
    for n in notable:
        # A through ball or cross by the finisher reads as a self-assist
        # ("through ball by X ... finished by X") because the summary line
        # names the scorer first.  Keep the action but drop the name when it
        # is the same player - the ball still came through, he just did not
        # set himself up.
        if scorer:
            if n == f"through ball by {scorer}":
                n = "through ball into the box"
            elif n == f"cross by {scorer}":
                n = "cross into the box"
        out.append(f"  {n}")
    out.extend(shot)
    return out


def goal_report(st: MatchState) -> List[str]:
    """One block per goal: the attacking chain that produced it, with the
    running scoreline and VAR disallowances."""
    evs = st.events.events()
    disallowed = _disallowed_goals(st)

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
            # These two used to sit in *separate* elif arms below this
            # one, which is unreachable for THROUGH_BALL and CROSS: the
            # test above claims both types first, so the chain never
            # noted them.  Every goal finished off a defence-splitting
            # through ball (~225 a match-set) or a completed cross
            # (~141) silently lost its "through ball by X" / "cross by
            # X" line.
            if e.type == "THROUGH_BALL" and e.outcome == "defence_split":
                line = f"through ball by {e.player}"
                if not notable or notable[-1] != line:
                    notable.append(line)
            elif e.type == "CROSS" and e.outcome == "completed":
                line = f"cross by {e.player}"
                if not notable or notable[-1] != line:
                    notable.append(line)
        elif e.type == "DRIBBLE" and e.outcome == "beat":
            line = f"run by {e.player}"
            if not notable or notable[-1] != line:
                notable.append(line)
        elif e.type == "SHOT":
            shot.append(_shot_line(st, e))
        elif e.type in ("GOAL", "PENALTY_GOAL"):
            team = e.team if e.team in (0, 1) else 0
            if idx in disallowed:
                who = _team_name(st, team)
                # The chain belongs to the disallowed goal, so it prints
                # before the verdict.  It needs a header of its own: without
                # one the chain simply continued the previous goal's block
                # and read as part of that goal's buildup.
                lines.append(f"Goal ruled out: {minute_label(e.minute)} "
                             f"{who} ({e.player})")
                lines.extend(_chain(opener, passes, last_pass, notable, shot,
                                    scorer=e.player or ""))
                lines.append(f"  VAR: {disallowed[idx]}")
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
                # an own goal counts for the other side, so the scorer is
                # usually one of their players - say so, or the line reads
                # as a Beta goal by an Alpha player.
                if "own_goal" in (e.note or ""):
                    assist += " [own goal]"
                lines.append(f"{pre} -> {post}  {minute_label(e.minute)} "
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
    evs = st.events.events()
    disallowed = _disallowed_goals(st)
    entries: List[Tuple[float, int, str]] = []
    last_note = ["", ""]
    # tactical changes are the most "why did this happen" log entry
    for i, e in enumerate(evs):
        if e.type == "TACTICAL_CHANGE":
            key = e.team if e.team in (0, 1) else 0
            if e.note and e.note != last_note[key]:
                entries.append((e.minute or 0.0, i,
                                f"  Tactical change: {e.note}"))
                last_note[key] = e.note
        elif i in disallowed:
            # A chalked-off goal is a genuine momentum event and used to
            # vanish from this section entirely (the fallback explicitly
            # skipped disallowed goals).  The goals block explains the
            # buildup; here it belongs as a turning point in its own right.
            entries.append((
                e.minute or 0.0, i,
                f"  VAR: {minute_label(e.minute)} "
                f"{_team_name(st, e.team)} ({e.player}) - "
                f"goal disallowed ({disallowed[i]})"))
    if not any(text.startswith("  Tactical change:")
               for _, _, text in entries):
        # no tactical changes — fall back to goals and reds as the
        # natural "turning points" of the match
        for i, e in enumerate(evs):
            if i not in disallowed and e.type in ("GOAL", "PENALTY_GOAL") and e.team in (0, 1):
                entries.append((
                    e.minute or 0.0, i,
                    f"  Goal: {minute_label(e.minute)} {_team_name(st, e.team)} "
                    f"({e.player})"))
            elif e.type == "RED" and e.team in (0, 1):
                entries.append((
                    e.minute or 0.0, i,
                    f"  Red card: {minute_label(e.minute)} {_team_name(st, e.team)} "
                    f"({e.player})"))
    entries.sort(key=lambda t: (t[0], t[1]))
    return [text for _, _, text in entries]


def key_events(st: MatchState) -> List[str]:
    lines = [f"Possession: {st.possession_percentage()[0]:.0f}-{st.possession_percentage()[1]:.0f}",
             f"Shots {st.shots[0]}-{st.shots[1]}  SOT {st.shots_on_target[0]}-{st.shots_on_target[1]}",
             f"xG {st.xg[0]:.2f}-{st.xg[1]:.2f}  Corners {st.corners[0]}-{st.corners[1]}",
             f"Fouls {st.fouls[0]}-{st.fouls[1]}  Cards {sum(st.yellows)}Y/{sum(st.reds)}R",
             f"Offsides {st.offsides[0]}-{st.offsides[1]}  Saves {sum(st.saves)}"]
    kinds = {}
    disallowed_goals = A.disallowed_goal_events(st)
    for i, e in enumerate(st.events.events()):
        if i in disallowed_goals:
            continue
        # Overturned shots must not count as shots in event mix.
        if e.type == "VAR_OVERTURNED_SHOT":
            kinds["VAR_OVERTURNED_SHOT"] = kinds.get("VAR_OVERTURNED_SHOT", 0) + 1
            continue
        kinds[e.type] = kinds.get(e.type, 0) + 1
    # A blocked attempt is a shot attempt in match stats; merge BLOCK into
    # SHOT for the event-mix display so it reconciles with team/half totals.
    if kinds.get("BLOCK"):
        kinds["SHOT"] = kinds.get("SHOT", 0) + kinds.pop("BLOCK")
    top = sorted(kinds.items(), key=lambda kv: -kv[1])[:10]
    if "SHOT" not in {k for k, _ in top} and kinds.get("SHOT"):
        # Keep shots visible even when they fall outside the top slice.
        if len(top) >= 10:
            top = top[:9]
        top.append(("SHOT", kinds["SHOT"]))
    lines.append("Event mix: " + ", ".join(f"{k} {v}" for k, v in top))
    return lines


def _half_split_lines(st: MatchState) -> List[str]:
    """Per-half shots / on-target / xG split from the shot events.

    A shot counts as on-target when the event logged straight after the
    SHOT records a save or a goal; blocked shots are never on-target.
    The per-half SOT is only shown when it reconciles with the state
    counters (a shot on the final whistle can leave no result event).
    """
    evs = st.events.events()
    disallowed_goals = A.disallowed_goal_events(st)
    first = {"shots": [0, 0], "sot": [0, 0], "xg": [0.0, 0.0]}
    second = {"shots": [0, 0], "sot": [0, 0], "xg": [0.0, 0.0]}
    for i, e in enumerate(evs):
        if e.type not in ("SHOT", "BLOCK"):
            continue
        if e.type == "VAR_OVERTURNED_SHOT":
            continue
        t = e.team if e.team in (0, 1) else 0
        half = first if (e.minute or 0) < 45 else second
        half["shots"][t] += 1
        half["xg"][t] += e.xg or 0.0
        if e.type == "BLOCK" or e.outcome == "block":
            continue
        nxt = evs[i + 1] if i + 1 < len(evs) else None
        if nxt is not None and nxt.type in ("SAVE", "GOAL", "PENALTY_GOAL"):
            if (i + 1) in disallowed_goals:
                continue
            half["sot"][t] += 1
    total_sot = [first["sot"][0] + second["sot"][0],
                 first["sot"][1] + second["sot"][1]]
    show_sot = total_sot == list(st.shots_on_target)
    # The halves are rounded independently, so 1.81 + 0.97 could be printed
    # under a 2.79 total.  Nudge the larger half by one cent when the
    # displayed sum is off, keeping "Half by half" reconcilable with the xG
    # row in the team table (the adjustment is below printed precision).
    shown = {"first": [float(format(first["xg"][t], ".2f")) for t in (0, 1)],
             "second": [float(format(second["xg"][t], ".2f")) for t in (0, 1)]}
    for t in (0, 1):
        total = float(format(st.xg[t], ".2f"))
        gap = round(total - (shown["first"][t] + shown["second"][t]), 2)
        if gap and abs(gap) <= 0.03:
            key = "first" if shown["first"][t] >= shown["second"][t] else "second"
            shown[key][t] = round(shown[key][t] + gap, 2)
    out: List[str] = []
    for label, half, key in (("1st half", first, "first"),
                             ("2nd half" + ("/ET" if st.extra_time_played else ""),
                              second, "second")):
        line = f"  {label:<13} shots {half['shots'][0]:>2}-{half['shots'][1]:<2}"
        if show_sot:
            line += f"  SOT {half['sot'][0]:>2}-{half['sot'][1]:<2}"
        line += f"  xG {shown[key][0]:.2f}-{shown[key][1]:.2f}"
        out.append(line)
    return out


def explain(st: MatchState) -> str:
    block = ["{h} {sh}-{sa} {a}".format(
        h=_team_name(st, 0), a=_team_name(st, 1), sh=st.score[0], sa=st.score[1]),
        "",
        "--- Analyst summary ---"]
    block += analyst_report(st).splitlines()
    block += ["", "--- Goals (with attack chains) ---"]
    block += goal_report(st)
    block += ["", "--- Turning points / tactical ---"]
    block += turning_points_report(st) or ["  (no goals, reds, or tactical changes)"]
    block += ["", "--- Match character ---"]
    block += timeline_lines(st)
    block += ["", "--- Match stats ---"]
    block += key_events(st)
    block += ["", "--- Team stats ---"]
    block += A.analytics_table(A.analyze_match(st)).splitlines()
    block += ["", "--- Half by half ---"]
    block += _half_split_lines(st)
    block += ["", "--- Player involvement ---"]
    block += A.player_table(st).splitlines()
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
        rows.append(f"{minute_label(e.minute)} {team} xG {d.get('xg', 0):.2f}  "
                    f"{d.get('shot_type', '?')}" + (" (blocked)" if d.get("blocked") else ""))
    return rows
