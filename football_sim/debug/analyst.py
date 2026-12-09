"""Analyst-style match narratives (blueprint §57).

``analyst_report(state)`` turns the event log into a readable match report
written in the voice of a TV football analyst: the story of how the result
happened, what each team did, and who the pivotal performers were.  Every
claim is derived from the log (xG, chains, cards, tactical changes, ratings)
-- nothing is fabricated, and the text is deterministic for a given match.

Run a demo with:  ``python -m football_sim.debug.analyst``
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from football_sim.core.clock import minute_label
from football_sim.core.match_state import MatchState
from football_sim.statistics import analytics as A


def team_name(state: MatchState, idx: int) -> str:
    return (state.team(idx).name) or f"Team {idx + 1}"


def _possessive(name: str) -> str:
    """Team-name possessive: "Rovers' way", not "Rovers's way"."""
    return f"{name}'" if name.lower().endswith("s") else f"{name}'s"


# ---------------------------------------------------------------------------
#  Building blocks
# ---------------------------------------------------------------------------

def _goals_timeline(state: MatchState) -> List[Tuple[float, int, str, str]]:
    """(minute, team_idx, scorer, kind) for every goal that stood.

    ``team_idx`` is the side the goal *benefits*.  For an own goal the named
    player belongs to the other team, so ``kind`` stays ``"own"`` and the
    caller must not read the name as a scorer for ``team_idx``.
    """
    disallowed = _disallowed_goals(state)
    out: List[Tuple[float, int, str, str]] = []
    for i, e in enumerate(state.events):
        if e.type in ("GOAL", "PENALTY_GOAL") and i not in disallowed:
            if "own_goal" in (e.note or ""):
                kind = "own"
            elif e.type == "PENALTY_GOAL":
                kind = "penalty"
            else:
                kind = "goal"
            out.append((e.minute, e.team or 0, e.player or "?", kind))
    return out


def _disallowed_goals(state: MatchState) -> set:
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


def _first_half(state: MatchState, e) -> bool:
    return bool(state.clock and (e.minute or 0) < 45)


def _half_splits(state: MatchState) -> Tuple[List[int], List[int],
                                             List[float], List[float]]:
    """Per-half (shots, on-target, xG) for each team, first and second 45."""
    shots = [[0, 0], [0, 0]]
    sot = [[0, 0], [0, 0]]
    xg = [[0.0, 0.0], [0.0, 0.0]]
    disallowed_shots = set()
    # include both legacy/index-based and explicit overturned shot tags
    try:
        from football_sim.statistics import analytics as _A
        disallowed_shots = _A.disallowed_goal_shot_events(state)
    except Exception:
        disallowed_shots = set()
    for i, e in enumerate(state.events.events()):
        if e.type not in ("SHOT", "BLOCK"):
            continue
        if i in disallowed_shots or e.type == "VAR_OVERTURNED_SHOT":
            continue
        first = 0 if _first_half(state, e) else 1
        team = e.team if e.team in (0, 1) else 0
        shots[first][team] += 1
        if e.type != "BLOCK" and e.outcome in ("goal", "save", "post", "on"):
            sot[first][team] += 1
        xg[first][team] += e.xg or 0.0
    return shots[0], shots[1], sot, xg


# ---------------------------------------------------------------------------
#  Narrative sections
# ---------------------------------------------------------------------------

def _lead(state: MatchState) -> str:
    h, away = team_name(state, 0), team_name(state, 1)
    sc = state.score
    goals = _goals_timeline(state)
    result_phrase: str
    if state.shootout_score is not None:
        sw = state.shootout_score
        wn = 0 if sw[0] > sw[1] else 1
        wl = 1 - wn
        result_phrase = (
            f"{team_name(state, wn)} beat {team_name(state, wl)} "
            f"{sc[0]}-{sc[1]} on penalties ({max(sw)}-{min(sw)})")
    elif state.extra_time_played:
        winner = 0 if sc[0] > sc[1] else 1
        # name the winner first, so the scoreline must follow that order too;
        # "Beta Rovers came through 1-2" read as Beta 1, Alpha 2.
        loser = 1 - winner
        wsc = f"{sc[0]}-{sc[1]}" if winner == 0 else f"{sc[1]}-{sc[0]}"
        result_phrase = (f"{team_name(state, winner)} came through {wsc} "
                         f"after extra time vs {team_name(state, loser)}")
    elif sc[0] == sc[1]:
        result_phrase = f"{h} and {away} played out a {sc[0]}-{sc[1]} draw"
    else:
        wn = 0 if sc[0] > sc[1] else 1
        wl = 1 - wn
        # the winner is named first, so the scoreline has to be written in
        # the same order - "Beta Rovers beat Alpha United 1-2" read as
        # Beta 1, Alpha 2 and contradicted the sentence it was in.
        wsc = f"{sc[0]}-{sc[1]}" if wn == 0 else f"{sc[1]}-{sc[0]}"
        result_phrase = f"{team_name(state, wn)} beat {team_name(state, wl)} {wsc}"

    if not goals:
        return f"{result_phrase}, a stubborn afternoon at the office."

    timed = ", ".join(
        f"{minute_label(m)} {team_name(state, t)} "
        f"({p}{' own goal' if k == 'own' else ''}"
        f"{' pen' if k == 'penalty' else ''})"
        for m, t, p, k in goals)
    return f"{result_phrase}. The goals came in order: {timed}."


def _flow(state: MatchState) -> str:
    names = [team_name(state, 0), team_name(state, 1)]
    shots_f, shots_s, sot, xgs = _half_splits(state)
    parts = []
    for label, sh, sa, xg in (("first", shots_f[0], shots_f[1], xgs[0]),
                              ("second", shots_s[0], shots_s[1], xgs[1])):
        xh, xa = xg
        margin = abs(sh - sa)
        if margin >= 3:
            dom = 0 if sh >= sa else 1
            # show the count in the dominant team's order, not home-first
            lead_n, trail_n = (sh, sa) if dom == 0 else (sa, sh)
            parts.append(f"In the {label} half, {names[dom]} dominated "
                         f"the shot count: {lead_n}-{trail_n}")
        elif margin == 0 and abs(xh - xa) < 0.2:
            parts.append(f"The {label} half was a tight, even affair "
                         f"(xG {xh:.1f}-{xa:.1f})")
        else:
            shot_lead = 0 if sh > sa else (1 if sa > sh else None)
            # Require a meaningful xG gap before claiming tilt (avoid 0.9-0.9 rounding).
            xg_gap = abs(xh - xa)
            xg_lead = 0 if xh > xa and xg_gap >= 0.15 else (1 if xa > xh and xg_gap >= 0.15 else None)
            if shot_lead is not None and xg_lead is not None and shot_lead != xg_lead:
                # Split dominance: quality and volume disagree.
                xg_n, xg_o = (xh, xa) if xg_lead == 0 else (xa, xh)
                sh_n, sh_o = (sh, sa) if shot_lead == 0 else (sa, sh)
                parts.append(
                    f"In the {label} half, {names[xg_lead]} created the better chances "
                    f"(xG {xg_n:.1f}-{xg_o:.1f}), though {names[shot_lead]} led the shot count "
                    f"({sh_n}-{sh_o})")
                continue
            if xg_lead is None and shot_lead is None:
                parts.append(f"The {label} half was a tight, even affair "
                             f"(xG {xh:.1f}-{xa:.1f})")
                continue
            # Same team leads both, or only one metric has a meaningful lead.
            lead = xg_lead if xg_lead is not None else shot_lead
            lsh, lsa = (sh, sa) if lead == 0 else (sa, sh)
            lxh, lxa = (xh, xa) if lead == 0 else (xa, xh)
            parts.append(f"The {label} half tilted {_possessive(names[lead])} way "
                         f"(shots {lsh}-{lsa}, xG {lxh:.1f}-{lxa:.1f})")
    poss = state.possession_percentage()
    poss_lead = 0 if poss[0] >= poss[1] else 1
    # a dead-even split is not "went to" anybody
    if abs(poss[0] - poss[1]) < 1.0:
        parts.append(f"Possession was even ({poss[0]:.0f}%)")
    else:
        parts.append(f"Overall possession went to {names[poss_lead]} "
                     f"({poss[poss_lead]:.0f}%)")
    # Woodwork tally: every POST event is a shot that rattled the frame.
    posts = [0, 0]
    for e in state.events:
        if e.type == "POST" and e.team in (0, 1):
            posts[e.team] += 1
    if sum(posts):
        if posts[0] == posts[1]:
            parts.append(f"The woodwork was struck {posts[0]} "
                         f"time{'s' if posts[0] != 1 else ''} on each side")
        else:
            leader = 0 if posts[0] > posts[1] else 1
            lr, ot = (posts[0], posts[1]) if leader == 0 else (posts[1], posts[0])
            times = "time" if lr == 1 else "times"
            if ot == 0:
                # "rattled the frame 1 time to 0" reads like a scoreline;
                # name the other side's blank instead.
                parts.append(f"{names[leader]} rattled the frame {lr} {times}; "
                             f"{names[1 - leader]} did not")
            else:
                parts.append(f"{names[leader]} rattled the frame {lr} {times} "
                             f"to {ot}")
    return ". ".join(parts) + "."


def _substitutions(state: MatchState) -> str:
    """A paragraph on who came on, when, and any fresh-legs impact.

    Rather than listing every sub, we surface the narrative-worthy ones:
    goal/assist contributors, plus minders of a lead.  The event carries
    ``player`` (the player ON), ``secondary`` (the player OFF) and a
    ``note`` with the role.
    """
    names = [team_name(state, 0), team_name(state, 1)]
    subs: List[Tuple[float, int, str, str, str]] = []
    for e in state.events:
        if e.type == "SUBSTITUTION":
            idx = e.team if e.team in (0, 1) else 0
            subs.append((e.minute or 0.0, idx, e.player or "?", e.secondary or "?", e.note or ""))
    if not subs:
        return ""
    subs.sort()
    # impact shorts: did any sub register a goal that stood?  A VAR-overturned
    # goal does not count - crediting a substitute with scoring it, and then
    # naming them as the game-changing introduction, contradicted the same
    # report's turning points.  Keyed by (team, name): an own goal is credited
    # to the *opponent* on the GOAL event, so a name-only index made a
    # defender who put through his own net look like his own side's match
    # winner.
    disallowed = _disallowed_goals(state)
    by_name: Dict[Tuple[int, str], int] = {}
    # Whether a substitute's goal actually changed the game, or was only a
    # consolation: a 96' seventh-goal reply in a 7-1 defeat is a real goal
    # but not a "game-changing introduction".  A goal counts when it did
    # not leave the scorer's side still two or more down (i.e. it tied the
    # game, put them ahead, or pulled it back to within one).
    impactful: Dict[Tuple[int, str], bool] = {}
    running = [0, 0]
    for i, e in enumerate(state.events):
        if e.type not in ("GOAL", "PENALTY_GOAL") or i in disallowed:
            continue
        team = e.team if e.team in (0, 1) else 0
        before = list(running)
        running[team] += 1
        after = list(running)
        if "own_goal" in (e.note or "") or not e.player:
            continue
        key = (team, e.player)
        by_name[key] = by_name.get(key, 0) + 1
        mattered = not (before[team] - before[1 - team] <= -2
                        and after[team] - after[1 - team] <= -2)
        impactful[key] = impactful.get(key, False) or mattered
    parts: List[str] = []
    for minute, idx, on, off, note in subs:
        scored = by_name.get((idx, on), 0)
        goal_note = ""
        if scored:
            # Name the scorer explicitly: "brought on A for B, who then
            # scored" reads as if B (the player going off) scored, since B
            # is the nearest name.  The substitute is the one who scored.
            goal_note = (", and the substitute scored"
                         if scored == 1 else
                         f", and the substitute netted {scored}")
        would = "brought on"
        parts.append(f"{minute_label(minute)} {names[idx]} {would} {on} for {off}"
                     + goal_note)
    txt = "The managers turned to their benches: " + "; ".join(parts) + "."
    # a sub that won the game deserves its own sentence
    winning_subs = []
    for minute, idx, on, off, note in subs:
        if impactful.get((idx, on)):
            winning_subs.append(f"{on} ({minute_label(minute)})")
    if winning_subs:
        wl = " and ".join(winning_subs)
        if len(winning_subs) == 1:
            txt += f" The game-changing introduction was {wl}."
        else:
            txt += f" The game-changing introductions were {wl}."
    return txt


def _pct_field(note: str, key: str, default: float = 50.0) -> float:
    """Read a ``key=NN%`` field out of a tactical-change note."""
    marker = f"{key}="
    if marker not in note:
        return default
    raw = note.split(marker, 1)[-1].split("%", 1)[0].strip()
    try:
        return float(raw)
    except ValueError:
        return default


def _tactics(state: MatchState) -> str:
    names = [team_name(state, 0), team_name(state, 1)]
    changes: List[str] = []
    seen: set = set()
    # style, formation, risk, pressing, defensive line, tempo
    prev: Dict[int, Optional[Tuple[str, str, float, float, float, float]]] = {
        0: None, 1: None}
    for idx in (0, 1):
        try:
            t = None
            opening = state.opening_tactics if hasattr(state, "opening_tactics") else None
            if opening and opening[idx] is not None:
                t = opening[idx]
            else:
                t = (state.home_team if idx == 0 else state.away_team).tactic
            st_ = t.settings if t is not None else {}
            frm = st_.get("formation")
            if isinstance(frm, dict):
                from football_sim.teams.formation import label as form_label
                frm = form_label(frm)
            prev[idx] = (st_.get("style"), frm,
                         float(st_.get("risk", 0.5) or 0) * 100.0,
                         float(st_.get("pressing", 0.5) or 0) * 100.0,
                         float(st_.get("defensive_line", 0.5) or 0) * 100.0,
                         float(st_.get("tempo", 0.5) or 0) * 100.0)
        except Exception:
            prev[idx] = None
    # Score at each tactical change, so "shut the game down" is only used
    # for a side that is actually protecting a lead.  Checkpoint changes
    # carry no (leading)/(chasing) tag, so the running tally decides; a
    # VAR-overturned goal is skipped just as the table skips it.
    disallowed = A.disallowed_goal_events(state)
    running = [0, 0]
    for ev_idx, e in enumerate(state.events):
        if (ev_idx not in disallowed
                and e.type in ("GOAL", "PENALTY_GOAL")
                and e.team in (0, 1)):
            running[e.team] += 1
            continue
        if e.type != "TACTICAL_CHANGE":
            continue
        idx = e.team if e.team in (0, 1) else 0
        raw = (e.note or "").split(": ", 1)[-1]
        if "/" not in raw:
            continue
        style, rest = raw.split("/", 1)
        frm = rest.split(" ", 1)[0]
        risk_v = _pct_field(rest, "risk")
        press_v = _pct_field(rest, "press")
        line_v = _pct_field(rest, "line")
        temp_v = _pct_field(rest, "temp")
        # the note carries "(leading)" / "(conceded)" / "(chasing)" - the
        # match state the change was made in, which decides how it reads.
        # It is followed by " @ NN'", so match anywhere rather than testing
        # the tail: an earlier endswith(")") test never matched and every
        # change read as if it had been made while ahead.
        tag_m = re.search(r"\((leading|conceded|level|chasing)\)", rest)
        state_tag = tag_m.group(1) if tag_m else ""
        p = prev[idx]
        if p is None:
            prev[idx] = (style, frm, risk_v, press_v, line_v, temp_v)
            continue
        text = ""
        if frm != p[1]:
            text = f"{names[idx]} shifted to {frm} ({minute_label(e.minute)})"
        elif risk_v - p[2] >= 10.0:
            # "Raised the intensity" rather than "pushed up": the same block
            # may show a very deep line (line=20), so a spatial verb reads as
            # a contradiction even though the change is about tempo/risk.
            if press_v <= 30.0 and line_v <= 30.0 and temp_v <= 50.0:
                # ...and the reverse contradiction: a low_block side can tick
                # its risk knob up a notch (e.g. 4% -> 14%) while still camped
                # on the edge of its own box.  Press 14 / line 9 / tempo 33
                # is not "raised the intensity"; name the shape instead.
                # If the anchor was already deep they did not "drop into"
                # anything - they are still in the same block.
                was_low = p[3] <= 30.0 and p[4] <= 30.0 and p[5] <= 50.0
                verb = "stayed in" if was_low else "dropped into"
                text = (f"{names[idx]} {verb} a low block "
                        f"({minute_label(e.minute)})")
            else:
                text = f"{names[idx]} raised the intensity ({minute_label(e.minute)})"
        elif p[2] - risk_v >= 10.0:
            if state_tag == "conceded":
                # a side that has just conceded cannot "shut the game down"
                text = f"{names[idx]} dug in to steady the ship ({minute_label(e.minute)})"
            elif (press_v > p[3] or line_v > p[4] or temp_v > p[5]
                  or press_v >= 75.0 or line_v >= 70.0):
                # Risk fell, but the side did not actually retreat: it kept
                # pressing, held its line, or kept the tempo up.  Calling that
                # "shut the game down" contradicted the numbers printed right
                # beside it (e.g. press=97 line=82 temp=82).  The absolute
                # guard catches the same contradiction when every slider
                # ticked *down* from an extreme opening: press 96 / line 81
                # is still a full-pitch press, not a side shutting up shop.
                text = (f"{names[idx]} kept the pressure on while taking "
                        f"fewer risks ({minute_label(e.minute)})")
            elif (e.minute or 0.0) < 60.0:
                # Shutting up shop is a closing-stages idea.  A side that
                # eases off with a lead before the hour - often right after
                # scoring - is managing the game, not killing it, and the
                # same paragraph will usually show the opponent pushing.
                text = (f"{names[idx]} took the sting out of the game "
                        f"({minute_label(e.minute)})")
            else:
                leading_now = (state_tag == "leading"
                               or (not state_tag
                                   and running[idx] > running[1 - idx]))
                # A side that is level or behind cannot be "shutting the
                # game down": a 1-1 checkpoint at 83' dropping the risk
                # knob is sitting back, not protecting a result.
                text = (f"{names[idx]} shut the game down "
                        f"({minute_label(e.minute)})" if leading_now else
                        f"{names[idx]} sat back ({minute_label(e.minute)})")
        # de-duplicate on the phrase, not the whole string: every entry carries its
        # minute, so "shut the game down (60')" never matched "(82')" and a
        # side protecting a lead repeated one clause four times in a single
        # sentence.  The first mention wins; the full list stays in the
        # "Turning points / tactical" block.
        #
        # The comparison anchor only advances when a change is described.
        # The engine nudges the sliders a few points per checkpoint, so
        # comparing each event with its immediate predecessor never reached
        # the 10-point threshold -- and the old 0.10 test (written for a
        # 0..1 scale) treated every one-point tick as a swing, narrating
        # noise such as risk 27% -> 32% as "raised the intensity".
        # Anchoring on the last described change lets a run of small
        # retreats accumulate into one "shut the game down".
        if text:
            phrase = text.split(" (", 1)[0]
            if phrase not in seen:
                seen.add(phrase)
                changes.append(text)
            prev[idx] = (style, frm, risk_v, press_v, line_v, temp_v)
    a = A.analyze_match(state)
    sentences: List[str] = []
    if changes:
        sentences.append("The tactical picture evolved: " + "; ".join(changes) + ".")
    else:
        sentences.append("Neither manager deviated far from their opening shape.")
    ppda_pair = (a.teams[0].ppda, a.teams[1].ppda)
    if None not in ppda_pair:
        if abs(ppda_pair[0] - ppda_pair[1]) > 0.2:
            low = 0 if ppda_pair[0] < ppda_pair[1] else 1
            # PPDA's denominator counts every defensive action, clearances
            # included, so a deep block that clears its lines posts a low
            # number too.  "Pressed the higher line" claimed a spatial fact
            # the metric cannot support (a side sitting at line=20 with 27
            # clearances was described as pressing high); "busier without
            # the ball" is what the number actually says.
            sentences.append(
                f"{names[low]} were the busier side without the ball "
                f"(PPDA {ppda_pair[low]:.1f} vs {ppda_pair[1 - low]:.1f}).")
        else:
            sentences.append(
                f"Both sides did comparable defensive work (PPDA "
                f"{min(ppda_pair):.1f} vs {max(ppda_pair):.1f}).")
    a0, a1 = a.teams

    # Penalties and direct restarts are the residual the three buckets do
    # not explain.  Leaving them out of the denominator let a match with
    # 1.5 xG of penalties still claim "most xG came from open play": open
    # play was 69% of *non-penalty* xG but only 50% of all xG.  Read the
    # printed cells so the sentence and the table cannot disagree.
    bo0 = A.displayed_xg_buckets(a0)
    bo1 = A.displayed_xg_buckets(a1)
    open_x, sp, cx, pen = (bo0[0] + bo1[0], bo0[1] + bo1[1],
                           bo0[2] + bo1[2], bo0[3] + bo1[3])
    tot = sp + open_x + cx + pen
    if tot > 0:
        if cx / tot > 0.25:
            sentences.append(f"Nearly {cx / tot:.0%} of xG came on the break, "
                             f"a counter-heavy afternoon.")
        elif open_x / tot > 0.60:
            sentences.append("Most xG came from open play: patient progression "
                             "over chaos.")
        if (sp + pen) / tot > 0.25:
            sentences.append(f"Set pieces were a genuine threat "
                             f"({(sp + pen) / tot:.0%} of xG).")
        elif sp / tot > 0.25:
            sentences.append(f"Set pieces were a genuine threat "
                             f"({sp / tot:.0%} of xG).")
        if pen / tot > 0.20 and (sp + pen) / tot <= 0.25:
            sentences.append(f"Penalties and restarts supplied "
                             f"{pen / tot:.0%} of xG.")
    return " ".join(sentences)


def _turning_points(state: MatchState) -> List[str]:
    names = [team_name(state, 0), team_name(state, 1)]
    # A saved penalty logs its own SAVE event for the defending side, so the
    # keeper can be named instead of calling a 0.76 xG spot-kick a generic
    # "big chance spurned".
    pen_saves = {(round(e.minute, 1), e.team): e.player
                 for e in state.events
                 if e.type == "SAVE" and (e.note or "") == "penalty save"}
    out: List[str] = []
    for e in state.events:
        if e.type == "RED":
            out.append(f"{minute_label(e.minute)} Red card - {e.player} ({names[e.team or 0]}) sent off")
        elif e.type == "VAR_OVERTURN":
            # The event note is the internal code ("goal disallowed
            # (goal_offside)"); the goals block already translates it, so
            # the turning-point line must not leak the raw situation name.
            from football_sim.debug.explain import _var_reason
            reason = _var_reason(e.note or "")
            out.append(f"{minute_label(e.minute)} VAR - goal disallowed ({reason})")
        elif e.type == "SHOT" and (e.xg or 0.0) >= 0.45 and e.outcome != "goal":
            note = (e.note or "").lower()
            if "penalty" in note:
                if e.outcome == "save":
                    denied = pen_saves.get(
                        (round(e.minute, 1), 1 - (e.team or 0)))
                    detail = f", denied by {denied}" if denied else ""
                    out.append(f"{minute_label(e.minute)} penalty saved - "
                               f"{e.player} ({names[e.team or 0]}, "
                               f"{e.xg:.2f} xG){detail}")
                else:
                    out.append(f"{minute_label(e.minute)} penalty missed - "
                               f"{e.player} ({names[e.team or 0]}, "
                               f"{e.xg:.2f} xG)")
                continue
            how = {"post": "big chance hit the woodwork",
                   "block": "big chance blocked"}.get(e.outcome,
                                                       "big chance spurned")
            out.append(f"{minute_label(e.minute)} {how} - {e.player} "
                       f"({names[e.team or 0]}, {e.xg:.2f} xG)")
        elif e.type == "SHOOTOUT":
            pass
    return out[:12]


def _performances(state: MatchState) -> str:
    names = [team_name(state, 0), team_name(state, 1)]
    goals = _goals_timeline(state)
    lines = []
    scorer_bins: List[List[str]] = [[], []]
    own_bins: List[List[str]] = [[], []]
    for _m, t, p, k in goals:
        # An own goal benefits side ``t`` but was put through by an opponent.
        # Listing it as "Sergio Alcaraz (OG)" under "Beta Rovers scorers" read
        # as though Alcaraz played for Beta, so name the defender's own side.
        if k == "own":
            own_bins[t].append(p)
        else:
            scorer_bins[t].append(p)
    for idx in range(2):
        if not scorer_bins[idx] and not own_bins[idx]:
            continue
        counts = {}
        for p in scorer_bins[idx]:
            counts[p] = counts.get(p, 0) + 1
        parts = [f"{n} ({c})" if c > 1 else n for n, c in counts.items()]
        for og in own_bins[idx]:
            parts.append(f"own goal by {og} of {names[1 - idx]}")
        lines.append(f"{names[idx]} scorers: {', '.join(parts)}.")
    # star men per side and man of the match
    mats_best: List[Optional[List]] = [None, None]
    results = [0, 0]
    if state.score[0] > state.score[1]:
        results = [1, -1]
    elif state.score[1] > state.score[0]:
        results = [-1, 1]
    from football_sim.statistics.ratings import final_rating
    for idx in range(2):
        rated = []
        for p in state.team(idx).squad:
            # Only players who actually appeared.  An unused substitute
            # still gets a stored rating (the 6.0 baseline), and ranking
            # the whole squad put a bench keeper on 5.8 above a forward
            # who had a poor but real game - "Best for X" naming a player
            # who never came on.
            if not p.on_pitch and p.minutes_played <= 0.0:
                continue
            stored = (p.counters or {}).get("rating")
            r = stored if stored is not None else final_rating(
                p, results[idx], abs(state.score[0] - state.score[1]))
            rated.append((r, p))
        rated.sort(key=lambda x: x[0], reverse=True)
        mats_best[idx] = rated[:3]
    overall = [(r, idx, p) for idx in range(2)
               for (r, p) in mats_best[idx] if r > 0]
    overall.sort(key=lambda x: x[0], reverse=True)
    for idx in range(2):
        top = [(p.name, r) for r, p in mats_best[idx] if r > 0]
        if top:
            names_s = ", ".join(f"{n} ({r:.1f})" for n, r in top)
            lines.append(f"Best for {names[idx]}: {names_s}.")
    if overall and overall[0][0] > 0:
        r0, _, _ = overall[0]
        # within the top band, prefer the most prolific scorer; rating
        # breaks the rest (so a busy keeper keeps MOTM only if the
        # scoring gap is not there, and a 4-goal man beats a 1-goal
        # taker at the same 10.0 rating).
        # MotM should be the highest final rating on the winning team when
        # there is a winner; otherwise highest overall rating.
        winning_idx = 0 if results[0] > 0 else (1 if results[1] > 0 else None)
        pool = overall
        if winning_idx is not None:
            win_pool = [(rt, i2, pl) for rt, i2, pl in overall if i2 == winning_idx]
            if win_pool:
                pool = win_pool
        pool.sort(key=lambda item: (-item[0], -int(item[2].counters.get("goals", 0) or 0),
                                    -int(item[2].counters.get("assists", 0) or 0), item[2].name))
        r, idx, p = pool[0]
        have_goals = int(p.counters.get("goals", 0) or 0)
        g = "goal" if have_goals == 1 else "goals"
        lines.append(f"Man of the match: {p.name} ({names[idx]}) - {r:.1f} rating"
                     + (f", with {have_goals} {g}" if have_goals else ""))
    return "\n".join(lines)


def _xg_edge(wxg: float, lxg: float) -> str:
    """Classify an xG advantage into a dominance tier.

    A single fixed gap (+0.5) overstated modest edges as "beyond
    reasonable doubt" (1.41 vs 0.89 is an edge, not a rout), so the
    classification now balances both the absolute gap and the ratio:

    * ``dominant``  - huge gap, or a clear gap *and* a lopsided ratio
      (e.g. 2.3 vs 0.1, fits "beyond reasonable doubt")
    * ``clear``     - a genuine but contained edge (1.5 vs 1.0)
    * ``marginal``  - anything that is basically a coin flip
    """
    low = max(lxg, 0.02)
    diff = wxg - lxg
    ratio = wxg / low
    if diff >= 1.5 or (diff >= 1.0 and ratio >= 1.6):
        return "dominant"
    if diff >= 0.45 or ratio >= 1.4:
        return "clear"
    return "marginal"


def _verdict(state: MatchState) -> str:
    names = [team_name(state, 0), team_name(state, 1)]
    a = A.analyze_match(state)
    h, away = a.teams[0], a.teams[1]
    dh = h.goals_above_xg
    da = away.goals_above_xg
    diff = state.score[0] - state.score[1]
    if diff > 0:
        winner, loser = 0, 1
    elif diff < 0:
        winner, loser = 1, 0
    else:
        winner = loser = None
    total_goals = state.score[0] + state.score[1]
    goal_diff = abs(diff)
    if winner is not None:
        wxg = a.teams[winner].xg
        lxg = a.teams[loser].xg
        tier = _xg_edge(wxg, lxg)
        wname = team_name(state, winner)
        tight = goal_diff <= 1 and total_goals <= 4
        shootout = total_goals >= 6
        clinical_blowout = goal_diff >= 3 and tier in ("narrow", "clear")
        if shootout:
            verdict = (f"A wild, end-to-end goal fest - {wname} came out on top "
                       f"in a {state.score[winner]}-{state.score[loser]} shootout "
                       f"(xG {wxg:.1f} to {lxg:.1f}).")
        elif clinical_blowout:
            verdict = (f"Ruthless finishing separated the sides despite a closer "
                       f"xG battle - {wname} won {state.score[winner]}-{state.score[loser]} "
                       f"(xG {wxg:.1f} to {lxg:.1f}).")
        elif tier == "dominant":
            verdict = (f"The gap in chance quality is the story - {wname} were "
                       f"the better side beyond reasonable doubt "
                       f"(xG {wxg:.1f} against {lxg:.1f}).")
        elif tier == "clear" and tight:
            verdict = (f"A narrow scoreline, but the shot-quality battle belonged to {wname} "
                       f"(xG {wxg:.1f} against {lxg:.1f}).")
        elif tier == "clear":
            verdict = (f"The result tracked the shot-quality battle - {wname} "
                       f"had the better of it "
                       f"(xG {wxg:.1f} against {lxg:.1f}).")
        elif tight:
            verdict = ("A tight battle decided by the fine margins both sides "
                       "carve out in the box.")
        else:
            verdict = (f"{wname} found the decisive edge in a game that swung on "
                       f"key moments (xG {wxg:.1f} to {lxg:.1f}).")
        flatter = _xg_edge(lxg, wxg)
        if flatter == "dominant":
            verdict = (f"The result flatters {wname} - they ran away with the "
                       f"points against the run of the shot-quality battle "
                       f"(xG {wxg:.1f} against {lxg:.1f}).")
        elif flatter == "clear":
            verdict = (f"Flattering for the winners - {wname} took the points "
                       f"despite trailing the shot-quality battle "
                       f"(xG {wxg:.1f} to {lxg:.1f}).")
    else:
        hxg, axg = h.xg, away.xg
        tie_lo, tie_hi = min(hxg, axg), max(hxg, axg)
        trailing = 0 if hxg < axg else 1
        tier = _xg_edge(tie_hi, tie_lo)
        if tier == "dominant":
            better = 1 - trailing
            # name the sides: the table prints xG home-first, so a bare
            # "1.66 to 4.13" had no owner and reversed the table's order
            verdict = (f"Share of the spoils masks how one-sided the "
                       f"shot-quality battle was "
                       f"({names[better]} {tie_hi:.2f} to "
                       f"{names[trailing]} {tie_lo:.2f}).")
        elif tier == "clear":
            verdict = (f"A draw that flatters {names[trailing]}, who "
                       f"trailed the shot-quality battle "
                       f"(xG {tie_lo:.2f} to {tie_hi:.2f}).")
        else:
            verdict = "A draw that the numbers mostly agree with."
    extra = []
    if abs(dh - da) <= 0.2 and max(abs(dh), abs(da)) >= 0.35:
        # Similar finishing margins on both sides.  The verdict above only
        # talks about chance quality, so a 3-0 built on penalties (-0.58 vs
        # -0.51) would otherwise never mention that neither side beat its
        # xG.  Keep it to one line and skip it for ordinary near-par games.
        if dh >= 0.50 and da >= 0.50:
            extra.append(f"Both sides beat their xG "
                         f"({names[0]} {dh:+.2f}, {names[1]} {da:+.2f}).")
        elif dh <= -0.20 and da <= -0.20:
            extra.append(f"Neither side beat xG: {names[0]} {dh:+.2f}, "
                         f"{names[1]} {da:+.2f}.")
        else:
            extra.append(f"Finishing was close on both sides "
                         f"({names[0]} {dh:+.2f}, {names[1]} {da:+.2f}).")
    elif abs(dh - da) > 0.2:
        sharper = 0 if dh > da else 1
        other = 1 - sharper
        gx = a.teams[sharper].goals_above_xg
        ox = a.teams[other].goals_above_xg
        # Finishing is a separate layer from the shot-quality verdict: quote
        # both sides' goals-minus-xG rather than calling the marginally
        # less-bad side an "overperformer".  A +0.11 against a -0.48 is
        # level finishing next to a cold one, not an overperformance.
        if gx >= 0.50:
            # Both sides can beat their xG in the same match (e.g. a 2-1 with
            # 2.8 vs 0.3: +1.95 and +0.60).  Don't demote the other side to a
            # bare "finished" number when it cleared the same threshold.
            if ox >= 0.50:
                extra.append(f"{names[sharper]} overperformed xG ({gx:+.2f}); "
                             f"{names[other]} also overperformed ({ox:+.2f}).")
            else:
                extra.append(f"{names[sharper]} overperformed xG ({gx:+.2f}); "
                             f"{names[other]} finished {ox:+.2f}.")
        elif gx >= -0.05:
            # A +0.35 against a -0.40 is a shade above expectation, not an
            # overperformance; reserve the word for a genuine half-goal swing
            # and describe everything close to expectation as "in line".
            if ox >= 0.50:
                other_txt = f"overperformed theirs ({ox:+.2f})"
            elif ox >= -0.05:
                other_txt = f"finished in line with theirs ({ox:+.2f})"
            else:
                other_txt = f"underperformed theirs ({ox:+.2f})"
            extra.append(f"{names[sharper]} finished in line with their xG "
                         f"({gx:+.2f}); {names[other]} {other_txt}.")
        else:
            # "came closest ... to Agaza" read as a comparison of the two
            # totals rather than of each side's finish against its own xG.
            extra.append(f"Neither side beat xG: {names[sharper]} came "
                         f"closest to par ({gx:+.2f}); {names[other]} were "
                         f"further back ({ox:+.2f}).")
    if state.shootout_score is not None:
        extra.append("The shootout was the coin flip a knockout deserves.")
    if extra:
        verdict += " " + " ".join(extra)
    return verdict


# ---------------------------------------------------------------------------
#  Public entry points
# ---------------------------------------------------------------------------

def analyst_report(state: MatchState) -> str:
    blocks = [_lead(state), _flow(state), _tactics(state)]
    subs = _substitutions(state)
    if subs:
        blocks.append(subs)
    tp = _turning_points(state)
    if tp:
        blocks.append("Turning points:\n" + "\n".join(f"  {t}" for t in tp))
    blocks.append(_performances(state))
    blocks.append(_verdict(state))
    return "\n\n".join(b for b in blocks if b)


def analyse_match_text(state: MatchState) -> str:
    """Alias used by tools that expect a single-text summary."""
    return analyst_report(state)


if __name__ == "__main__":
    import random as _r
    import sys
    from football_sim.core.engine import Match
    from football_sim.core.match_state import MatchContext
    from football_sim.world import squads as _sq

    _r.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 90210)
    _db = _sq.load_world_cup_database("world_cup.py")
    _pool = [t for t in _sq.real_national_teams(_db).values()]
    _a, _b = _r.sample(_pool, 2)
    _ctx = MatchContext(competition="Analyst demo", importance=0.8)
    _m = Match(_a, _b, seed=_r.randrange(2 ** 31), context=_ctx)
    _m.simulate()
    print(_m.state.home_team.name, _m.state.score[0], "-",
          _m.state.score[1], _m.state.away_team.name)
    print()
    print(analyst_report(_m.state))