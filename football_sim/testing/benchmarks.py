"""Aggregate realism benchmark: simulator vs real top-5-league football.

Where :mod:`football_sim.testing.calibration` guards eight aggregate
targets that the engine is *tuned* against, and
:mod:`football_sim.testing.realism_check` proves per-match rule logic,
this module measures the whole match against *published season averages*
for Europe's big five leagues / Champions League.

The reference bands are per match with both teams combined (except the
fraction metrics, which are ratios).  They are deliberately wide - the
point is to catch a simulator that is structurally unlike real football
(30% too few passes, 3x too many reds), not to chase one decimal place
of a league that varies season to season.

Run it directly::

    python -m football_sim.testing.benchmarks

Every metric prints ``ok`` / ``LOW`` / ``HIGH`` against its band; the
exit status is non-zero when anything is outside, so it can be wired
into a suite.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from football_sim.core.match_state import MatchState

# metric -> (real low, real high, human label)
Band = Tuple[float, float, str]

BANDS: Dict[str, Band] = {
    # --- scoring ---------------------------------------------------------
    "goals":           (2.40, 3.10, "goals"),
    "xg":              (2.40, 3.00, "xG"),
    "shots":           (22.0, 28.0, "shots"),
    "shots_on_target": (7.50, 10.5, "shots on target"),
    "sot_pct":         (0.32, 0.37, "shots on target %"),
    "xg_per_shot":     (0.095, 0.118, "xG per shot"),
    "saves":           (4.50, 7.50, "saves"),
    "penalties":       (0.22, 0.38, "penalties awarded"),
    # --- set pieces & discipline ----------------------------------------
    "corners":         (9.50, 11.5, "corners"),
    "fouls":           (19.0, 25.0, "fouls"),
    "offsides":        (3.00, 5.00, "offsides"),
    "yellows":         (3.40, 4.60, "yellow cards"),
    "reds":            (0.03, 0.15, "red cards"),
    # --- circulation -----------------------------------------------------
    "passes":          (850.0, 1150.0, "passes"),
    "pass_completion": (0.78, 0.87, "pass completion"),
    "possessions":     (90.0, 130.0, "possessions"),
    "passes_per_poss": (7.00, 12.0, "passes per possession"),
    "crosses":         (30.0, 48.0, "crosses"),
    # --- duels -----------------------------------------------------------
    "dribbles":        (14.0, 26.0, "dribbles"),
    "duels":           (22.0, 38.0, "duels"),
    "interceptions":   (13.0, 21.0, "interceptions"),
    "blocks":          (5.00, 9.00, "blocks"),
    # --- shape of results ------------------------------------------------
    "first_half_goals": (0.40, 0.55, "goals in first half (frac)"),
    "btts":            (0.45, 0.58, "both teams scored (frac)"),
    "over25":          (0.45, 0.60, "over 2.5 goals (frac)"),
    # ">=1 clean sheet" is the exact complement of "both teams scored", so
    # this band has to be 1 - the btts band.  The old (0.55, 0.72) could
    # only ever be satisfied at the single knife-edge btts == 0.45.
    "clean_sheet":     (1 - 0.58, 1 - 0.45, ">=1 clean sheet (frac)"),
}


def _events(st: MatchState):
    return st.events.events()


def measure(matches: Iterable) -> Dict[str, float]:
    """Aggregate per-match averages for every metric in :data:`BANDS`."""
    games: List[MatchState] = [
        (m.state if hasattr(m, "state") else m) for m in matches
    ]
    n = max(1, len(games))
    tot = {k: 0.0 for k in BANDS}
    for st in games:
        two = lambda seq: seq[0] + seq[1]  # noqa: E731
        tot["goals"] += two(st.score)
        tot["xg"] += two(st.xg)
        tot["shots"] += two(st.shots)
        tot["shots_on_target"] += two(st.shots_on_target)
        tot["corners"] += two(st.corners)
        tot["fouls"] += two(st.fouls)
        tot["offsides"] += two(st.offsides)
        tot["yellows"] += two(st.yellows)
        tot["reds"] += two(st.reds)
        tot["saves"] += sum(st.saves)

        # Completion counts every pass that did not reach a team-mate, so
        # both "lost" (misplaced / out of play) and "intercepted" are
        # incomplete.  Counting only "lost" reported 94% against a real
        # 78-87%.
        passes = failed = crosses = dribbles = duels = ints = blocks = pens = 0
        first_half = 0
        for e in _events(st):
            t = e.type
            if t == "PASS":
                passes += 1
                if e.outcome in ("lost", "intercepted"):
                    failed += 1
            elif t == "CROSS":
                crosses += 1
            elif t == "DRIBBLE":
                dribbles += 1
            elif t == "DUEL":
                duels += 1
            elif t == "INTERCEPTION":
                ints += 1
            elif t == "BLOCK":
                blocks += 1
            elif t == "PENALTY_AWARD":
                pens += 1
            elif t in ("GOAL", "PENALTY_GOAL") and e.minute <= 45:
                first_half += 1
        poss = len([e for e in _events(st) if e.type == "POSSESSION_START"])

        tot["passes"] += passes
        tot["passes"] += 0  # keep the dict keys aligned
        tot["possessions"] += poss
        tot["crosses"] += crosses
        tot["dribbles"] += dribbles
        tot["duels"] += duels
        tot["interceptions"] += ints
        tot["blocks"] += blocks
        tot["penalties"] += pens
        tot["pass_completion"] += (passes - failed) / max(1, passes)
        tot["passes_per_poss"] += passes / max(1, poss)
        tot["sot_pct"] += (two(st.shots_on_target)
                           / max(1, two(st.shots)))
        tot["xg_per_shot"] += two(st.xg) / max(1, two(st.shots))
        tot["first_half_goals"] += first_half / max(1, two(st.score))
        tot["btts"] += 1.0 if (st.score[0] > 0 and st.score[1] > 0) else 0.0
        tot["over25"] += 1.0 if sum(st.score) > 2.5 else 0.0
        # ">=1 clean sheet" means at least one side was kept scoreless.
        # ``0 in st.score`` is only true when *both* sides are blank, so it
        # silently measured 0-0 draws instead -- which is why it always
        # summed to exactly 1 - btts.
        tot["clean_sheet"] += 1.0 if (st.score[0] == 0
                                      or st.score[1] == 0) else 0.0

    out = {k: v / n for k, v in tot.items()}
    return out


def report(matches: Iterable) -> int:
    """Print a band comparison; return the number of metrics out of band."""
    vals = measure(matches)
    games = len(list(matches)) if not isinstance(matches, (list, tuple)) else len(matches)
    print("== realism benchmark ({} matches, real top-5 league bands) ==".format(games))
    print("  {:<28s} {:>9s}   {:>16s}".format("metric", "sim", "real"))
    outside = 0
    for key, (lo, hi, label) in BANDS.items():
        got = vals[key]
        is_ratio = key.endswith("pct") or key.endswith("frac") or key in (
            "pass_completion",)
        gtxt = "{:.1%}".format(got) if is_ratio else "{:.2f}".format(got)
        if is_ratio:
            band = "{:.0%}-{:.0%}".format(lo, hi)
        else:
            band = "{:.1f}-{:.1f}".format(lo, hi)
        if key == "passes_per_poss":
            gtxt = "{:.1f}".format(got)
            band = "{:.0f}-{:.0f}".format(lo, hi)
        if lo <= got <= hi:
            flag = "  ok "
        else:
            flag = " LOW " if got < lo else " HIGH"
            outside += 1
        print("{} {:<28s} {:>9s}   {:>16s}".format(flag, label, gtxt, band))
    print("== {} of {} metrics outside their real-world band ==".format(
        outside, len(BANDS)))
    return outside


def main() -> int:
    from football_sim.testing.common import make_pair, play
    matches = []
    for seed in range(1, 61):
        home, away = make_pair(seed=seed)
        matches.append(play(seed, home, away, finalize=False))
    outside = report(matches)
    return 0 if outside == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
