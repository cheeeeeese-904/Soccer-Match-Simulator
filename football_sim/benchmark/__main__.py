"""CLI for the calibration & realism benchmark.

Commands::

    python -m football_sim.benchmark             # full run: stats+tiers+flags
    python -m football_sim.benchmark --matches 500
    python -m football_sim.benchmark impacts --per-cell 150
    python -m football_sim.benchmark save-baseline baseline.json --matches 500
    python -m football_sim.benchmark check-baseline baseline.json

``check-baseline`` re-runs the same seeds and fails (exit code 1) if any
headline stat drifted outside the saved tolerance band.  Use that as the
permanent regression gate (priority #5).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from football_sim.benchmark import core
from football_sim.benchmark.impacts import run_impact


def _header(title: str) -> None:
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


def main() -> int:
    ap = argparse.ArgumentParser(description="football_sim calibration benchmark")
    sub = ap.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="full calibration run (default)")
    run.add_argument("--matches", type=int, default=1000)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--only-like-strength", action="store_true")
    run.add_argument("--flags", type=int, default=12, help="show top N flag matches")

    imp = sub.add_parser("impacts", help="player impact experiments")
    imp.add_argument("--per-cell", type=int, default=150)
    imp.add_argument("--seed", type=int, default=5000)

    sv = sub.add_parser("save-baseline", help="save calibration snapshot")
    sv.add_argument("out", type=str)
    sv.add_argument("--matches", type=int, default=500)
    sv.add_argument("--seed", type=int, default=7777)

    chk = sub.add_parser("check-baseline", help="compare engine to saved baseline")
    chk.add_argument("baseline", type=str)
    chk.add_argument("--matches", type=int, default=500)
    chk.add_argument("--seed", type=int, default=7777)
    chk.add_argument("--tol", type=float, default=0.35,
                     help="allowed absolute drift on each stat")

    raw = sys.argv[1:]
    if not raw or raw[0] not in ("run", "impacts", "save-baseline", "check-baseline"):
        raw = ["run"] + raw
    args = ap.parse_args(raw)

    if args.cmd == "impacts":
        pool = core._build_national_pool()
        res = run_impact(pool, per_cell=args.per_cell, base_seed=args.seed)
        if "error" in res:
            print("ERROR:", res["error"])
            return 1
        _header(f"PLAYER IMPACT (anchor={res['anchor']}, "
                f"pool avg {res['pool_avg_ability']}; star damped out of XI)")
        cells = [k for k in res if k in
                 ("none", "no_striker", "no_gk", "no_mid", "weak_start")]
        print(f"{'intervention':14s} {'n':>5s} {'avg GD':>8s} {'avg GF':>8s} "
              f"{'avg GA':>8s} {'win%':>7s} {'delta GD':>9s}")
        for kind in cells:
            d = res[kind]
            delta = d.get("gd_delta_vs_baseline", 0.0) if kind != "none" else 0.0
            print(f"{kind:14s} {d['n']:5d} {d['avg_gd']:8.3f} {d['avg_gf']:8.3f} "
                  f"{d['avg_ga']:8.3f} {d['win%']:6.1f}% {delta:9.3f}")
        return 0

    if args.cmd == "save-baseline":
        pool = core._build_national_pool()
        rows = core.run_matches(pool, args.matches, args.seed)
        agg = core.aggregate(rows)
        blob = {
            "seed": args.seed, "n": args.matches,
            "stats": {k: v for k, v in agg.items() if isinstance(v, dict)},
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(blob, fh, indent=1)
        print(f"saved baseline -> {args.out} ({args.matches} matches)")
        return 0

    if args.cmd == "check-baseline":
        with open(args.baseline, encoding="utf-8") as fh:
            blob = json.load(fh)
        pool = core._build_national_pool()
        seed = blob.get("seed", args.seed)
        n = blob.get("n", args.matches)
        rows = core.run_matches(pool, n, seed)
        agg = core.aggregate(rows)
        print("checking", args.baseline, f"(re-run seed={seed}, n={n})")
        failed = False
        for stat_key, saved in blob["stats"].items():
            if not isinstance(saved, dict) or "mean" not in saved:
                continue
            now = agg.get(stat_key)
            if not isinstance(now, dict):
                continue
            drift = abs(now["mean"] - saved["mean"])
            status = "ok " if drift <= args.tol else "FAIL"
            if status == "FAIL":
                failed = True
            print(f"  {stat_key:26s} base {saved['mean']:7.3f}  "
                  f"now {now['mean']:7.3f}  drift {drift:5.3f}  {status} "
                  f"(tol {args.tol})")
        print("\nRESULT:", "FAIL" if failed else "PASS")
        return 1 if failed else 0

    # ---- default full "run" ------------------------------------------
    pool = core._build_national_pool()
    print(f"pool: {len(pool)} teams  ({core.find_world_cup() or 'generated'})")
    rows = core.run_matches(pool, args.matches, args.seed,
                            only_like_strength=args.only_like_strength)
    _header(f"CALIBRATION ({len(rows)} matches, all-vs-all random pairs)")
    agg = core.aggregate(rows)
    _print_table(core.REAL_REFERENCE, agg)
    print(f"\nGoals variance {agg['avg_goals_variance']:.2f} "
          f"(real ~2.9-3.1; Poisson(2.7)=2.7)\n")

    _print_tier_table(rows)

    _print_venue(pool)

    _print_anomalies(rows, args.flags)

    _header("SUMMARY")
    fails = [k for k, v in core.compare_to_real(agg) if v.startswith(("LOW", "HIGH"))]
    print("outside real-world band: " + (", ".join(fails) if fails else "none"))
    return 0


def _band(mean, lo, hi):
    if mean < lo:
        return f"LOW  {mean:.2f}"
    if mean > hi:
        return f"HIGH {mean:.2f}"
    return f"ok   {mean:.2f}"


def _print_table(ref, agg) -> None:
    print(f"{'statistic':24s} {'mean':>8s} {'sd':>6s} {'p10':>6s} {'p90':>6s}  "
          f"{'band':>16s} verdict")
    for key, (target, lo, hi) in ref.items():
        s = agg.get(key)
        if not isinstance(s, dict):
            continue
        print(f"{key:24s} {s['mean']:8.2f} {s['sd']:6.2f} {s['p10']:6.2f} "
              f"{s['p90']:6.2f}  [{lo:5.1f}-{hi:5.1f}]  {_band(s['mean'], lo, hi)}")


def _print_tier_table(rows: List[dict]) -> None:
    _header("STRENGTH EXPOSURE (tier-by-tier)")
    table = core.tier_table(rows)
    print(f"{'pair':22s} {'n':>5s} {'goals':>6s} {'shots':>6s} "
          f"{'possH%':>7s} {'homeW%':>7s} {'awayW%':>7s} {'margin':>7s}")
    for r in table:
        print(f"{r['pair']:22s} {r['n']:5d} {r['goals']:6.2f} "
              f"{r['shots']:6.1f} {r['poss_home']:7.1f} {r['home_win%']:6.1f}% "
              f"{r['away_win%']:6.1f}% {r['margin']:7.2f}")


def _print_venue(pool) -> None:
    _header("VENUE EFFECT (same mid-tier fixtures three ways)")
    v = core.venue_experiment(pool, tier="mid")
    print(f"{'venue':8s} {'hostW%':>7s} {'draw%':>7s} {'guestW%':>7s} {'avgGD':>7s}")
    for key in ("home", "swap", "neutral"):
        print(f"{key:8s} {v.get(key+'_host_win%', 0):7.1f} "
              f"{v.get(key+'_draw%', 0):7.1f} "
              f"{v.get(key+'_guest_win%', 0):7.1f} "
              f"{v.get(key+'_avg_gd', 0):7.2f}")


def _print_anomalies(rows: List[dict], cap: int) -> None:
    _header(f"OUTLIER MATCHES (worst {cap})")
    flagged = core.flag_matches(rows, cap=cap)
    if not flagged:
        print("  none — every match inside sane bounds")
        return
    for item in flagged:
        r = item["row"]
        print(f"  {r['home']} {r['gh']}-{r['ga']} {r['away']} "
              f"(seed {r['seed']})  shots {r['shots']}, xG {r['xg']:.2f}, "
              f"corners {r['corners']})")
        for f in item["flags"]:
            print(f"      ! {f}")


if __name__ == "__main__":
    sys.exit(main())