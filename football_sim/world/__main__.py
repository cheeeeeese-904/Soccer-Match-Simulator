"""Multi-league world CLI (workstream A, part 3).

Lets a user pick a country (or a focus set) from the real roster pyramid
built by :mod:`football_sim.world.league_registry`, then runs a full
domestic season plus a continental cup for that focus and prints a summary.

Run::

    python -m football_sim.world --list
    python -m football_sim.world --country England --fast
    python -m football_sim.world --country Italy --country Spain --fast
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional

from football_sim.world import league_registry, multi_world


def _default_root() -> str:
    here = os.path.dirname(__file__)
    return os.path.abspath(os.path.join(here, "..", ".."))


def list_countries(root: str, min_size: int, max_size: int) -> Dict[str, List]:
    divisions, _ = league_registry.build_divisions(root, min_size=min_size,
                                                   max_size=max_size)
    by_country: Dict[str, List] = {}
    for d in divisions:
        by_country.setdefault(d.country, []).append(d)
    return by_country


def _locate_club(world, club: str, season: int):
    """Return (division, league_pos) for a club in a finished season."""
    for d in world.divisions:
        if club in d.clubs:
            rec = world.history.records.get((club, season))
            return d, (rec.league_pos if rec else "?")
    return None


def main(argv: Optional[List[str]] = None) -> int:
    # real club names carry accents (e.g. "Atlàtic Club d'Escaldes"); make
    # sure a redirected/limited console encoding cannot crash the run.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(prog="football_sim.world")
    ap.add_argument("--root", default=_default_root(),
                    help="directory of roster_*.py files (default: repo root)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="top-level world seed (default 1234)")
    ap.add_argument("--season", type=int, default=1)
    ap.add_argument("--min-size", type=int, default=6)
    ap.add_argument("--max-size", type=int, default=24)
    ap.add_argument("--country", action="append", default=None,
                    help="focus country (repeatable); default is the whole world")
    ap.add_argument("--fast", action="store_true",
                    help="use the aggregate fast scorer (full world ~1 min)")
    ap.add_argument("--list", action="store_true",
                    help="print the country/division census and exit")
    ap.add_argument("--max-divisions", type=int, default=None)
    ap.add_argument("--seasons", type=int, default=1,
                    help="number of seasons to simulate (default 1)")
    ap.add_argument("--follow", default=None,
                    help="club name to track across seasons (substring match)")
    args = ap.parse_args(argv)

    if args.list:
        by_country = list_countries(args.root, args.min_size, args.max_size)
        total = sum(len(d) for c in by_country.values() for d in c)
        print(f"{len(by_country)} countries, "
              f"{sum(len(c) for c in by_country.values())} divisions, "
              f"{total} clubs")
        for country in sorted(by_country, key=lambda c: (-len(by_country[c]), c)):
            divs = by_country[country]
            sizes = ", ".join(str(len(d.clubs)) for d in divs)
            print(f"  {country:<28} {len(divs)} tier(s): {sizes}")
        return 0

    focus = args.country or None
    if focus:
        print(f"Focus countries: {', '.join(focus)}")
    else:
        print("Whole world")

    world = multi_world.MultiLeagueWorld.from_root(
        args.root, seed=args.seed, season=args.season,
        min_size=args.min_size, max_size=args.max_size,
        countries=focus, max_divisions=args.max_divisions)

    n_clubs = sum(len(d.clubs) for d in world.divisions)
    print(f"{len(world.divisions)} divisions across "
          f"{len({d.country for d in world.divisions})} countries, "
          f"{n_clubs} clubs")
    print("Simulating..." + ("" if args.fast else " (use --fast for full world)"))

    follow = None
    if args.follow:
        needle = args.follow.lower()
        for d in world.divisions:
            hit = next((c for c in d.clubs if needle in c.lower()), None)
            if hit:
                follow = hit
                break
        if follow is None:
            print(f"warning: no club matching {args.follow!r}")

    seasons = max(1, args.seasons)
    summaries = []
    for _ in range(seasons):
        summary = world.play_season(fast=args.fast)
        summaries.append(summary)
        if seasons > 1:
            champs = summary.get("champions") or []
            print(f"Season {summary['season']:>2}: {len(champs)} champions, "
                  f"{summary.get('promoted_relegated', 0):>3} promoted/relegated, "
                  f"cup: {summary.get('cup_winner') or '-'}")
        if follow:
            loc = _locate_club(world, follow, summary["season"])
            if loc:
                div, pos = loc
                print(f"   {follow:<24} {div.country} tier {div.tier} "
                      f"({div.name}) finished {pos}")

    summary = summaries[-1]
    if seasons == 1:
        print(f"\n=== SEASON {summary['season']} SUMMARY ===")
        print(f"Divisions played: {summary.get('divisions', len(world.divisions))}")
        print(f"Promoted/relegated clubs: {summary.get('promoted_relegated', 0)}")
        print(f"Continental cup winner: {summary.get('cup_winner')}")
        print(f"Transfers completed: {summary.get('transfers', 0)}")
        champs = summary.get("champions") or []
        if champs:
            print("\nChampions:")
            for country, club in champs:
                print(f"  {country:<28} {club}")
    else:
        print(f"\nSimulated {seasons} seasons "
              f"(seasons {summaries[0]['season']}-{summary['season']}).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
