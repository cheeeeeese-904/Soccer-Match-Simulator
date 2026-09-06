"""Text UI for the simulation (blueprint §60).

A small, dependency-free terminal app: build a world, play seasons,
watch live commentary, run explain on past matches.

Realism improvements vs the simple base model:

* **Real-roster default.**  When the loader can locate the
  bundled ``world_rosters.py`` (a hand-curated real-world-style
  data file living inside ``football_sim/world/``) the UI loads
  the real clubs with their actual player names and ratings and
  passes them into :class:`WorldSim` with
  ``roster_files=...``.  The synthetic generator is only used as a
  fallback when no roster file is found.

* **Permission prompt for the rosters folder / file.**  When the
  loader can't auto-discover any ``roster_*.py`` next to the
  project, the UI asks the user to type the path.  The user is in
  control of whether the simulator can read the rosters; the
  loader does not assume read access to anywhere on the
  filesystem beyond the project.

* **One-line confirmation that real rosters are in use.**  After
  loading, the UI prints how many teams and how many named
  players the world contains, so the user can verify the
  database is actually being read (vs. the synthetic generator
  silently kicking in).
"""

from __future__ import annotations

import os
import random
from typing import List, Optional

from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext
from football_sim.commentary.generator import (full_commentary, full_time_report,
                                                live_commentary)
from football_sim.debug.explain import explain
from football_sim.world.squads import (make_team, load_rosters_file,
                                       load_rosters_folder,
                                       rosters_to_teams)
from football_sim.world.world_sim import WorldSim

STYLES = ["gegenpress", "possession", "counter_attacking", "tiki_taka", "direct"]


# Bundled real-world-style rosters shipped with the project.  This is
# the first candidate ``find_db`` looks for, so a fresh
# ``python -m football_sim.ui.main`` run picks it up automatically
# with no extra setup.
BUNDLED_ROSTER_FILES = [
    os.path.join(os.path.dirname(__file__), "..", "world", "world_rosters.py"),
]


def find_db() -> str:
    """Look for a rosters source.

    Order of precedence:
      1. ``world_rosters.py`` bundled inside ``football_sim/world/``.
      2. A ``rosters/`` folder next to the working directory.
      3. A single ``roster_*.py`` file next to the working directory
         or the package.
    The user can also type a path manually via the permission prompt
    when none of these exist.
    """
    base = os.path.abspath(".")
    pkg = os.path.dirname(__file__)
    candidates = list(BUNDLED_ROSTER_FILES) + [
        os.path.join(base, "rosters"),
        os.path.join(base, "roster_england_national.py"),
        os.path.join(pkg, "..", "..", "rosters"),
        os.path.join(pkg, "..", "..", "roster_england_national.py"),
    ]
    for c in candidates:
        try:
            if os.path.exists(c):
                return os.path.abspath(c)
        except OSError:
            continue
    return ""


def _ask_user_for_rosters_path() -> str:
    """Permission prompt for the rosters folder / file.

    The user is in control of whether the simulator can read the
    rosters — the loader does not assume read access to anywhere
    on the filesystem beyond the project.
    """
    print("Could not auto-locate the bundled rosters or any roster_*.py file.")
    print("If your rosters live in another folder (e.g. C:\\SFML-3.0.2\\rosters),")
    print("type the full path to either a single roster_*.py file or a folder")
    print("containing roster_*.py files.  Leave blank to fall back to synthetic teams.")
    typed = input("Path to roster file or folder: ").strip()
    if not typed:
        return ""
    try:
        if os.path.exists(typed):
            return os.path.abspath(typed)
    except OSError:
        pass
    return ""


def build_world(names: List[str], seed: int = 7) -> WorldSim:
    teams = [make_team(n, star=0.45 + 0.04 * i,
                       style=STYLES[i % len(STYLES)], seed=seed + i)
             for i, n in enumerate(names)]
    return WorldSim(teams, seed=seed, league_name="Premier",
                    cup_name="Champions Cup" if len(teams) >= 8 else None)


def _build_real_world() -> Optional[WorldSim]:
    path = find_db()
    if not path:
        path = _ask_user_for_rosters_path()
    if not path:
        print("No rosters available - falling back to synthetic teams.")
        return None
    print(f"Loading real rosters from {path} ...")

    if os.path.isdir(path):
        rosters = load_rosters_folder(path)
    else:
        rosters = load_rosters_file(path)
    if not rosters:
        print("No ROSTERS dict found in that file/folder.")
        return None
    team_count = len(rosters)
    player_count = sum(len(v) for v in rosters.values())
    print(f"  {team_count} clubs, {player_count} named players")

    teams_map = rosters_to_teams(rosters)
    teams = list(teams_map.values())
    title = "clubs"

    wide = input(f"Use ALL {len(teams)} {title}? [y/N]: ").strip().lower()
    if wide in ("y", "yes"):
        seed = 1
        world = WorldSim(teams, seed=seed, league_name="World League",
                         cup_name="Champions Cup" if len(teams) >= 8 else None,
                         roster_files=[path])
        n_real = sum(getattr(t, "real_player_count", 0) for t in teams)
        n_total = sum(len(t.squad) for t in teams)
        print(f"Built world: {len(teams)} {title} (seed {seed}); "
              f"real-roster players: {n_real}/{n_total}")
        return world

    pick = input(
        "Pick teams by number (comma-separated, blank = fallback synthetic): "
    ).strip()
    if pick:
        sel = []
        for bit in pick.replace(" ", "").split(","):
            if not bit:
                continue
            try:
                i = int(bit) - 1
            except ValueError:
                continue
            if 0 <= i < len(teams):
                sel.append(teams[i])
        sel = _dedupe_teams(sel)
        if sel:
            world = WorldSim(sel, seed=1, league_name="League",
                             cup_name="Champions Cup" if len(sel) >= 8 else None,
                             roster_files=[path])
            n_real = sum(getattr(t, "real_player_count", 0) for t in sel)
            n_total = sum(len(t.squad) for t in sel)
            print(f"Built world: {len(sel)} {title} (seed {world.base_seed}); "
                  f"real-roster players: {n_real}/{n_total}")
            return world

    return None


def _dedupe_teams(teams: List) -> List:
    seen = set()
    out = []
    for t in teams:
        if t.name not in seen:
            seen.add(t.name)
            out.append(t)
    return out


def build_initial_world() -> WorldSim:
    if find_db():
        world = _build_real_world()
        if world is not None:
            return world
    names = ["Arsenal", "Bayern", "Chelsea", "Dortmund", "Everton", "Fiorentina"]
    world = build_world(names)
    print(f"Built synthetic world: {', '.join(names)} (seed {world.base_seed})")
    return world


def show_menu() -> str:
    print()
    print("1  Play a season")
    print("2  Live match (commentary)")
    print("3  Full commentary of season opener")
    print("4  Explain a saved match (rerun by seed)")
    print("5  Season report")
    print("6  Financial snapshot")
    print("q  Quit")
    return input("> ").strip().lower()


def main(world: Optional[WorldSim] = None) -> None:
    if world is None:
        world = build_initial_world()
    else:
        print(f"Loaded world: {len(world.teams)} teams (seed {world.base_seed})")

    while True:
        cmd = show_menu()
        if cmd == "q":
            break
        if cmd == "1":
            print(world.play_season())
        elif cmd == "2":
            _live_match(world)
        elif cmd == "3":
            _season_opener(world)
        elif cmd == "4":
            _explain(world)
        elif cmd == "5":
            print(world.season_report())
            print()
            for row in world.history.seasons[-1:]:
                print(f"  Season {row['season']}: champions {row['champions']}")
        elif cmd == "6":
            _finances(world)
        else:
            print("Unknown option")


def _pick_team(world: WorldSim, prompt: str) -> Optional:
    big = len(world.teams) > 20
    if big:
        print(f"{len(world.teams)} teams available. Enter a number, or a "
              f"search term (e.g. 'Madrid') to filter. If several teams "
              f"match, pick one by number.")
    if not big:
        for i, t in enumerate(world.teams, 1):
            print(f"  {i:2d}  {t.name}")

    filtered: Optional[List] = None
    while True:
        choice = input(prompt).strip()
        if not choice:
            return None
        if choice.isdigit():
            n = int(choice)
            if filtered is not None and 1 <= n <= len(filtered):
                return filtered[n - 1]
            if 1 <= n <= len(world.teams):
                return world.teams[n - 1]
            print("  (number out of range)")
            continue
        matches = [t for t in world.teams
                   if choice.lower() in t.name.lower()]
        if len(matches) == 1:
            filtered = None
            return matches[0]
        if not matches:
            filtered = None
            print(f"  (no team matching '{choice}')")
            continue
        filtered = matches
        shown = len(matches) if len(matches) <= 25 else 25
        print(f"  {len(matches)} match"
              + ("es:" if len(matches) > 1 else ":")
              + " " + ", ".join(t.name for t in matches[:shown])
              + (" ..." if len(matches) > shown else ""))
        print("    (next type a number to pick from these, or search again)")
    return None


def _live_match(world: WorldSim) -> None:
    while True:
        home, away = _choose_pair(world)
        seed = input("Match seed [0=random]: ").strip()
        seed = random.randrange(2 ** 31) if seed in ("0", "") else int(seed)
        m = Match(home, away, context=MatchContext(competition="Friendly"),
                  seed=seed)
        m.simulate(finalize=False)
        print(f"\n{home.name} vs {away.name} (seed {seed})")
        print("Commands: next  final  analyse  exit")
        _commentary_loop(m)
        again = input("Play another game? [y/N]: ").strip().lower()
        if again not in ("y", "yes"):
            return


def _choose_pair(world: WorldSim):
    print("\nPick home team (blank=random).")
    home = _pick_team(world, "Home team number: ")
    if home is None:
        rng = random.Random()
        home, away = rng.sample(world.teams, 2)
        return home, away
    print("\nPick away team (blank=random).")
    away = _pick_team(world, "Away team number: ")
    if away is None:
        away = random.choice([t for t in world.teams if t is not home])
    return home, away


def _commentary_loop(m: Match) -> None:
    line = 0
    while True:
        cmd = input("> ").strip().lower()
        if cmd in ("exit", "back"):
            return
        if cmd == "next":
            feed, line = live_commentary(m.state, line)
            if not feed:
                print("(full time) type 'final'")
                continue
            for piece in feed[:6]:
                print(piece)
        if cmd == "final":
            print(full_time_report(m.state))
            return
        if cmd == "analyse":
            print(explain(m.state))
        else:
            print("Commands: next  final  analyse  exit")


def _season_opener(world: WorldSim) -> None:
    home, away = world.teams[0], world.teams[1]
    m = Match(home, away, context=MatchContext(competition=world.league_name),
              seed=world.season * 111 + 5)
    m.simulate(finalize=False)
    script = full_commentary(m.state).splitlines()
    print("\n".join(script[:40]))
    print("...")
    print(full_time_report(m.state))


def _explain(world: WorldSim) -> None:
    name = input("Held team name (blank=fresh): ").strip()
    if name:
        home = make_team(name, seed=99)
    else:
        home = make_team("Mystery XI", seed=99)
    away = make_team("Opponent", seed=12)
    seed = int(input("Match seed: ").strip() or "1")
    m = Match(home, away, seed=seed).simulate(finalize=False)
    print(explain(m.state))


def _finances(world: WorldSim) -> None:
    from football_sim.world import finances
    for t in world.teams:
        print(f"  {t.name:12s} £{t.money:7.1f}m  "
              f"worth £{finances.net_worth(t):7.1f}m  squad {len(t.squad)}")


if __name__ == "__main__":
    main()
