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
from football_sim.ui.report_menu import explain_menu
from football_sim.world.squads import (make_team, load_rosters_file,
                                       load_rosters_folder,
                                       rosters_to_teams)
from football_sim.world.world_sim import WorldSim
from football_sim.teams.tactics import Tactic, STYLE_PRESETS
from football_sim.teams.formation import FORMATIONS

STYLES = ["gegenpress", "possession", "counter_attacking", "tiki_taka", "direct"]


# Bundled real-world-style rosters shipped with the project.  This is
# the first candidate ``find_db`` looks for, so a fresh
# ``python -m football_sim.ui.main`` run picks it up automatically
# with no extra setup.
BUNDLED_ROSTER_FILES = [
    os.path.join(os.path.dirname(__file__), "..", "world", "world_rosters.py"),
]


def _has_roster_files(folder: str) -> bool:
    """True if ``folder`` contains at least one ``roster_*.py`` file."""
    try:
        for fn in os.listdir(folder):
            if fn.lower().startswith("roster_") and fn.endswith(".py"):
                return True
    except OSError:
        pass
    return False


def merge_roster_sources(dst: dict, src: dict) -> None:
    """Merge ``src`` into ``dst`` without ever downgrading a team.

    A team is taken from ``src`` only when ``dst`` does not know it yet or
    when ``src`` carries *more* real players.  The bundled
    ``world_rosters.py`` is a condensed fallback -- it lists many clubs
    with no players at all and gives others a shallower squad than the
    full league files (West Ham 18 rows vs the league file's 23).  The old
    unconditional overwrite therefore threw away thousands of real players
    and turned real clubs into synthetic filler.
    """
    for team, rows in src.items():
        cur = dst.get(team)
        if cur is None or len(rows) > len(cur):
            dst[team] = rows


def world_cup_nationals() -> dict:
    """Full real national squads from ``world_cup.py``.

    Returns ``{country: [(name, tier, position, rating), ...]}``, or ``{}``
    when the database is not next to the project.  The per-league roster
    files cover clubs only, so national teams were being built from the
    sparse bundled fallback and padded by the synthetic generator.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.path.abspath(os.path.join(here, "..", "..")),
                 os.path.abspath(".")):
        path = os.path.join(base, "world_cup.py")
        if os.path.exists(path):
            try:
                from football_sim.world.squads import load_world_cup_database
                return dict(load_world_cup_database(path).get("nationals", {}))
            except Exception:
                return {}
    return {}


def upgrade_national_teams(rosters: dict) -> int:
    """Give national teams their real squads instead of filler.

    The synthetic filler that tops up a sparse roster assigns template
    positions at *random* (a winger ends up named in goal) and leaves a
    two-star side with nine ~64-rated players.  That mismatch sits right on
    the shot-gate cliff, so a "sparse national" fixture inflated shot
    volume about threefold (Poland 3-4 Norway ran to 56 shots).  When
    ``world_cup.py`` is present we upgrade every national team that is
    already in the roster set to its full 23-man squad.  Teams that are
    not present are left alone, so the loader never changes which teams
    exist.  Returns the number of teams upgraded.
    """
    upgraded = 0
    for team, rows in world_cup_nationals().items():
        cur = rosters.get(team)
        if cur is not None and len(rows) > len(cur):
            rosters[team] = rows
            upgraded += 1
    return upgraded


def find_db() -> str:
    """Look for a rosters source.

    Order of precedence:
      1. A ``rosters/`` folder next to the working directory or the
         package, or the project root itself when it holds real
         ``roster_*.py`` files.
      2. A single ``roster_*.py`` file next to the working directory
         or the package.
      3. ``world_rosters.py`` bundled inside ``football_sim/world/``
         (a condensed fallback, only used when no per-league real
         roster files exist).
    The user can also type a path manually via the permission prompt
    when none of these exist.
    """
    base = os.path.abspath(".")
    pkg = os.path.dirname(__file__)
    for d in (os.path.join(base, "rosters"),
              os.path.join(pkg, "..", "..", "rosters"),
              os.path.join(pkg, "..", "..")):
        try:
            if os.path.isdir(d) and _has_roster_files(d):
                return os.path.abspath(d)
        except OSError:
            continue
    for f in (os.path.join(base, "roster_england_national.py"),
              os.path.join(pkg, "..", "..", "roster_england_national.py")):
        try:
            if os.path.exists(f):
                return os.path.abspath(f)
        except OSError:
            continue
    for c in BUNDLED_ROSTER_FILES:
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

    # The discovered folder/file usually only ships part of the world
    # (often mid & lower-tier clubs).  The bundled world_rosters.py
    # holds the curated top squads (Arsenal, Real Madrid, Bayern, ...)
    # so always merge it in — its entries win on name collisions so the
    # big clubs keep their real rosters, and any club the folder is
    # missing gets added.
    bundled = BUNDLED_ROSTER_FILES[0]
    if os.path.abspath(bundled) != os.path.abspath(path):
        extra = load_rosters_file(bundled)
        if extra:
            merge_roster_sources(rosters, extra)
    # National teams live in world_cup.py, not the club roster files.
    # Upgrade them to their real squads so they are not fielded as a
    # two-star side padded with random-position filler.
    upgrade_national_teams(rosters)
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
    print("7  Manager Mode (Custom Tactics)")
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
        elif cmd == "7":
            _manager_mode(world)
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
            explain_menu(explain(m.state))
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


def _finances(world: WorldSim) -> None:
    from football_sim.world import finances
    for t in world.teams:
        print(f"  {t.name:12s} £{t.money:7.1f}m  "
              f"worth £{finances.net_worth(t):7.1f}m  squad {len(t.squad)}")


def _explain(world: WorldSim) -> None:
    name = input("Held team name (blank=fresh): ").strip()
    if name:
        home = make_team(name, seed=99)
    else:
        home = make_team("Mystery XI", seed=99)
    away = make_team("Opponent", seed=12)
    seed = int(input("Match seed: ").strip() or "1")
    m = Match(home, away, seed=seed)
    m.simulate(finalize=False)
    explain_menu(explain(m.state))


def _manager_mode(world: WorldSim) -> None:
    print("\n--- Manager Mode ---")
    print("Pick the team you want to manage (blank=random).")
    team = _pick_team(world, "Team number: ")
    if team is None:
        team = random.choice(world.teams)

    print(f"You are now the manager of {team.name}!")

    while True:
        print(f"\n--- {team.name} Tactics ---")
        print(f"Current: {team.tactic.summary()} | Formation: {team.formation}")
        print("1  Change Formation")
        print("2  Select Style Preset")
        print("3  Fine-Tune Settings")
        print("4  Play a Match")
        print("b  Back to Main Menu")

        cmd = input("> ").strip().lower()
        if cmd == "b":
            break
        elif cmd == "1":
            _change_formation(team)
        elif cmd == "2":
            _change_style(team)
        elif cmd == "3":
            _tweak_tactic(team)
        elif cmd == "4":
            _play_manager_match(world, team)
        else:
            print("Unknown option")

def _change_formation(team) -> None:
    print("\nAvailable Formations:")
    for i, name in enumerate(FORMATIONS.keys(), 1):
        print(f"  {i:2d}  {name}")

    choice = input("Pick a formation number: ").strip()
    if choice.isdigit():
        idx = int(choice) - 1
        names = list(FORMATIONS.keys())
        if 0 <= idx < len(names):
            name = names[idx]
            team.set_formation(name)
            print(f"Formation changed to {name}")
        else:
            print("Invalid number")
    else:
        print("Please enter a number")

def _change_style(team) -> None:
    print("\nAvailable Style Presets:")
    for i, name in enumerate(STYLE_PRESETS.keys(), 1):
        print(f"  {i:2d}  {name}")

    choice = input("Pick a style number: ").strip()
    if choice.isdigit():
        idx = int(choice) - 1
        names = list(STYLE_PRESETS.keys())
        if 0 <= idx < len(names):
            style = names[idx]
            team.set_tactic(Tactic.from_style(style))
            print(f"Style changed to {style}")
        else:
            print("Invalid number")
    else:
        print("Please enter a number")

def _tweak_tactic(team) -> None:
    while True:
        print(f"\n--- Fine-Tuning {team.name} ---")
        print(f"Pressing: {team.tactic['pressing']:.0%}")
        print(f"Defensive Line: {team.tactic['defensive_line']:.0%}")
        print(f"Tempo: {team.tactic['tempo']:.0%}")
        print(f"Risk: {team.tactic['risk']:.0%}")
        print("\nAdjust: (p)ressing, (l)ine, (t)empo, (r)isk, (b)ack")

        cmd = input("> ").strip().lower()
        if cmd == "b":
            break

        key_map = {"p": "pressing", "l": "defensive_line", "t": "tempo", "r": "risk"}
        if cmd in key_map:
            key = key_map[cmd]
            val = input(f"Enter new value for {key} (0.0 to 1.0): ").strip()
            try:
                team.tactic.set(key, float(val))
            except ValueError:
                print("Invalid number")
        else:
            print("Unknown option")

def _play_manager_match(world: WorldSim, team) -> None:
    print("\nFinding an opponent...")
    # Use _choose_pair but force home as the managed team
    # _choose_pair picks home and away. We just want an away team.
    away = _pick_team(world, "Pick opponent (blank=random): ")
    if away is None:
        away = random.choice([t for t in world.teams if t is not team])

    seed = input("Match seed [0=random]: ").strip()
    seed = random.randrange(2 ** 31) if seed in ("0", "") else int(seed)

    m = Match(team, away, context=MatchContext(competition="Manager Friendly"),
              seed=seed)
    m.simulate(finalize=False)
    print(f"\n{team.name} vs {away.name} (seed {seed})")
    print("Commands: next  final  analyse  exit")
    _commentary_loop(m)

    print("\nMatch over! Returning to Manager Menu.")


if __name__ == "__main__":
    import sys
    if "--text" in sys.argv:
        main()
    else:
        from football_sim.ui.gui import MatchGUI
        MatchGUI().mainloop()
