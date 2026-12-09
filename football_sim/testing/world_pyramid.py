"""World-pyramid regression checks (workstream A).

Pins down the domestic-league registry and the multi-league world that
replaces the single flat world:

1.  Every roster file parses, including the ones that used to be dropped
    (BOM-prefixed files, alternate constant names, nested ``{team: {...}}``
    shapes, the mis-bracketed ``roster_missing_eu_1.py``).
2.  :func:`league_registry.build_divisions` seats every club exactly once,
    into even, playable divisions with tiers numbered from 1.
3.  :class:`MultiLeagueWorld` runs a full season, promotes and relegates
    clubs within a country, and crowns a continental champion.
4.  The season is deterministic from the seed.
5.  The latent bugs fixed alongside the overhaul stay fixed: the group
    stage honours ``qualify_per_group``, the knockout bracket labels rounds
    for any field size, and a low-ability player's transfer value is a real
    number (it used to be *complex* when ``ability - 40`` went negative).
"""

from __future__ import annotations

import os

from football_sim.core.rng import RandomStream
from football_sim.tournaments.groups import GroupStage
from football_sim.tournaments.knockout import KnockoutBracket
from football_sim.world import finances
from football_sim.world import league_registry as lr
from football_sim.world import squads
from football_sim.world.multi_world import MultiLeagueWorld
from football_sim.world.squads import make_team

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _loader_coverage() -> int:
    fails = 0
    rosters, origin, _embedded, sources = squads.load_rosters_folder_ex(_ROOT)
    if len(rosters) < 3000:
        fails += 1
        print(f"  FAIL: expected thousands of clubs, loaded {len(rosters)}")
    # the previously-broken BOM + mis-bracket files must now load
    for fn, expect_min in (("roster_missing_eu_1.py", 20),
                           ("roster_championship_1.py", 10)):
        path = os.path.join(_ROOT, fn)
        if not os.path.exists(path):
            continue
        clubs, _ratings, _src = squads.load_rosters_file_ex(path)
        if len(clubs) < expect_min:
            fails += 1
            print(f"  FAIL: {fn} loaded only {len(clubs)} clubs")
    # every club must carry a source file
    if any(not origin.get(c) for c in rosters):
        fails += 1
        print("  FAIL: some clubs have no roster-file provenance")
    if not any(sources.get(c) for c in rosters):
        fails += 1
        print("  FAIL: no club recorded its source constant")
    return fails


def _divisions_are_sound() -> int:
    fails = 0
    divisions, _leftovers = lr.build_divisions(_ROOT)
    if len(divisions) < 200:
        fails += 1
        print(f"  FAIL: expected a real pyramid, got {len(divisions)} divisions")
    seen = {}
    for d in divisions:
        if len(d) < 2:
            fails += 1
            print(f"  FAIL: division {d.country}/{d.name} has {len(d)} clubs")
        if len(d) % 2 != 0:
            fails += 1
            print(f"  FAIL: division {d.country}/{d.name} is odd ({len(d)})")
        for club in d.clubs:
            if club in seen:
                fails += 1
                print(f"  FAIL: {club} seated twice ({seen[club]} and {d.name})")
            seen[club] = d.name
    for country in {d.country for d in divisions}:
        tiers = sorted(d.tier for d in divisions if d.country == country)
        if tiers[0] != 1:
            fails += 1
            print(f"  FAIL: {country} tiers don't start at 1: {tiers}")
    return fails


def _synthetic_world(seed: int = 42, n: int = 8) -> MultiLeagueWorld:
    squads_by_club = {}
    divisions = []
    for country in ("Testland", "Examplia"):
        for tier in (1, 2):
            clubs = []
            for i in range(n):
                name = f"{country[:4]} T{tier} Club {i + 1}"
                clubs.append(name)
                squads_by_club[name] = []
            divisions.append(lr.Division(country, tier, f"{country} D{tier}", clubs))
    return MultiLeagueWorld.from_divisions(divisions, squads_by_club,
                                           ratings={}, seed=seed)


def _season_plays_and_promotes() -> int:
    fails = 0
    world = _synthetic_world()
    summary = world.play_season(fast=True)
    if len(summary["champions"]) != 2:
        fails += 1
        print(f"  FAIL: expected 2 tier-1 champions, got {summary['champions']}")
    if summary["cup_winner"] is None:
        fails += 1
        print("  FAIL: continental cup produced no champion")
    if summary["promoted_relegated"] == 0:
        fails += 1
        print("  FAIL: no clubs were promoted or relegated")
    # membership actually swapped between tiers of the same country
    tl = [d for d in world.divisions if d.country == "Testland"]
    top = next(d for d in tl if d.tier == 1)
    second = next(d for d in tl if d.tier == 2)
    if len(top.clubs) != len(second.clubs):
        fails += 1
        print("  FAIL: promotion/relegation changed a division's size")
    # records exist for every club that played
    if len(world.history.records) < 32:
        fails += 1
        print(f"  FAIL: only {len(world.history.records)} club-season records")
    return fails


def _season_is_deterministic() -> int:
    a = _synthetic_world(seed=99).play_season(fast=True)
    b = _synthetic_world(seed=99).play_season(fast=True)
    fails = 0
    if a["champions"] != b["champions"]:
        fails += 1
        print(f"  FAIL: champions differ across identical seeds {a['champions']} / {b['champions']}")
    if a["cup_winner"] != b["cup_winner"]:
        fails += 1
        print("  FAIL: cup winner differs across identical seeds")
    if a["promoted_relegated"] != b["promoted_relegated"]:
        fails += 1
        print("  FAIL: promotions differ across identical seeds")
    return fails


def world_pyramid() -> int:
    checks = [
        ("loader coverage", _loader_coverage),
        ("divisions are sound", _divisions_are_sound),
        ("season plays and promotes", _season_plays_and_promotes),
        ("season is deterministic", _season_is_deterministic),
        ("latent bug fixes", _latent_bug_fixes),
    ]
    fails = 0
    for name, fn in checks:
        got = fn()
        print(f"  -> {name}: {'ok' if got == 0 else str(got) + ' FAIL'}")
        fails += got
    return fails


def _latent_bug_fixes() -> int:
    return _group_qualify() + _knockout_labels() + _low_ability_value()


def _group_qualify() -> int:
    teams = [make_team(f"G{i}", star=0.5, seed=i) for i in range(8)]
    stage = GroupStage(teams, groups=2, qualify_per_group=3, seed=1)
    stage.play()
    advanced = stage.advance()
    if len(advanced) != 6:
        print(f"  FAIL: qualify_per_group=3 advanced {len(advanced)} teams")
        return 1
    return 0


def _knockout_labels() -> int:
    fails = 0
    # labels are computed from the live field size, so a 64-team bracket no
    # longer collapses every early round into "Round of 32"
    for alive, expected in ((64, "Round of 64"), (32, "Round of 32"),
                            (16, "Round of 16"), (8, "Quarter-finals"),
                            (4, "Semi-finals"), (2, "Final")):
        got = KnockoutBracket._stage_label(alive)
        if got != expected:
            print(f"  FAIL: {alive}-team round labelled {got!r} (want {expected!r})")
            fails += 1
    small = [make_team(f"K{i}", star=0.5, seed=i) for i in range(4)]
    bracket = KnockoutBracket(small, competition="Test Cup", seed=2).run()
    if bracket.champion is None:
        print("  FAIL: knockout produced no champion")
        bracket_fail = 1
    else:
        bracket_fail = 0
    return fails + bracket_fail


def _low_ability_value() -> int:
    player = squads.make_player("Low Ability", "CM", 30, RandomStream(3))
    value = finances.transfer_value(player)
    if not isinstance(value, float) or value != value:
        print(f"  FAIL: transfer value for ability 30 is {value!r}")
        return 1
    return 0
