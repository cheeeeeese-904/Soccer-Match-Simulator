"""Calendar / congestion regression checks (feature 8).

Three properties are pinned down here:

1.  European clubs play designated midweek rounds, so a continental schedule
    produces genuinely compressed turnarounds (3-4 days) while a team with no
    weekend-midweek split keeps a flat seven-day week.
2.  A full week of rest (or no fixture history at all) is the neutral
    baseline: congestion at kick-off is zero and the sharpness ceiling is
    untouched.
3.  A season boundary resets fixture history, so the opener of a new season
    is a fresh, fully-rested fixture rather than a phantom 0-day turnaround
    inherited from the final matchday of the one that just ended.
"""

from __future__ import annotations

from football_sim.players import fatigue as F
from football_sim.teams.team import Team
from football_sim.tournaments import scheduling
from football_sim.world.squads import make_team


def _fresh_team() -> Team:
    return make_team("Calendar Test FC", star=0.62, style="gegenpress", seed=13)


def _european_turnarounds() -> int:
    """Midweek rounds must compress the turnaround for European clubs."""
    normal = [scheduling.fixture_day(md, midweek=False) for md in range(20)]
    european = [scheduling.fixture_day(md, midweek=True) for md in range(20)]
    normal_gaps = [b - a for a, b in zip(normal, normal[1:])]
    euro_gaps = [b - a for a, b in zip(european, european[1:])]

    fails = 0
    if min(normal_gaps) != 7 or len(set(normal_gaps)) != 1:
        fails += 1
        print("  FAIL: non-European calendar should be a flat 7-day week, "
              f"got gaps {sorted(set(normal_gaps))}")
    if min(euro_gaps) >= 7:
        fails += 1
        print("  FAIL: European midweek rounds should compress turnarounds, "
              f"got gaps {sorted(set(euro_gaps))}")
    return fails


def _full_rest_is_neutral() -> int:
    """Fresh legs (or a full week) must carry no congestion at all."""
    fails = 0
    if F.congestion_fatigue(None) != 0.0:
        fails += 1
        print(f"  FAIL: no history should mean zero congestion, "
              f"got {F.congestion_fatigue(None)}")
    if F.congestion_sharpness(None) != 100.0:
        fails += 1
        print(f"  FAIL: no history should mean a full sharpness ceiling, "
              f"got {F.congestion_sharpness(None)}")
    if F.congestion_fatigue(F.FULL_REST_DAYS) != 0.0:
        fails += 1
        print(f"  FAIL: a full week's rest should clear congestion, "
              f"got {F.congestion_fatigue(F.FULL_REST_DAYS)}")
    if F.congestion_sharpness(F.FULL_REST_DAYS) != 100.0:
        fails += 1
        print(f"  FAIL: a full week's rest should restore the ceiling, "
              f"got {F.congestion_sharpness(F.FULL_REST_DAYS)}")
    if F.congestion_fatigue(0) <= 0.0:
        fails += 1
        print("  FAIL: a 0-day turnaround should carry heavy congestion")
    return fails


def _season_boundary_is_fresh() -> int:
    """The opener of a new season must not look like a 0-day turnaround."""
    team = _fresh_team()
    # Season N ends somewhere in the calendar; team's last fixture is on day 180.
    team.record_fixture(180)
    # The fixed flow: reset at the season boundary, then play the opener.  Were
    # the history not dropped, note_fixture_day(0) would read max(0, 0-180)==0
    # and treat a whole off-season as a 0-day turnaround.
    team.begin_season()
    team.note_fixture_day(0)
    fresh = team.days_since_last_match is None and not team.fixture_days
    fails = 0
    if not fresh:
        fails += 1
        print(f"  FAIL: season opener should be fully rested, "
              f"days_since_last_match={team.days_since_last_match}")
    return fails


CALENDAR_CHECKS = [
    ("european turnarounds", _european_turnarounds),
    ("full rest neutral", _full_rest_is_neutral),
    ("season boundary fresh", _season_boundary_is_fresh),
]


def calendar_checks() -> int:
    total = 0
    for name, fn in CALENDAR_CHECKS:
        fails = fn()
        print(f"== {name}: {'PASS' if fails == 0 else str(fails) + ' FAILS'}")
        total += fails
    return total


if __name__ == "__main__":
    raise SystemExit(1 if calendar_checks() else 0)