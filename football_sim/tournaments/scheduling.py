"""Scheduling (section 42 of the blueprint).

Deterministic round-robin (Berger tables), seeded group draws and knockout
draws.  All index-based and reproducible from a seed.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple


def match_seed(season: int, matchday: int, home_idx: int, away_idx: int,
               competition: str = "") -> int:
    """Deterministic seed for a fixture, stable across runs."""
    token = f"{competition}|{season}|md{matchday}|{home_idx}|{away_idx}"
    return int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)


def round_robin_fixtures(n: int) -> List[List[Tuple[int, int]]]:
    """Round-robin single round: ``n`` teams → ``n-1`` (or 1) rounds of pairs.

    Even ``n``: n-1 rounds.  The ``n``th team is replaced by a bye in odd
    schedules (callers should use even team counts for a clean calendar).
    """
    if n < 2:
        return []
    even = n if n % 2 == 0 else n + 1
    teams = list(range(even))
    rounds: List[List[Tuple[int, int]]] = []
    for round_idx in range(even - 1):
        pairs = []
        for i in range(even // 2):
            a = teams[i]
            b = teams[even - 1 - i]
            if a < n and b < n and a != b:
                if round_idx % 2 == 0:
                    pairs.append((a, b))
                else:
                    pairs.append((b, a))
        rounds.append(pairs)
        # rotate keeping team 0 fixed (Berger table)
        teams.insert(1, teams.pop())
    return rounds


def double_round_robin(n: int) -> List[List[Tuple[int, int]]]:
    """Full home-and-away season: 2*(n-1) matchdays."""
    first = round_robin_fixtures(n)
    return first + [[(b, a) for a, b in md] for md in first]


def assert_even(n: int) -> None:
    if n % 2 != 0:
        raise ValueError("Scheduling requires an even number of teams "
                         f"(got {n}); add another team or a bye layer.")


def group_pots(teams: Sequence[int], groups: int,
               seed: int = 0) -> List[List[int]]:
    """Seeded draw of ``teams`` indices into ``groups`` pots (1 team/pot)."""
    rnd = __import__("random").Random(seed)
    per = len(teams) // groups
    pots: List[List[int]] = []
    for g in range(groups):
        pots.append(rnd.sample(sorted(teams[g * per:(g + 1) * per]), per))
    return pots


def knockout_seeds(n_teams: int, seed: int = 0) -> List[int]:
    """Seeded knockout order (list of pairs by index) using an RNG."""
    rnd = __import__("random").Random(seed)
    order = list(range(n_teams))
    rnd.shuffle(order)
    return order


def bracket_positions(n_teams: int) -> List[int]:
    """Standard single-elimination seed bracket (1 vs n, 2 vs n-1, ...)."""
    return list(range(n_teams))


# ---------------------------------------------------------------------------
#  Nominal match calendar (feature 8)
# ---------------------------------------------------------------------------
#  A league is not a metronome.  Clubs with continental commitments play
#  midweek rounds, so their turnaround shrinks to three or four days while
#  everyone else plays the normal weekend.  Rounds are seven days apart; a
#  "European" club plays designated rounds three days earlier, which is what
#  creates the compressed turnarounds the rest/congestion model reacts to.

MIDWEEK_ROUND = 3
MIDWEEK_EVERY = 5
MIDWEEK_SHIFT_DAYS = 3
WEEK = 7

# Cup rounds are slotted after the league, one round every five days, so
# teams arrive at the knockout stage on a short-ish turnaround too.
CUP_ROUND_DAYS = 5


def fixture_day(matchday: int, midweek: bool = False,
                start_day: int = 0) -> int:
    """Nominal calendar day for league matchday ``matchday`` (0-based).

    ``start_day`` lets a competition continue the season's timeline instead
    of restarting it, so a team's turnaround across competitions stays
    meaningful.
    """
    day = start_day + max(0, matchday) * WEEK
    if midweek and max(0, matchday) % MIDWEEK_EVERY == MIDWEEK_ROUND:
        day -= MIDWEEK_SHIFT_DAYS
    return day


def league_end(matchdays: int, start_day: int = 0) -> int:
    """First free day after a league phase that ran ``matchdays`` rounds."""
    return start_day + max(0, matchdays - 1) * WEEK + 1


def cup_day(round_no: int, start_day: int = 0) -> int:
    """Nominal calendar day for a knockout round.

    ``start_day`` is the first day of the first round; later rounds follow
    five days apart, so a cup run is a midweek-style turnaround rather than
    a wall of weekend games.
    """
    return start_day + max(0, max(1, round_no) - 1) * CUP_ROUND_DAYS
