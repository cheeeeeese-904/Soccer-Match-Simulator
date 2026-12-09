"""Fixture-level squad rotation and lineup planning.

Real managers do not field the best XI in every game.  They rotate through a
compressed fixture list, hand debuts to youngsters in low-stakes league
games, rest the legs of a veteran who has just played three times in eight
days, and keep the first choice out when nothing is at stake.

This module turns that judgement into a deterministic lineup plan.  A
competition calls :func:`prepare_fixture` before kick-off; the resulting XI
is locked onto the team (``Team.lineup_locked``) so the engine's automatic
:func:`Team.pick_xi` cannot overwrite it, and released again afterwards.

Everything here is seeded off the fixture, never off global randomness, so a
season replays identically.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from football_sim.core.rng import RandomStream
from football_sim.players.fatigue import FULL_REST_DAYS
from football_sim.teams.formation import compatibility
from football_sim.teams.team import Player, Team

# A league game is worth rotating into; a cup tie is not.
KNOCKOUT_ROTATION = 0
MAX_CHANGES = 4

# "No gain" rule: a manager will not drop a first choice for a player who is
# materially worse, so a swap is only worth making inside this ability gap.
NO_GAIN_GAP = 6.0

# Older players are rotated out sooner; young ones are the ones brought in.
AGE_REST_WEIGHT = 0.9
YOUNG_AGE = 21
# Minutes over the last few matches that make a starter a rotation candidate.
MINUTE_LOAD_WEIGHT = 0.10
# A player who has not played at all is never a drop candidate.
LOAD_WINDOW = 3


# ----------------------------------------------------------------------
def _days(team: Team) -> Optional[int]:
    return team.days_since_last_match


def _congested(team: Team) -> bool:
    """True when the turnaround is shorter than a normal league week.

    A weekly game is not congestion; three games inside eight days is.
    """
    d = _days(team)
    if d is not None and d < FULL_REST_DAYS:
        return True
    return team.fixtures_within(8) >= 3


def plan_rotation(team: Team, importance: float = 0.6,
                  is_knockout: bool = False,
                  rng: Optional[RandomStream] = None) -> int:
    """How many starters the manager should change for this fixture.

    A cup tie or a high-stakes league game gets the first choice out; a
    low-stakes league game gets a couple of changes; a congested calendar
    pushes the number up because rested legs matter more than a full week of
    training.
    """
    if is_knockout or importance >= 0.85:
        return KNOCKOUT_ROTATION

    if importance >= 0.7:
        changes = 1
    else:
        changes = 2

    if _congested(team):
        changes += 1

    if rng is not None:
        # A little variety: even a settled side now and then gives a fringe
        # player a start, and a manager with a thin bench simply cannot.
        if rng.chance(0.35):
            changes += 1
        if rng.chance(0.15):
            changes -= 1

    return max(0, min(MAX_CHANGES, changes))


# ----------------------------------------------------------------------
def _load_penalty(team: Team) -> dict:
    """Minutes played over the recent window, keyed by player id."""
    return team.minutes_last_matches(LOAD_WINDOW)


def _drop_score(player: Player, load: dict) -> float:
    """Higher = a stronger candidate to be rested.

    Weighted towards the players who have been doing the running and the
    ones whose legs recover slowest, which is how managers actually pick
    who to leave out.
    """
    minutes = load.get(id(player), 0.0)
    if minutes <= 0.0:
        return 0.0
    score = MINUTE_LOAD_WEIGHT * minutes
    if player.age > YOUNG_AGE:
        score += AGE_REST_WEIGHT * (player.age - YOUNG_AGE)
    return score


def _best_replacement(bench: List[Player], out_player: Player,
                      role: str) -> Optional[Player]:
    """The bench player who most nearly replaces ``out_player``.

    Applies the "no gain" rule: nobody comes in who is more than
    :data:`NO_GAIN_GAP` ability points worse than the man he replaces, no
    matter how much he needs minutes.
    """
    threshold = out_player.ability() - NO_GAIN_GAP
    best: Optional[Player] = None
    best_score = 0.0
    for candidate in bench:
        if candidate.injury_status == "injured":
            continue
        if candidate.ability() < threshold:
            continue
        score = compatibility(candidate.position, role) * (candidate.ability() / 100.0)
        if score > best_score:
            best_score = score
            best = candidate
    return best


def rotate_lineup(team: Team, changes: int) -> List[Tuple[Player, Player]]:
    """Apply up to ``changes`` swaps to the best available XI.

    Returns the (out, in) pairs actually made, so callers can report the
    rotation.  The side is left on ``team.starting_xi`` / ``team.bench``
    with ``on_pitch`` flags and roles consistent; the caller decides whether
    to lock it.
    """
    # Always rebuild from scratch: with no rotation planned the locked XI must
    # still be the best available one rather than the previous fixture's.
    team.pick_xi()
    if changes <= 0:
        return []

    load = _load_penalty(team)
    xi = list(team.starting_xi)
    bench = list(team.bench)
    pairs: List[Tuple[Player, Player]] = []

    # Who is most deserving of a rest is decided up front, the way a manager
    # reads two or three names off the team sheet.  Deciding one swap at a
    # time would let the player who just came on be dropped straight back out.
    order = sorted((i for i, p in enumerate(xi) if p.current_role != "GK"),
                   key=lambda i: (-_drop_score(xi[i], load), i))

    for slot in order:
        if len(pairs) >= changes:
            break
        out_player = xi[slot]
        role = out_player.current_role
        incoming = _best_replacement(bench, out_player, role)
        if incoming is None:
            # nothing in the squad is close enough: keep him in
            continue

        xi[slot] = incoming
        incoming.current_role = role
        # identity, not equality: two squad members can be worth-identical
        bench = [p for p in bench if p is not incoming]
        bench.append(out_player)
        out_player.current_role = "SUB"
        pairs.append((out_player, incoming))

    team.starting_xi = xi
    team.bench = bench
    return pairs


# ----------------------------------------------------------------------
def prepare_fixture(team: Team, importance: float = 0.6,
                    is_knockout: bool = False,
                    rng: Optional[RandomStream] = None,
                    day: Optional[int] = None) -> List[Tuple[Player, Player]]:
    """Plan, apply and lock the lineup for one fixture.

    Call immediately before constructing the ``Match``; release the lock with
    :func:`release_fixture` once the match is over.
    """
    if day is not None:
        team.note_fixture_day(day)
    changes = plan_rotation(team, importance=importance,
                            is_knockout=is_knockout, rng=rng)
    pairs = rotate_lineup(team, changes)
    team.lock_lineup()
    return pairs


def release_fixture(team: Team, day: Optional[int] = None) -> None:
    """Unlock the lineup and, when given a day number, log the fixture."""
    team.unlock_lineup()
    if day is not None:
        team.record_fixture(day)
