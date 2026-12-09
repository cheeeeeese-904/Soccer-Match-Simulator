"""Player ratings (section 34 of the blueprint).

Ratings are calculated from actual performance (the event log) with
position-specific weightings.  A defender can earn 9.0 without scoring; a
keeper earns 9.2 through shot-stopping.  Used live for substitution
choices and post-match for the match centre.
"""

from __future__ import annotations

from typing import Optional

from football_sim.players.player import Player


def _masterclass_ceiling(player: Player) -> bool:
    """True only for a 10.0-worthy display.

    A perfect score must be earned by volume of *decisive* output, not by
    a single goal plus ordinary padding.  A 1-0 winner's lone scorer is
    a 9.x MOTM, not a perfect 10; a 10.0 needs a brace / a goal+assist
    (or a monster keeping/defensive shift) to sound credible.
    """
    c = player.counters
    role = player.current_role or player.position
    goals = c.get("goals", 0)
    assists = c.get("assists", 0)
    if goals >= 2:
        return True
    if goals >= 1 and assists >= 1:
        return True
    if role == "GK":
        # double-digit saves (or saves + a penalty stop) is a licence
        # to a perfect score even without scoring
        return c.get("saves", 0) + c.get("pen_saves", 0) * 5 >= 10
    if role in ("CB", "DM", "FB"):
        # a defender holding a clean sheet under siege can dominate
        return (c.get("interceptions", 0) * 2
                + c.get("tackles", 0) * 2
                + c.get("clearances", 0) >= 24
                and c.get("goals", 0) == 0)
    return False


def live_rating(player: Player, team_result: Optional[int] = None) -> float:
    """6.0 baseline, moved by real event counters.

    Defensive volume is capped at realistic per-match maxima so a defender
    buried under waves of oppresseion cannot rack a 10.0 from interceptions
    alone (a single defender hoards the deep-zone reads).  The score is then
    gated by result: a perfect 10.0 is reserved for winners, a draw caps at
    9.5 and a losing team at 9.0.
    """
    c = player.counters
    role = player.current_role or player.position

    r = 6.0
    touches = c.get("passes", 0) + c.get("touches", 0)

    if role == "GK":
        saves = c.get("saves", 0)
        conceded = c.get("conceded", 0)
        pens_saved = c.get("pen_saves", 0)
        # Shot-stopping still carries the score, but a keeper who ships a
        # hatful cannot post a 7.x just because the volume of saves was
        # high: a 7-1 defeat with seven stops is a 5.4, not a top-three
        # performance.  Conceded goals cost more than a save earns, so a
        # busy night only rescues a rating when the scoreline stayed close.
        r += min(saves, 14) * 0.24
        r += pens_saved * 1.0
        r -= conceded * 0.34
        r += min(touches, 30) / 30.0 * 0.3
    elif role in ("CB", "DM", "FB"):
        r += min(c.get("tackles", 0), 8) * 0.16
        r += min(c.get("interceptions", 0), 8) * 0.14
        r += min(c.get("clearances", 0), 12) * 0.10
        r += min(c.get("blocks", 0), 5) * 0.18
        r += min(c.get("aerial_duels_won", 0), 10) * 0.10
        r += min(c.get("passes", 0), 45) / 45.0 * 0.35
        r += c.get("goals", 0) * 1.2 + c.get("assists", 0) * 0.9
        r += min(c.get("xg", 0.0), 2.5) * 0.6
        r -= c.get("mistakes", 0) * 0.5
        r -= c.get("dribbles_faced_lost", 0) * 0.1
    elif role in ("CM", "AM", "W"):
        r += min(c.get("passes", 0), 50) / 50.0 * 0.55
        r += min(c.get("progressive_passes", 0), 20) * 0.08
        r += min(c.get("through_balls", 0), 8) * 0.18
        r += min(c.get("crosses", 0), 12) * 0.10
        r += min(c.get("tackles", 0), 8) * 0.12
        r += min(c.get("dribbles_success", 0), 12) * 0.12
        r += c.get("goals", 0) * 1.1 + c.get("assists", 0) * 1.0
        r += min(c.get("xg", 0.0), 2.5) * 0.6
        r -= c.get("pass_lost", 0) * 0.03
    elif role == "ST":
        r += c.get("goals", 0) * 1.3
        r += c.get("assists", 0) * 1.1
        r += min(c.get("xg", 0.0), 2.5) * 0.6
        r += min(c.get("shots", 0), 10) * 0.04
        r += min(c.get("dribbles_success", 0), 12) * 0.10
        r += min(c.get("aerial_duels_won", 0), 10) * 0.08
        r += min(c.get("passes", 0), 45) * 0.02

    r += (player.ability() - 62) / 100.0 * 0.4      # raw ability nudges

    # a sending-off blots any performance (a 47' pen + red is not a 10.0);
    # a booking stings a little
    if player.red_card:
        r -= 1.5
    r -= player.yellow_cards * 0.15

    # result gates: a perfect score only for the winning side; a heavy-loser
    # cannot reach double figures no matter how many interceptions they hoard
    if team_result == 1:
        r += 0.35
        ceiling = 10.0 if _masterclass_ceiling(player) else 9.5
    elif team_result == -1:
        r -= 0.45
        ceiling = 9.0
    else:
        ceiling = 9.5

    # A single-goal, no-assist outing is good, not legendary, unless there
    # was real underlying output (xG volume or creative involvement).
    goals = c.get("goals", 0)
    assists = c.get("assists", 0)
    xg = c.get("xg", 0.0)
    key_passes = c.get("progressive_passes", 0) + c.get("through_balls", 0) + c.get("crosses", 0) // 2
    if goals == 1 and assists == 0 and xg < 0.75 and key_passes < 4:
        ceiling = min(ceiling, 8.6)
    return max(1.0, min(ceiling, r))


def final_rating(player: Player, team_result: Optional[int] = None,
                 margin: int = 0) -> float:
    base = live_rating(player, team_result)
    # a contest between tired legs and sharpness
    fatigue_pen = (player.fatigue / 100.0) * 0.35
    r = base - fatigue_pen
    # A heavy defeat drags everyone down.  Without this, a winger who merely
    # completed 42 passes in a 0-6 loss still posted 7.0 and was named his
    # side's best player; real ratings for a side beaten by four or more sit
    # in the 5s.  A narrow loss keeps only the small gate applied above.
    if team_result == -1 and margin >= 2 and player.minutes_played > 0:
        r -= min(1.8, 0.18 * (margin - 1))
    return max(1.0, min(10.0, r))