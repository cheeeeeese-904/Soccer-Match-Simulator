"""Club finances (section 36 of the blueprint).

A lightweight, honest economy: income comes from matchday receipts and prize
money (both driven by reputation/position), costs come from wages.  Player
values are derived from ability, age and profile — never arbitrary tables.
"""

from __future__ import annotations

from typing import Dict, Optional

from football_sim.players.player import Player
from football_sim.teams.team import Team

_POS_VALUE_MULT = {
    "GK": 1.0, "CB": 0.95, "FB": 0.85, "DM": 0.85, "CM": 0.9,
    "AM": 0.9, "W": 1.1, "ST": 1.2,
}


def transfer_value(player: Player) -> float:
    """Market value in millions (£m)."""
    ab = player.ability()
    age = max(16, player.age)
    # peak curve: peaks ~24, declines after 29
    if age <= 24:
        age_factor = 1.0 + (24 - age) * 0.04
    elif age <= 29:
        age_factor = 1.0 - (age - 24) * 0.05
    else:
        age_factor = 1.0 - (age - 24) * 0.09
    pos = _POS_VALUE_MULT.get(player.position, 1.0)
    # quadratic-then-steep so stars are worth enormously more than average.
    # Clamp at 0 first: a negative base raised to a fractional power is a
    # *complex* number in Python, which used to crash the wage roll for any
    # low-ability squad-filler (ability < 40).
    base = max(0.0, ab - 40.0) ** 2.3 / 45.0 * 0.9
    value = max(0.1, base * age_factor * pos)
    if player.injury_status == "injured":
        value *= 0.6
    return round(value, 2)


def weekly_wages(player: Player) -> float:
    """Weekly wage in £k (thousands)."""
    value = transfer_value(player)
    return round(max(1.0, value * 0.9), 1)


def annual_wage_bill(team: Team) -> float:
    return round(sum(weekly_wages(p) for p in team.squad) * 52.0 / 1000.0, 2)


def matchday_income(team: Team) -> float:
    """Per home league match, £m. Reputation scales attendance & pricing."""
    cap_perc = 0.55 + team.reputation * 0.45          # attendance factor
    capacity = 35000 + team.reputation * 55000        # stadium proxy
    price = 22 + team.reputation * 40                  # ticket price £
    revenue = capacity * cap_perc * price / 1e6        # £m
    return round(revenue * (1.0 + team.home_strength * 0.3), 2)


def prize_money(position: int, teams: int = 1, total: float = 60.0) -> float:
    """League prize money by table position (£m). Weighted tail."""
    if teams <= 0:
        return 0.0
    rank_from_bottom = teams - position
    share = rank_from_bottom / (teams * (teams - 1) / 2.0)
    return round(total * max(0.02, share), 2)


def net_worth(team: Team) -> float:
    worth = team.money
    for p in team.squad:
        worth += transfer_value(p)
    return round(worth, 2)