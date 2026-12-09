"""Pressing (section 20 / tactics).

Pressing is what it says: the defending team applies pressure derived from
its pressing intensity, its positioning talent and its *fatigue*.  As legs
go, the press goes.  The overall pressing level of the opponent's build-up
skill then shapes how dangerous that press is.

This module also exposes two canonical 0..1 scores used across the
simulator:

* :func:`tactical_intensity` — how physically demanding the team's shape
  is.  The fatigue system multiplies every per-action cost by this
  number, so a heavy press / high line tires noticeably faster than a
  low block.  ``Team.tactical_intensity()`` is a thin convenience
  wrapper around this function.

* :func:`high_line_exposure` — how much space is behind the back line.
  Transitions / counters read this to decide whether a turnover
  becomes a clean run on goal.  ``Team.high_line_exposure()`` is the
  convenience wrapper.
"""

from __future__ import annotations

from football_sim.teams.team import Team
from football_sim.simulation import pitch
from football_sim.simulation import defending as defmod


def tactical_intensity(team: Team) -> float:
    """0..1 score of how physically demanding the team's shape is.

    Driven by:
      * ``pressing`` setting (how often they chase the ball)
      * ``line_height`` setting (high line -> more recovery sprints);
        falls back to ``defensive_line`` for older tactic presets that
        don't carry the ``line_height`` alias.
      * ``aggression`` setting (more fouls / duels)

    A passive low-block scores near 0; a full-throttle high press with a
    high line and aggressive tackling scores near 1.
    """
    s = team.tactic.settings
    pressing = s.get("pressing", 0.5)
    line = s.get("line_height", s.get("defensive_line", 0.5))
    aggression = s.get("aggression", 0.5)
    raw = pressing * 0.55 + line * 0.30 + aggression * 0.15
    return max(0.0, min(1.0, raw))


def high_line_exposure(team: Team) -> float:
    """0..1 score of how much space is behind this team's back line.

    A low block leaves almost nothing in behind; a gegenpress / very-high
    line offers a lot.  Counter-attacks add this to the chance that a
    turnover becomes a clear running-onto-ball opportunity.  Aggression
    is intentionally excluded — it's a *with-ball* trait; vulnerability
    is mostly a function of where the back line sits.
    """
    s = team.tactic.settings
    line = s.get("line_height", s.get("defensive_line", 0.5))
    pressing = s.get("pressing", 0.5)
    raw = line * 0.85 + pressing * 0.15
    return max(0.0, min(1.0, raw))


def effective_press(sim, defending_idx: int, zone: int) -> float:
    """Pressure 0..1 the defending side applies at ``zone``."""
    def_team: Team = sim.team(defending_idx)
    att_team: Team = sim.team(1 - defending_idx)
    base = defmod.defensive_pressure(def_team, att_team, zone)

    # pressing fades with fatigue of the front pressers
    pressers = [p for p in def_team.on_pitch()
                if p.current_role in ("ST", "W", "AM", "CM", "DM") and p.current_role != "GK"]
    if pressers:
        avg_fat = sum(p.fatigue for p in pressers) / len(pressers)
        base *= (1.0 - avg_fat / 100.0 * 0.35)

    # Pressing effect is capped by the *relative* quality gap: an elite
    # back line pressing a weak side is suffocating; a weak side's high
    # press against a vastly better team is a mirage.  The tactical
    # ``pressing`` setting alone over-values the underdog's intensity,
    # so modulate by (def_mean - att_mean)/100 (zero for balanced games).
    quality_gap = (def_team.mean_ability() - att_team.mean_ability()) / 100.0
    base += quality_gap * 0.90

    # tactical matchup: press intensity vs opponent build-up resilience
    s = def_team.tactic.settings
    intensity = s["pressing"]
    pos = sim.strength(1 - defending_idx)["possession"]
    resilience = (pos / 100.0)
    matchup = (intensity - 0.5) * 0.08 + (0.5 - resilience) * 0.08
    base += matchup
    return max(0.05, min(0.95, base))
