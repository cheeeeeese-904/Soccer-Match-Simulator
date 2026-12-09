"""Load legacy roster files (pre-blueprint saves) into playable teams.

Supports two distributions found in the workspace:

- ``roster_pl_*.py`` defining ``ROSTERS = {"Team": [(name, tier, position, rating), ...]}``
- ``nbi_squads_*.py`` defining ``NBI_SQUADS = {"Team": [(name, position, rating), ...]}``

Turn them into :class:`~football_sim.teams.team.Team` via
:func:`football_sim.world.squads.team_from_roster`.
"""

from __future__ import annotations

import glob
import importlib.util
import os
from typing import Dict, List, Tuple

from football_sim.teams.team import Team
from football_sim.world.squads import team_from_roster


def _load_defs(path: str) -> dict:
    """Execute a roster module and return its dict globals.

    Legacy files sometimes carry encoding-corrupted syntax errors; those
    are skipped (and reported) rather than aborting the whole load.
    """
    try:
        spec = importlib.util.spec_from_file_location("legacy_roster", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001 - tolerate corrupt legacy files
        print(f"  (skipped corrupt roster file {os.path.basename(path)}: {exc})")
        return {}
    out = {}
    for key, value in mod.__dict__.items():
        if isinstance(value, dict):
            out[key] = value
    return out


def roster_files(directory: str, pattern: str = "*") -> List[str]:
    names = [p for p in glob.glob(os.path.join(directory, "roster_*.py"))]
    names += [p for p in glob.glob(os.path.join(directory, "nbi_squads*.py"))]
    if pattern and pattern != "*":
        names = [p for p in names if pattern.lower() in os.path.basename(p).lower()]
    return sorted(names)


def _squads_from_defs(defs: dict) -> Dict[str, List[tuple]]:
    """Collect name -> entries regardless of the container shape in a file."""
    out: Dict[str, List[tuple]] = {}
    for key, value in defs.items():
        if not isinstance(value, dict):
            continue
        for squad_name, payload in value.items():
            if isinstance(payload, dict) and "players" in payload:
                entries = payload["players"]
            elif isinstance(payload, list):
                entries = payload
            else:
                continue
            out.setdefault(squad_name, []).extend(
                [tuple(e) for e in entries if isinstance(e, (list, tuple))])
    return out


def load_roster_teams(directory: str,
                      style: str = "balanced",
                      seed_base: int = 100,
                      country: str = "") -> Dict[str, Team]:
    """Build a team per squad across every legacy roster file found."""
    teams: Dict[str, Team] = {}
    for path in roster_files(directory):
        rows = _squads_from_defs(_load_defs(path))
        for i, (squad_name, entries) in enumerate(sorted(rows.items())):
            key = squad_name
            n = 1
            while key in teams:
                key = f"{squad_name} #{n}"
                n += 1
            teams[key] = team_from_roster(
                key, entries, style=style, country=country,
                seed=seed_base * (i + 1) + len(teams))
    return teams