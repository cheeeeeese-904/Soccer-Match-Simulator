"""World-Cup style tournament CLI (priority #7).

Simulates a big tournament: seeded groups of four, a round-robin group
stage, the top two from each group advancing to a knockout bracket that
runs to a final, then prints group tables, the full bracket, the golden
boot table, and an analyst narrative (see ``debug.analyst``) for the final.

Everything is deterministic for a given field and seed.

Run::

    python -m football_sim.tournaments --teams 32 --seed 2026
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

from football_sim.world.squads import (load_world_cup_database,
                                       real_national_teams)
from football_sim.tournaments import groups as groups_mod
from football_sim.tournaments.knockout import KnockoutBracket
from football_sim.debug import analyst


def build_field(country_teams: Dict[str, "object"], size: int) -> List:
    """The ``size`` strongest national sides (deterministic by ability)."""
    ranked = sorted(country_teams.values(),
                    key=lambda t: (t.mean_ability(), t.name), reverse=True)
    return ranked[:size]


def _add_state_goals(table: Dict[str, int], state) -> None:
    for e in state.events:
        if e.type in ("GOAL", "PENALTY_GOAL"):
            name = e.player or "?"
            table[name] = table.get(name, 0) + 1


def run_tournament(field: List, season: int = 2026, seed: int = 2026) -> dict:
    groups = max(1, len(field) // 4)
    if len(field) % 4 != 0:
        raise ValueError(f"Tournament field must be a multiple of 4 "
                         f"(got {len(field)}).")
    stage = groups_mod.GroupStage(field, groups=groups, qualify_per_group=2,
                                  competition="World Cup", season=season,
                                  seed=seed)
    stage.play()
    adv = stage.advance()

    top_scorers: Dict[str, int] = {}
    for g in stage.groups:
        for rec in g.league.results.values():
            for _min, _t, player, _a in rec.goals_detail:
                top_scorers[player] = top_scorers.get(player, 0) + 1

    bracket = KnockoutBracket(adv, competition="World Cup", season=season,
                              seed=seed)
    bracket.run()
    for results in bracket.rounds:
        for r in results:
            if r.state is not None:
                _add_state_goals(top_scorers, r.state)

    final_state = bracket.rounds[-1][0].state if bracket.rounds else None
    return {
        "stage": stage,
        "bracket": bracket,
        "final_state": final_state,
        "top_scorers": sorted(top_scorers.items(),
                              key=lambda kv: (-kv[1], kv[0])),
    }


def report(res: dict, size: int) -> str:
    lines: List[str] = []
    lines.append(f"=== WORLD CUP STYLE ({size} TEAMS) ===")
    lines.append("")
    lines.append(res["stage"].tables())
    adv = res["stage"].advance()
    lines.append("")
    lines.append("Advanced to the knockout stage "
                 f"({len(adv)} teams - group winners first):")
    lines.append("  " + "  ".join(t.name for t in adv))
    lines.append("")
    lines.append(res["bracket"].report())
    ts = res["top_scorers"]
    if ts:
        lines.append("")
        lines.append("Golden Boot:")
        for name, g in ts[:5]:
            lines.append(f"  {name:<28}{g}")
    fs = res["final_state"]
    if fs is not None:
        lines.append("")
        lines.append("--- ANALYST MATCH CENTRE: THE FINAL ---")
        lines.append("")
        lines.append(analyst.analyst_report(fs))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="football_sim.tournaments")
    ap.add_argument("--teams", type=int, default=32,
                    help="field size (multiple of 4; default 32)")
    ap.add_argument("--seed", type=int, default=2026,
                    help="deterministic tournament seed (default 2026)")
    ap.add_argument("--data", default="world_cup.py",
                    help="path to the world_cup.py database")
    args = ap.parse_args(argv)

    size = args.teams
    if size % 4 != 0:
        print(f"error: --teams must be a multiple of 4 (got {size})")
        return 2
    path = args.data
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), "..", "..", "world_cup.py")
    if not os.path.exists(path):
        print("error: world_cup.py database not found (pass --data)")
        return 2

    db = load_world_cup_database(path)
    if not any(key in db.get("nationals", {}) for key in list(db.get("nationals", {}))[:1]):
        print("error: no national rosters found in database")
        return 2
    pool = real_national_teams(db)
    if len(pool) < size:
        print(f"error: database has only {len(pool)} national teams "
              f"(need {size})")
        return 2
    field = build_field(pool, size)
    print(f"Field: {'; '.join(t.name for t in field[:8])} ... "
          f"(+{len(field) - 8} more)   [seed {args.seed}]")
    print()
    res = run_tournament(field, season=args.seed + 1, seed=args.seed)
    print(report(res, size))
    return 0


if __name__ == "__main__":
    sys.exit(main())