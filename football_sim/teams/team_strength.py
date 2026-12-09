"""Team strength model (section 4 of the blueprint).

Strength is never one number.  ``strengths(team)`` returns decomposed
components used by the match engine; each component is computed from the
XI's *effective* attributes (fatigue-aware) and the tactic settings.  This
is evaluated live during a match so substitutions and fatigue move the
numbers rather than faking them.
"""

from __future__ import annotations

from typing import Dict, List

from football_sim.teams.team import Team

# component -> list of (attribute, role->weight)
# roles: GK CB FB DM CM AM W ST


def _role_weights(component: str) -> Dict[str, float]:
    if component == "attack":
        return {"ST": 1.5, "W": 1.2, "AM": 1.1, "CM": 0.7, "FB": 0.4,
                "DM": 0.2, "CB": 0.1, "GK": 0.0}
    if component == "midfield":
        return {"CM": 1.4, "DM": 1.3, "AM": 1.2, "FB": 0.7, "W": 0.8,
                "ST": 0.3, "CB": 0.3, "GK": 0.0}
    if component == "defense":
        return {"CB": 1.5, "FB": 1.2, "DM": 1.1, "CM": 0.5, "W": 0.2,
                "AM": 0.1, "ST": 0.1, "GK": 0.4}
    if component == "gk":
        return {"GK": 1.0}
    if component == "pressing":
        return {"ST": 1.2, "W": 1.1, "AM": 1.0, "CM": 1.0, "DM": 0.9,
                "FB": 0.9, "CB": 0.7, "GK": 0.1}
    if component == "transition":
        return {"W": 1.4, "ST": 1.2, "AM": 1.1, "CM": 0.8, "FB": 0.9,
                "DM": 0.5, "CB": 0.3, "GK": 0.0}
    if component == "possession":
        return {"CM": 1.4, "DM": 1.2, "FB": 1.0, "AM": 1.1, "W": 0.9,
                "CB": 0.7, "ST": 0.5, "GK": 0.3}
    if component == "setpiece":
        return {"CB": 1.2, "ST": 1.1, "DM": 0.8, "CM": 0.7, "AM": 0.7,
                "FB": 0.5, "W": 0.6, "GK": 0.0}
    raise ValueError(component)


_ATTRIBS = {
    "attack": ["finishing", "shot_power", "long_shots", "positioning",
               "composure", "heading", "volleys", "dribbling", "ball_control"],
    "midfield": ["passing", "short_passing", "long_passing", "vision",
                 "ball_control", "composure", "positioning", "decisions"],
    "defense": ["tackling", "interceptions", "marking", "positioning",
                "defensive_awareness", "anticipation", "concentration",
                "heading", "strength"],
    "gk": ["gk_positioning", "gk_reflexes", "gk_handling", "gk_rushing",
           "gk_kicking", "anticipation", "concentration", "composure"],
    "pressing": ["work_rate", "stamina", "pace", "aggression", "tackling",
                 "positioning", "anticipation"],
    "transition": ["pace", "acceleration", "vision", "passing", "dribbling",
                   "ball_control", "decisions"],
    "possession": ["short_passing", "ball_control", "vision", "composure",
                   "passing", "decisions"],
    "setpiece": ["heading", "jumping", "strength", "shot_power", "crossing",
                 "long_passing", "composure"],
}


def _component_value(team: Team, component: str) -> float:
    rw = _role_weights(component)
    attrs = _ATTRIBS[component]
    xis = team.on_pitch() or team.starting_xi
    if not xis:
        return 50.0
    num = 0.0
    den = 0.0
    for p in xis:
        role = p.current_role or p.position
        role_w = rw.get(role, 0.3)
        total = 0.0
        for a in attrs:
            total += p.effective_attr(a)
        num += (total / len(attrs)) * role_w
        den += role_w
    v = num / den if den else 50.0
    return max(0.0, min(100.0, v))


def strengths(team: Team) -> Dict[str, float]:
    """Decomposed 0..100 strengths (attack, midfield, defense, gk,
    pressing, transition, possession, setpiece)."""
    s = {}
    for c in ("attack", "midfield", "defense", "gk", "pressing",
              "transition", "possession", "setpiece"):
        v = _component_value(team, c)
        t = team.tactic.settings
        if c == "pressing":
            v = v * (0.6 + 0.4 * t["pressing"])
        if c == "possession":
            v = v * (0.8 + 0.2 * min(1.0, t.get("tempo", 0.5)))
        if c == "transition":
            v = v * (0.7 + 0.3 * t.get("counter_tendency", 0.35))
        if c == "setpiece":
            v = v * (0.8 + 0.2 * t.get("set_piece_risk", 0.5))
        # club reputation edges every component slightly
        v *= 0.9 + 0.1 * (0.5 + team.reputation)
        s[c] = max(0.0, min(100.0, v))
    return s


def overall(team: Team) -> float:
    s = strengths(team)
    return (s["attack"] * 1.0 + s["midfield"] * 1.0 + s["defense"] * 1.0
            + s["gk"] * 0.8) / 3.8


def attack_factor(team: Team) -> float:
    return strengths(team)["attack"] / 100.0


def defense_factor(team: Team) -> float:
    return strengths(team)["defense"] / 100.0