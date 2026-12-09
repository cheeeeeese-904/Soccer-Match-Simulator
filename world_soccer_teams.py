"""
world_soccer_teams.py
=====================
A roster of 50 real-world clubs, ready to play against each other using the
world_soccer engine. Each team has a distinct tactical identity (style) and a
strength level, plus a handful of star players to give its squad character.

Typical usage
-------------
    import world_soccer as ws
    import world_soccer_teams as wst

    liverpool = wst.team("Liverpool")
    city      = wst.team("Man City")

    ws.set_seed(1)
    m = ws.Match(liverpool, city)
    state = m.simulate()
    print(state.score)

    # or run a long benchmark:
    ws.run_benchmark(liverpool, city, n_matches=1000, seed=1)

    # or print the whole roster:
    wst.list_teams()
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import world_soccer as ws
from world_soccer import (
    GK_ATTRIBUTES,
    OUTFIELD_ATTRIBUTES,
    TACTICS,
    Team,
)

# ============================================================================
#  STAR-PLAYER SPEC FORMAT
# ============================================================================
#   (name, position, overrides, star_name)
#     name      : display name of the player
#     position  : GK / CB / FB / DM / CM / AM / W / ST
#     level     : player quality on 0..1 (base for attributes)
#     overrides : optional {attribute: 0..100} to make a player special
# ----------------------------------------------------------------------------

_FILL_POSITIONS = [
    "GK", "CB", "CB", "FB", "FB", "DM", "CM", "CM", "W", "W", "ST",
    "GK", "CB", "CM", "W", "ST", "FB", "DM",
]


def _make_player(name: str, position: str, level: float,
                 overrides: Optional[Dict[str, float]] = None) -> ws.Player:
    attrs = {}
    keys = GK_ATTRIBUTES if position == "GK" else OUTFIELD_ATTRIBUTES
    for k in keys:
        # base from level with small natural spread
        v = level + (ws.rand() - 0.5) * 0.2 * (1 - level) * 2
        attrs[k] = 100 * ws.clamp(v)
    if overrides:
        for k, v in overrides.items():
            attrs[k] = float(v)
    personality = {
        "composure": 100 * (level + (ws.rand() - 0.5) * 0.2),
        "risk_taking": 100 * (0.45 + (ws.rand() - 0.5) * 0.4),
        "aggression": 100 * (0.40 + (ws.rand() - 0.5) * 0.5),
        "injury_prone": 100 * (0.25 + (ws.rand() - 0.5) * 0.2),
    }
    return ws.Player(name=name, position=position, attributes=attrs,
                     personality=personality, age=20 + int(ws.rand() * 12))


def team_from_spec(spec: dict) -> Team:
    """Build a world_soccer Team from a roster spec dict.

    spec keys:
      name          : club name
      style         : one of TACTICS keys
      level         : overall strength 0..1 (drives filler + base attrs)
      manager       : conservative/aggressive/tactician/youth/rotation/balanced
      stars         : list of (name, position, level, overrides)
                      OR list of (name, position, level)
      attrs         : optional dict of team-attribute overrides (0..100)
    """
    name = spec["name"]
    style = spec["style"]
    level = spec.get("level", 0.7)
    manager = spec.get("manager", "balanced")
    stars = spec.get("stars", [])
    attrs_override = spec.get("attrs", {})

    # ---- Build the squad ----
    players: List[ws.Player] = []
    star_positions: List[str] = []
    for s in stars:
        sn, sp, sl = s[0], s[1], s[2]
        ov = s[3] if len(s) > 3 else None
        players.append(_make_player(sn, sp, sl, ov))
        star_positions.append(sp)

    # Fill remaining slots to reach an 18-man squad (11 starters).
    fill_idx = 0
    while len(players) < 18:
        pos = _FILL_POSITIONS[fill_idx % len(_FILL_POSITIONS)]
        fill_idx += 1
        # keep a second GK and a sensible mix on the bench
        players.append(_make_player(f"{name} #{fill_idx}", pos, level * 0.95))

    # ---- Team attributes (base from level, then per-style tuning) ----
    base = {k: 100 * level for k in ws.TEAM_ATTRIBUTES}
    # Style flavour: emphasise the attributes the tactic leans on
    flavour = {
        "possession": {"possession": 8, "build_up": 8, "creativity": 6, "tempo": -4},
        "high_press": {"pressing": 8, "defensive_line": 5, "tempo": 4, "transition_defense": 4},
        "gegenpress": {"pressing": 10, "transition_attack": 8, "tempo": 7, "transition_defense": 5},
        "low_block": {"defense": 6, "counterattack": 5, "composure": 3, "defensive_line": -6},
        "mid_block": {"defense": 4, "possession": 3},
        "direct": {"tempo": 7, "transition_attack": 6, "build_up": -4},
        "counterattack": {"counterattack": 8, "transition_attack": 7, "tempo": 5, "possession": -5},
        "wing_play": {"width": 7, "crossing": 7, "tempo": 3},
        "overlapping": {"width": 5, "creativity": 5, "transition_attack": 4},
        "cross_heavy": {"crossing": 9, "width": 7, "heading": 5, "creativity": -4},
        "vertical": {"tempo": 6, "transition_attack": 7, "creativity": 4, "possession": -4},
    }
    for k, v in flavour.get(style, {}).items():
        base[k] = ws.clamp(base[k] + v, 0, 100)
    # player-level adjustments: stronger/weaker squad reflects club strength
    if level >= 0.9:
        base = {k: ws.clamp(v + 2, 0, 100) for k, v in base.items()}
    elif level <= 0.55:
        base = {k: ws.clamp(v - 2, 0, 100) for k, v in base.items()}
    # explicit overrides win
    for k, v in attrs_override.items():
        base[k] = float(v)

    return ws.make_team(name, base, style, players, manager=manager)


# ============================================================================
#  THE 50 TEAM ROSTER
# ============================================================================
#  (name, style, level, manager, stars)
#  Star tuple: (name, position, level, {overrides})
# ----------------------------------------------------------------------------

ROSTER: List[dict] = [

    # -------- European super-elite (level 0.90+) --------
    dict(name="Man City", style="possession", level=0.92, manager="tactician",
         stars=[("Haaland", "ST", .93, {"finishing": 94, "positioning": 92}),
                ("De Bruyne", "AM", .92, {"vision": 94, "passing": 92}),
                ("Rodri", "DM", .93, {"passing": 92, "defensive_awareness": 90}),
                ("Foden", "W", .89, {"dribbling": 91, "composure": 88}),
                ("Ederson", "GK", .90, {"distribution": 93, "sweeping": 91})]),
    dict(name="Real Madrid", style="counterattack", level=0.91, manager="tactician",
         stars=[("Bellingham", "AM", .91, {"positioning": 92, "finishing": 88}),
                ("Vinicius Jr", "W", .91, {"sprint_speed": 94, "dribbling": 92}),
                ("Rodrygo", "W", .87, {"composure": 89, "dribbling": 88}),
                ("Valverde", "CM", .89, {"stamina": 93, "shot_power": 90}),
                ("Courtois", "GK", .91, {"reflexes": 92, "positioning": 90})]),
    dict(name="Liverpool", style="gegenpress", level=0.90, manager="aggressive",
         stars=[("Salah", "W", .91, {"finishing": 91, "sprint_speed": 90}),
                ("Van Dijk", "CB", .90, {"heading": 92, "strength": 92}),
                ("Mac Allister", "CM", .87, {"passing": 89, "vision": 88}),
                ("Alisson", "GK", .90, {"reflexes": 91, "one_on_ones": 90})]),
    dict(name="Bayern Munich", style="high_press", level=0.90, manager="aggressive",
         stars=[("Kane", "ST", .91, {"finishing": 93, "positioning": 90}),
                ("Musiala", "AM", .89, {"dribbling": 92, "creativity": 91}),
                ("Kimmich", "DM", .88, {"passing": 91, "vision": 89}),
                ("Neuer", "GK", .88, {"sweeping": 93, "positioning": 89})]),
    dict(name="Arsenal", style="possession", level=0.89, manager="tactician",
         stars=[("Saka", "W", .89, {"finishing": 88, "crossing": 90}),
                ("Odegaard", "AM", .88, {"vision": 91, "passing": 90}),
                ("Saliba", "CB", .88, {"tackling": 89, "defensive_awareness": 90}),
                ("Rice", "CM", .88, {"stamina": 92, "tackling": 90})]),
    dict(name="Paris SG", style="high_press", level=0.90, manager="aggressive",
         stars=[("Mbappe", "ST", .93, {"sprint_speed": 96, "finishing": 92}),
                ("Dembélé", "W", .88, {"dribbling": 91, "acceleration": 92}),
                ("Vitinha", "CM", .86, {"passing": 88, "vision": 88}),
                ("Donnarumma", "GK", .88, {"reflexes": 91, "handling": 89})]),
    dict(name="Inter Milan", style="mid_block", level=0.88, manager="conservative",
         stars=[("Lautaro", "ST", .89, {"positioning": 90, "composure": 89}),
                ("Barella", "CM", .88, {"stamina": 92, "passing": 88}),
                ("Bastoni", "CB", .87, {"passing": 88, "defensive_awareness": 88}),
                ("Sommer", "GK", .86, {"positioning": 89, "handling": 88})]),
    dict(name="Barcelona", style="possession", level=0.90, manager="tactician",
         stars=[("Lewandowski", "ST", .90, {"finishing": 92, "positioning": 92}),
                ("Pedri", "CM", .88, {"vision": 91, "passing": 90, "composure": 90}),
                ("Gavi", "CM", .86, {"work_rate": 91, "passing": 87}),
                ("ter Stegen", "GK", .89, {"distribution": 92, "reflexes": 89})]),
    dict(name="Manchester United", style="counterattack", level=0.86, manager="balanced",
         stars=[("Bruno", "AM", .88, {"vision": 91, "shooting": 88}),
                ("Rashford", "W", .85, {"sprint_speed": 92, "finishing": 85}),
                ("Mainoo", "CM", .85, {"passing": 86, "composure": 87}),
                ("Onana", "GK", .85, {"reflexes": 87, "distribution": 88})]),
    dict(name="Chelsea", style="vertical", level=0.87, manager="tactician",
         stars=[("Palmer", "AM", .88, {"vision": 90, "finishing": 87}),
                ("Jackson", "ST", .84, {"sprint_speed": 90, "finishing": 84}),
                ("Caicedo", "DM", .86, {"tackling": 90, "stamina": 89}),
                ("Sanchez", "GK", .84, {"reflexes": 86, "positioning": 85})]),

    # -------- Top European sides (0.83 - 0.87) --------
    dict(name="Juventus", style="mid_block", level=0.85, manager="conservative",
         stars=[("Vlahovic", "ST", .86, {"finishing": 89, "shot_power": 90}),
                ("Locatelli", "DM", .84, {"passing": 86, "defensive_awareness": 87}),
                ("Bremer", "CB", .86, {"tackling": 90, "strength": 90}),
                ("Di Gregorio", "GK", .85, {"positioning": 87, "reflexes": 85})]),
    dict(name="Atletico Madrid", style="low_block", level=0.87, manager="conservative",
         stars=[("Griezmann", "AM", .87, {"vision": 89, "finishing": 87}),
                ("Alvarez", "ST", .86, {"positioning": 88, "composure": 87}),
                ("Gimenez", "CB", .86, {"tackling": 90, "strength": 89}),
                ("Oblak", "GK", .88, {"positioning": 92, "reflexes": 88})]),
    dict(name="Borussia Dortmund", style="gegenpress", level=0.84, manager="aggressive",
         stars=[("Guirassy", "ST", .85, {"finishing": 88, "shot_power": 89}),
                ("Brandt", "AM", .84, {"vision": 87, "passing": 86}),
                ("Schlotterbeck", "CB", .85, {"passing": 87, "tackling": 86}),
                ("Kobel", "GK", .85, {"reflexes": 88, "one_on_ones": 87})]),
    dict(name="Napoli", style="counterattack", level=0.85, manager="aggressive",
         stars=[("Kvaratskhelia", "W", .87, {"dribbling": 90, "composure": 87}),
                ("Lukaku", "ST", .85, {"strength": 92, "finishing": 86}),
                ("Lobotka", "DM", .85, {"passing": 87, "ball_control": 88}),
                ("Meret", "GK", .83, {"positioning": 85, "reflexes": 84})]),
    dict(name="AC Milan", style="wing_play", level=0.85, manager="tactician",
         stars=[("Leao", "W", .87, {"sprint_speed": 93, "dribbling": 90}),
                ("Pulisic", "W", .85, {"crossing": 87, "finishing": 85}),
                ("Reijnders", "CM", .85, {"passing": 87, "vision": 87}),
                ("Maignan", "GK", .88, {"reflexes": 91, "one_on_ones": 90})]),
    dict(name="Tottenham", style="high_press", level=0.85, manager="aggressive",
         stars=[("Son", "W", .87, {"finishing": 89, "sprint_speed": 91}),
                ("Maddison", "AM", .85, {"vision": 89, "passing": 88}),
                ("Romero", "CB", .84, {"tackling": 88, "defensive_awareness": 86}),
                ("Vicario", "GK", .85, {"reflexes": 87, "distribution": 86})]),
    dict(name="Aston Villa", style="direct", level=0.85, manager="tactician",
         stars=[("Watkins", "ST", .86, {"sprint_speed": 91, "positioning": 87}),
                ("McGinn", "CM", .84, {"work_rate": 90, "passing": 85}),
                ("Luiz", "CM", .84, {"passing": 86, "vision": 86}),
                ("Martinez", "GK", .86, {"reflexes": 90, "one_on_ones": 90})]),
    dict(name="Newcastle", style="gegenpress", level=0.84, manager="aggressive",
         stars=[("Isak", "ST", .87, {"finishing": 89, "sprint_speed": 91}),
                ("Gordon", "W", .85, {"dribbling": 88, "crossing": 86}),
                ("Guimaraes", "CM", .86, {"passing": 87, "stamina": 90}),
                ("Pope", "GK", .83, {"positioning": 85, "handling": 86})]),
    dict(name="Bayer Leverkusen", style="possession", level=0.86, manager="tactician",
         stars=[("Wirtz", "AM", .88, {"dribbling": 92, "vision": 91}),
                ("Schick", "ST", .85, {"finishing": 88, "positioning": 87}),
                ("Xhaka", "CM", .85, {"passing": 88, "vision": 87}),
                ("Hradecky", "GK", .83, {"reflexes": 85, "distribution": 84})]),
    dict(name="Sevilla", style="counterattack", level=0.80, manager="conservative",
         stars=[("Lukebakio", "W", .81, {"sprint_speed": 88, "crossing": 84}),
                ("Juanlu", "CM", .80, {"stamina": 87, "passing": 83}),
                ("Nastasic", "CB", .80, {"tackling": 84, "heading": 84}),
                ("Nyland", "GK", .79, {"reflexes": 81, "positioning": 81})]),

    # -------- Strong European / South-American sides (0.75 - 0.84) --------
    dict(name="Roma", style="mid_block", level=0.82, manager="conservative",
         stars=[("Dybala", "AM", .85, {"vision": 89, "finishing": 87}),
                ("Pellegrini", "CM", .83, {"passing": 86, "vision": 86}),
                ("Mancini", "CB", .83, {"tackling": 86, "strength": 87}),
                ("Svilar", "GK", .83, {"reflexes": 85, "one_on_ones": 85})]),
    dict(name="Benfica", style="possession", level=0.81, manager="tactician",
         stars=[("Akturkoglu", "W", .82, {"dribbling": 86, "crossing": 84}),
                ("Kokcu", "CM", .82, {"passing": 86, "vision": 85}),
                ("Antonio Silva", "CB", .82, {"tackling": 85, "heading": 85}),
                ("Trubin", "GK", .83, {"reflexes": 85, "positioning": 84})]),
    dict(name="Porto", style="gegenpress", level=0.80, manager="aggressive",
         stars=[("Pepê", "W", .81, {"sprint_speed": 89, "dribbling": 86}),
                ("Galeno", "W", .82, {"crossing": 86, "dribbling": 85}),
                ("Varela", "DM", .80, {"tackling": 85, "stamina": 87}),
                ("Diogo Costa", "GK", .83, {"reflexes": 87, "distribution": 86})]),
    dict(name="Flamengo", style="wing_play", level=0.83, manager="aggressive",
         stars=[("Pedro", "ST", .84, {"positioning": 87, "finishing": 87}),
                ("Arrascaeta", "AM", .83, {"vision": 87, "passing": 85}),
                ("Gerson", "DM", .82, {"passing": 85, "dribbling": 85}),
                ("Rossi", "GK", .82, {"reflexes": 84, "one_on_ones": 84})]),
    dict(name="Palmeiras", style="mid_block", level=0.82, manager="tactician",
         stars=[("Endrick", "ST", .84, {"sprint_speed": 91, "finishing": 86}),
                ("Raphael Veiga", "AM", .83, {"vision": 86, "shot_power": 85}),
                ("Zé Rafael", "DM", .81, {"tackling": 84, "stamina": 86}),
                ("Weverton", "GK", .81, {"positioning": 83, "handling": 83})]),
    dict(name="River Plate", style="possession", level=0.80, manager="tactician",
         stars=[("Borja", "ST", .82, {"finishing": 85, "strong": 87}),
                ("Aliendro", "CM", .80, {"work_rate": 86, "passing": 82}),
                ("González Pírez", "CB", .80, {"tackling": 83, "heading": 83}),
                ("Armani", "GK", .80, {"positioning": 82, "reflexes": 82})]),
    dict(name="Boca Juniors", style="low_block", level=0.79, manager="conservative",
         stars=[("Cavani", "ST", .82, {"positioning": 86, "composure": 84}),
                ("Zenón", "W", .81, {"dribbling": 85, "crossing": 83}),
                ("Rolon", "CM", .79, {"stamina": 85, "tackling": 83}),
                ("Romero", "GK", .82, {"reflexes": 84, "positioning": 83})]),

    # -------- Mid / upper European, Gulf giants (0.73 - 0.79) --------
    dict(name="Galatasaray", style="counterattack", level=0.79, manager="aggressive",
         stars=[("Icardi", "ST", .83, {"finishing": 87, "positioning": 86}),
                ("Mertens", "AM", .82, {"vision": 86, "passing": 84}),
                ("Torreira", "DM", .81, {"tackling": 86, "stamina": 88}),
                ("Muslera", "GK", .79, {"reflexes": 81, "one_on_ones": 82})]),
    dict(name="Fenerbahce", style="vertical", level=0.78, manager="aggressive",
         stars=[("Dzeko", "ST", .81, {"positioning": 84, "finishing": 84}),
                ("Fred", "CM", .80, {"stamina": 87, "passing": 82}),
                ("Söyüncü", "CB", .80, {"tackling": 84, "heading": 84}),
                ("Livakovic", "GK", .80, {"reflexes": 84, "positioning": 81})]),
    dict(name="Celtic", style="high_press", level=0.76, manager="aggressive",
         stars=[("Maeda", "W", .77, {"sprint_speed": 90, "work_rate": 88}),
                ("Furuhashi", "ST", .77, {"positioning": 82, "composure": 81}),
                ("McGregor", "CM", .79, {"passing": 83, "vision": 82}),
                ("Schmeichel", "GK", .79, {"reflexes": 82, "positioning": 80})]),
    dict(name="Rangers", style="direct", level=0.75, manager="balanced",
         stars=[("Dessers", "ST", .76, {"finishing": 81, "shot_power": 82}),
                ("Lawrence", "AM", .76, {"shot_power": 85, "vision": 82}),
                ("Souttar", "CB", .75, {"heading": 82, "tackling": 81}),
                ("Butland", "GK", .77, {"reflexes": 81, "positioning": 80})]),
    dict(name="Al Hilal", style="possession", level=0.79, manager="tactician",
         stars=[("Mitrovic", "ST", .81, {"heading": 87, "finishing": 84}),
                ("S. Aldawsari", "W", .79, {"dribbling": 84, "crossing": 83}),
                ("Rúben Neves", "DM", .81, {"passing": 87, "vision": 85}),
                ("Bono", "GK", .81, {"reflexes": 84, "distribution": 84})]),
    dict(name="Al Nassr", style="counterattack", level=0.79, manager="aggressive",
         stars=[("Ronaldo", "ST", .83, {"finishing": 91, "positioning": 90}),
                ("Talisca", "AM", .79, {"shot_power": 88, "finishing": 82}),
                ("Brozovic", "DM", .80, {"passing": 84, "vision": 83}),
                ("Bento", "GK", .80, {"reflexes": 83, "positioning": 81})]),
    dict(name="Ajax", style="possession", level=0.78, manager="tactician",
         stars=[("Brobbey", "ST", .78, {"strength": 88, "positioning": 82}),
                ("Bergwijn", "W", .79, {"dribbling": 85, "crossing": 84}),
                ("Tahirovic", "CM", .77, {"passing": 82, "vision": 82}),
                ("Pasveer", "GK", .77, {"reflexes": 79, "positioning": 80})]),
    dict(name="PSV Eindhoven", style="gegenpress", level=0.78, manager="aggressive",
         stars=[("Luuk de Jong", "ST", .79, {"heading": 87, "positioning": 84}),
                ("S. Til", "AM", .78, {"vision": 84, "passing": 82}),
                ("Sangaré", "DM", .79, {"tackling": 86, "stamina": 87}),
                ("Benitez", "GK", .78, {"reflexes": 81, "positioning": 79})]),

    # -------- Tier: solid mid-table (0.72 - 0.76) --------
    dict(name="West Ham", style="counterattack", level=0.76, manager="balanced",
         stars=[("Bowen", "W", .79, {"crossing": 85, "finishing": 82}),
                ("Kudus", "AM", .79, {"dribbling": 86, "sprint_speed": 88}),
                ("Soucek", "CM", .77, {"heading": 86, "stamina": 89}),
                ("Areola", "GK", .76, {"reflexes": 79, "positioning": 77})]),
    dict(name="Brighton", style="possession", level=0.77, manager="tactician",
         stars=[("Joao Pedro", "ST", .79, {"composure": 84, "finishing": 82}),
                ("Mitoma", "W", .78, {"dribbling": 86, "sprint_speed": 87}),
                ("Baleba", "CM", .78, {"passing": 83, "stamina": 85}),
                ("Verbruggen", "GK", .76, {"reflexes": 79, "distribution": 80})]),
    dict(name="Crystal Palace", style="direct", level=0.75, manager="balanced",
         stars=[("Eze", "AM", .78, {"dribbling": 86, "vision": 84}),
                ("Mateta", "ST", .76, {"finishing": 81, "strength": 85}),
                ("Guehi", "CB", .77, {"tackling": 83, "sprint_speed": 85}),
                ("Henderson", "GK", .76, {"reflexes": 78, "positioning": 78})]),
    dict(name="Everton", style="low_block", level=0.74, manager="conservative",
         stars=[("Calvert-Lewin", "ST", .76, {"heading": 87, "finishing": 79}),
                ("Garner", "CM", .75, {"passing": 80, "stamina": 84}),
                ("Tarkowski", "CB", .76, {"heading": 86, "tackling": 84}),
                ("Pickford", "GK", .78, {"reflexes": 82, "one_on_ones": 81})]),
    dict(name="Wolves", style="counterattack", level=0.73, manager="balanced",
         stars=[("Cunha", "AM", .77, {"dribbling": 84, "positioning": 82}),
                ("Ait-Nouri", "FB", .75, {"sprint_speed": 87, "crossing": 82}),
                ("Lemina", "DM", .75, {"tackling": 83, "stamina": 85}),
                ("Johnstone", "GK", .75, {"reflexes": 78, "positioning": 77})]),
    dict(name="Lazio", style="mid_block", level=0.78, manager="tactician",
         stars=[("Immobile", "ST", .80, {"positioning": 85, "finishing": 85}),
                ("Luis Alberto", "AM", .80, {"vision": 87, "passing": 86}),
                ("Rovella", "CM", .76, {"passing": 81, "stamina": 83}),
                ("Provedel", "GK", .79, {"reflexes": 81, "positioning": 82})]),
    dict(name="Atalanta", style="gegenpress", level=0.80, manager="aggressive",
         stars=[("Retegui", "ST", .79, {"finishing": 83, "positioning": 83}),
                ("De Ketelaere", "AM", .79, {"vision": 85, "passing": 83}),
                ("Ederson", "CM", .80, {"stamina": 88, "passing": 83}),
                ("Carnesecchi", "GK", .78, {"reflexes": 81, "positioning": 80})]),
    dict(name="Monaco", style="high_press", level=0.79, manager="aggressive",
         stars=[("Balogun", "ST", .79, {"sprint_speed": 90, "finishing": 81}),
                ("Minamino", "AM", .77, {"work_rate": 86, "passing": 82}),
                ("Fofana", "CM", .79, {"tackling": 85, "stamina": 87}),
                ("Kohn", "GK", .77, {"reflexes": 80, "positioning": 78})]),
    dict(name="Marseille", style="direct", level=0.78, manager="balanced",
         stars=[("Wahi", "ST", .77, {"sprint_speed": 89, "positioning": 81}),
                ("Harit", "AM", .78, {"vision": 84, "dribbling": 84}),
                ("Kondogbia", "DM", .77, {"tackling": 84, "strength": 85}),
                ("Rulli", "GK", .78, {"reflexes": 81, "one_on_ones": 80})]),
    dict(name="Sporting CP", style="possession", level=0.80, manager="tactician",
         stars=[("Gyökeres", "ST", .84, {"positioning": 87, "finishing": 87}),
                ("Trincão", "W", .80, {"dribbling": 85, "crossing": 83}),
                ("M. Fernandes", "CM", .79, {"passing": 84, "vision": 84}),
                ("Israel", "GK", .78, {"reflexes": 80, "positioning": 80})]),

    # -------- Lower tier, competitive sides (0.70 - 0.74) --------
    dict(name="Bournemouth", style="high_press", level=0.74, manager="aggressive",
         stars=[("Semenyo", "W", .75, {"sprint_speed": 89, "dribbling": 84}),
                ("Kluivert", "AM", .74, {"shooting": 83, "vision": 80}),
                ("Cook", "DM", .74, {"stamina": 84, "passing": 80}),
                ("Kepa", "GK", .75, {"reflexes": 78, "distribution": 79})]),
    dict(name="Fulham", style="mid_block", level=0.75, manager="balanced",
         stars=[("Jimenez", "ST", .75, {"positioning": 81, "heading": 84}),
                ("Iwobi", "AM", .75, {"dribbling": 82, "passing": 80}),
                ("Andreas Pereira", "CM", .76, {"vision": 83, "passing": 82}),
                ("Leno", "GK", .77, {"reflexes": 80, "positioning": 81})]),
    dict(name="Lyon", style="possession", level=0.75, manager="tactician",
         stars=[("Lacazette", "ST", .77, {"positioning": 83, "finishing": 82}),
                ("Cherki", "AM", .77, {"dribbling": 87, "vision": 85}),
                ("Caqueret", "CM", .75, {"passing": 81, "stamina": 83}),
                ("Perri", "GK", .74, {"reflexes": 77, "positioning": 76})]),
    dict(name="Eintracht Frankfurt", style="counterattack", level=0.76, manager="aggressive",
         stars=[("Marmoush", "ST", .78, {"sprint_speed": 90, "finishing": 82}),
                ("Götze", "AM", .77, {"vision": 84, "passing": 83}),
                ("Larsson", "CM", .75, {"stamina": 84, "passing": 80}),
                ("Trapp", "GK", .76, {"reflexes": 79, "positioning": 78})]),
    dict(name="RB Leipzig", style="gegenpress", level=0.83, manager="aggressive",
         stars=[("Openda", "ST", .84, {"sprint_speed": 92, "finishing": 86}),
                ("Simons", "AM", .84, {"vision": 87, "dribbling": 86}),
                ("Havertz", "AM", .85, {"positioning": 86, "finishing": 84}),
                ("Gulacsi", "GK", .80, {"reflexes": 83, "positioning": 82})]),
    dict(name="Lille", style="mid_block", level=0.77, manager="tactician",
         stars=[("David", "ST", .79, {"positioning": 84, "finishing": 83}),
                ("Gomes", "AM", .76, {"vision": 82, "passing": 81}),
                ("Andre", "DM", .75, {"tackling": 82, "stamina": 84}),
                ("Chevalier", "GK", .77, {"reflexes": 80, "positioning": 79})]),
]

# Remove any duplicate club names introduced above (Milan appears twice).
_seen: Dict[str, dict] = {}
for _spec in ROSTER:
    _seen[_spec["name"].lower()] = _spec
ROSTER = list(_seen.values())

# ============================================================================
#  CONVENIENCE API
# ============================================================================

_ALIASES = {
    "manchester city": "Man City",
    "real": "Real Madrid",
    "bayern": "Bayern Munich",
    "barca": "Barcelona",
    "barcelona": "Barcelona",
    "psg": "Paris SG",
    "man utd": "Manchester United",
    "united": "Manchester United",
    "manchester united": "Manchester United",
    "liverpool": "Liverpool",
    "arsenal": "Arsenal",
    "atletico": "Atletico Madrid",
    "dortmund": "Borussia Dortmund",
    "inter": "Inter Milan",
    "milan": "AC Milan",
    "ajax": "Ajax",
}
_CACHE: Dict[str, Team] = {}


def list_teams() -> None:
    """Print the full 50-team roster grouped by strength tier."""
    tiers = [
        ("SUPER-ELITE (0.88+)", lambda l: l >= 0.88),
        ("TOP (0.83-0.87)", lambda l: 0.83 <= l < 0.88),
        ("STRONG (0.75-0.82)", lambda l: 0.75 <= l < 0.83),
        ("MID-TABLE (0.72-0.74)", lambda l: 0.72 <= l < 0.75),
        ("COMPETITIVE (0.70-0.71)", lambda l: 0.70 <= l < 0.72),
    ]
    print(f"{'='*66}\n50-CLUB ROSTER ({len(ROSTER)} teams)\n{'='*66}")
    for title, fn in tiers:
        rows = [s for s in ROSTER if fn(s["level"])]
        if not rows:
            continue
        print(f"\n{title}")
        for s in sorted(rows, key=lambda r: -r["level"]):
            flags = ", ".join(p[0] for p in s.get("stars", [])[:3])
            print(f"  {s['name']:<22} {s['style']:<15} {s['level']:.2f}  | {flags}")


def team(name: str) -> Team:
    """Return a Team object by club name (case-insensitive, with aliases)."""
    key = name.strip().lower()
    resolved = _ALIASES.get(key, name)
    if resolved in _CACHE:
        return _CACHE[resolved]
    spec = None
    for s in ROSTER:
        if s["name"].lower() == resolved.lower():
            spec = s
            break
    if spec is None:
        raise KeyError(
            f"Unknown team '{name}'. See wst.list_teams() for the 50 available clubs."
        )
    t = team_from_spec(spec)
    _CACHE[resolved] = t
    return t


def team_names() -> List[str]:
    """Return the sorted list of available club names."""
    return sorted(s["name"] for s in ROSTER)


def match(home_name: str, away_name: str, minutes: int = 90,
          referee_strictness: float = 0.5, seed: Optional[int] = None):
    """Play a single match between two clubs and print a summary."""
    if seed is not None:
        ws.set_seed(seed)
    home = team(home_name)
    away = team(away_name)
    m = ws.Match(home, away, referee_strictness=referee_strictness, minutes=minutes)
    state = m.simulate()
    s = ws.summarize(state)

    print(f"\n{home.name} {s['score'][0]} - {s['score'][1]} {away.name}")
    print("-" * 48)
    print(f"xG:        {s['xg'][0]:.2f} | {s['xg'][1]:.2f}")
    print(f"Shots:     {s['shots'][0]:>2} | {s['shots'][1]:>2}")
    print(f"On target: {s['on_target'][0]:>2} | {s['on_target'][1]:>2}")
    print(f"Possession:{s['possession'][0]:>4.1f}% | {s['possession'][1]:>4.1f}%")
    print(f"Fouls:     {s['fouls'][0]:>2} | {s['fouls'][1]:>2}")
    print(f"Corners:   {s['corners'][0]:>2} | {s['corners'][1]:>2}")

    print("\nGOAL CAUSAL CHAINS:")
    for ev in state.events:
        text = " | ".join(ev["chain"])
        if "GOAL" in text:
            print(f"  [{ev['minute']}'] {text}")
    return state


if __name__ == "__main__":
    list_teams()
    print("\n\nExample: Liverpool vs Man City\n" + "=" * 48)
    match("Liverpool", "Man City", seed=7)
