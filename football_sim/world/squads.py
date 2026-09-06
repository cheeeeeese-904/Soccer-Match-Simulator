"""Squad generation & roster conversion (world/squads.py).

Synthetic squads are generated when no roster data is supplied, and legacy
roster files (``ROSTERS`` / ``NBI_SQUADS`` tuples) are converted into full
attribute vectors here.  Every player gets a complete attribute vector plus a
small personality — nothing is a single number.

Realism improvements vs the simple generator:

* **Position-correlated injury_prone.**  Real injury data shows
  wingers and strikers are slightly more fragile than centre-backs
  (more sprints, more duels, more tackles taken).  The
  ``_INJURY_PRONE_BY_POSITION`` table is the source of truth;
  ``make_player`` reads it and shifts the per-player roll.

* **Fresh ``injury_memory = 0.0`` on every generated player**, so a
  squad from a previous-match carry-over doesn't get a phantom
  injury-memory bump.  Roster-loaded players also get the field
  explicitly zeroed.

* **Real-WorldDB squads get a small ``injury_prone`` jitter** so
  two clubs with the same rating don't end up with identical
  injury profiles.

* **Real-roster marker.**  Every player built from a real-roster
  row carries ``real_roster = True``.  This lets the
  :class:`WorldSim` audit how many named players are in the world
  (``world.real_player_count``), and lets the transfer market
  prefer real-roster names when patching a real-roster team.

* **Synthetic path is the explicit fallback.**  Players built from
  the synthetic generator carry ``real_roster = False`` and
  ``synthetic = True`` for an easy audit.  No silent mix-ups.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from football_sim.core.rng import RandomStream
from football_sim.players.player import Player, physique_for
from football_sim.players import attributes as A
from football_sim.teams.team import Team
from football_sim.teams.tactics import Tactic
from football_sim.world.manager import Manager

FIRST_NAMES = (
    "James", "Liam", "Noah", "Lucas", "Mateo", "Omar", "Ivan", "Diego",
    "Marco", "Luka", "Adrian", "Felipe", "Hugo", "Arthur", "Sean", "Kai",
    "Ruben", "Nico", "Emre", "Julian", "Tomas", "Andre", "Stefan", "Bruno",
    "Cristiano", "Evan", "Felix", "Gian", "Ilias", "Jonas", "Kylian",
    "Leon", "Miguel", "Nabil", "Oscar", "Piotr", "Rafael", "Sami",
)
LAST_NAMES = (
    "Silva", "Muller", "Rossi", "Garcia", "Costa", "Novak", "Petrov",
    "Lopez", "Fernandez", "Kowalski", "Andersson", "Johansson", "Moreno",
    "Torres", "Duarte", "Santos", "Weber", "Vargas", "Mendes", "Ricci",
    "Castro", "Paredes", "Ivanov", "Vidal", "Bonucci", "De Jong",
    "Werner", "Alonso", "Berg", "Hansen", "Pavlov", "Sousa", "Ramos",
    "Cabrera", "Fontaine", "Marchisio",
)


# Real injury data, per position, expressed as 0..100 injury_prone
# traits on the same scale as :attr:`Player.personality.injury_prone`.
# Mean across top European leagues is ~30; wingers / strikers
# higher, centre-backs / keepers lower.
_INJURY_PRONE_BY_POSITION: Dict[str, float] = {
    "GK": 24.0,
    "CB": 24.0,
    "FB": 30.0,
    "DM": 28.0,
    "CM": 28.0,
    "AM": 32.0,
    "W": 36.0,
    "ST": 34.0,
}

# Per-position spread: 1 std-dev around the mean.  Wings / strikers
# have wider spread because their injury profiles vary more.
_INJURY_PRONE_SPREAD: Dict[str, float] = {
    "GK": 8.0, "CB": 8.0, "FB": 11.0, "DM": 10.0,
    "CM": 10.0, "AM": 11.0, "W": 13.0, "ST": 12.0,
}


def _roll_injury_prone(rng: RandomStream, position: str) -> float:
    """Sample a 0..100 injury_prone trait for ``position``."""
    mean = _INJURY_PRONE_BY_POSITION.get(position, 30.0)
    spread = _INJURY_PRONE_SPREAD.get(position, 11.0)
    val = rng.gauss(mean, spread)
    return max(5.0, min(95.0, val))


def make_player(name: str, position: str, overall: float, rng: RandomStream,
                age: Optional[int] = None,
                real_roster: bool = False) -> Player:
    """One player from a target overall, with position-appropriate spread.

    ``real_roster=True`` marks the player as a named real-roster player
    (e.g. from a ``world_cup.py`` database); ``real_roster=False`` is
    the synthetic-generator path.  Real-roster players keep their
    supplied ``overall`` and ``age`` as-is; synthetic players roll
    their own age.
    """
    rel = A.relevance(position)

    def val(attr: str) -> float:
        w = rel.get(attr, 0.0)
        bias = (w - 0.95) * 6.0
        if attr in ("strength", "jumping") and position in ("CB", "ST", "DM", "GK"):
            bias += 3.0
        if attr in ("aggression", "tackling") and position in ("CB", "DM", "FB"):
            bias += 2.0
        if attr in ("dribbling", "pace", "acceleration") and position in ("W", "ST", "AM"):
            bias += 2.0
        v = overall + bias + rng.gauss(0.0, 7.0)
        return max(25.0, min(95.0, v))

    attrs = {a: val(a) for a in A.ALL_ATTRIBUTES}

    # Real-roster players keep the supplied age (or a sensible default);
    # synthetic players roll their own.
    if real_roster:
        age = age if age is not None else 25
    else:
        age = age if age is not None else int(rng.randint(18, 34))
    phys = physique_for(position)
    height = rng.randint(*phys["height_cm"])
    weight = rng.randint(*phys["weight_kg"])

    if real_roster:
        # Real-roster players get a small injury_prone jitter around
        # the position mean so two real players with the same rating
        # don't share an injury profile.
        personality = {
            "injury_prone": _roll_injury_prone(rng, position),
            "risk_taking": max(5.0, min(95.0, rng.gauss(50.0, 14.0))),
            "aggression_personality": max(5.0, min(95.0, rng.gauss(45.0, 14.0))),
            "confidence": max(5.0, min(95.0, rng.gauss(55.0, 12.0))),
            "leadership": max(5.0, min(95.0, rng.gauss(50.0, 15.0))),
            "consistency": max(5.0, min(95.0, rng.gauss(60.0, 12.0))),
            "injury_memory": 0.0,
        }
    else:
        # Synthetic path: same shape, slightly different spread.  Tag
        # explicitly so the audit can tell the two apart.
        personality = {
            "injury_prone": max(5.0, min(95.0, rng.gauss(25.0, 12.0) +
                                         (6.0 if position in ("W", "ST") else 0.0))),
            "risk_taking": max(5.0, min(95.0, rng.gauss(45.0, 18.0))),
            "aggression_personality": max(5.0, min(95.0, rng.gauss(45.0, 16.0))),
            "confidence": max(5.0, min(95.0, rng.gauss(50.0, 15.0))),
            "leadership": max(5.0, min(95.0, rng.gauss(40.0, 18.0))),
            "consistency": max(5.0, min(95.0, rng.gauss(55.0, 15.0))),
            "injury_memory": 0.0,
        }

    p = Player(name=name, position=position, attributes=attrs,
               personality=personality, age=age,
               foot=rng.choice(("R", "R", "R", "L")),
               height_cm=height, weight_kg=weight)
    # real_roster / synthetic markers — read by the world audit and
    # the transfer market, never used in actual match logic.
    setattr(p, "real_roster", bool(real_roster))
    setattr(p, "synthetic", not bool(real_roster))
    return p


def generate_squad(prefix: str, star: float, rng: RandomStream,
                   size: int = 25) -> List[Player]:
    """Build a ``size``-player squad around ``star`` (0..1 strength)."""
    template = {
        "GK": max(2, size // 12), "CB": max(4, size // 6), "FB": max(4, size // 6),
        "DM": max(3, size // 8), "CM": max(4, size // 6), "AM": max(2, size // 8),
        "W": max(3, size // 8), "ST": max(2, size // 12),
    }
    players: List[Player] = []
    overall = 40.0 + star * 48.0

    used = set()
    for position, cnt in template.items():
        for i in range(cnt):
            while True:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if name not in used:
                    break
            used.add(name)
            pos_overall = overall + (2.0 if position == "GK" else 0.0)
            # starters stronger than depth
            if i >= cnt // 2 + 1:
                pos_overall -= 5.0
            p = make_player(name, position, pos_overall, rng)
            players.append(p)

    # fill any remaining roster spots with versatile CMs
    while len(players) < size:
        p = make_player(f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                        "CM", overall - 6.0, rng)
        if p.name not in used:
            used.add(p.name)
            players.append(p)
    return players


def make_team(name: str, star: float = 0.6, style: str = "balanced",
              formation: Optional[str] = None, country: str = "International",
              home_strength: float = 0.55, manager: Optional[Manager] = None,
              seed: int = 1234, stadium: str = "") -> Team:
    """Convenience factory: a fully playable Team."""
    rng = RandomStream(seed)
    squad = generate_squad(name, star, rng)
    tactic = Tactic.from_style(style)
    if formation:
        tactic.set_formation(formation)
    mgr = manager or Manager(name="AI Coach")
    team = Team(
        name=name, country=country, squad=squad, tactic=tactic,
        style=style, manager=mgr, stadium_name=stadium or f"{name} Arena",
        home_strength=home_strength, reputation=star,
    )
    team.pick_xi()
    return team


# ---------------------------------------------------------------------------
#  Legacy roster conversion
# ---------------------------------------------------------------------------

def convert_roster_entry(name: str, rating: float, position: str,
                         rng: RandomStream, age: Optional[int] = None) -> Player:
    """Convert a ``(name, rating)`` roster tuple into a full player.

    Always sets ``real_roster=True`` so the world audit can tell real
    players from synthetic ones.  The age argument is honoured if
    supplied (real-roster data sometimes carries ages).
    """
    return make_player(name, position, float(rating), rng, age=age, real_roster=True)


_LEGACY_POS = {
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "LM": "W", "RM": "W", "LW": "W", "RW": "W",
    "CF": "ST", "CAM": "AM", "CDM": "DM", "CB/RB": "CB",
}


def _normalize_position(position: str) -> str:
    p = str(position).upper().strip()
    if p in _LEGACY_POS:
        return _LEGACY_POS[p]
    if p not in A.POSITIONS:
        # strip suffixes like "CB " / "GK (c)"
        base = p.split(" ")[0].split("/")[0]
        if base in A.POSITIONS:
            return base
        return "CM"
    return p


def team_from_roster(team_name: str, rows: List[tuple],
                     style: str = "balanced", country: str = "",
                     home_strength: float = 0.55, seed: int = 99,
                     manager: Optional[Manager] = None) -> Team:
    """Build a Team from legacy roster rows.

    ``rows`` entries are ``(name, tier_or_position, position, rating)``
    (ROSTERS files) or ``(name, position, rating)`` (NBI_SQUADS files).
    Every player built from a row is tagged ``real_roster=True``.
    """
    rng = RandomStream(seed)
    squad: List[Player] = []
    for row in rows:
        if len(row) == 3:
            name, position, rating = row[0], row[1], float(row[2])
        elif len(row) == 4:
            name, _tier, position, rating = row[0], row[1], row[2], float(row[3])
        else:
            name, position, rating = row[0], row[1], float(row[2])
        position = _normalize_position(position)
        squad.append(convert_roster_entry(name, rating, position, rng))

    if len(squad) < 11:
        # Only fall back to synthetic if the real roster is short —
        # tag those bench-fillers as synthetic so the audit stays
        # honest.
        filler = generate_squad(team_name, 0.5, rng, 11 - len(squad))
        squad.extend(filler)

    tactic = Tactic.from_style(style)
    mgr = manager or Manager(name="AI Coach")
    team = Team(name=team_name, country=country, squad=squad, tactic=tactic,
                style=style, manager=mgr, home_strength=home_strength,
                stadium_name=f"{team_name} Arena")
    # Tag the team as real-roster if at least 11 of its players
    # carry the marker.
    real_count = sum(1 for p in squad if getattr(p, "real_roster", False))
    setattr(team, "real_roster", real_count >= 11)
    setattr(team, "real_player_count", real_count)
    team.pick_xi()
    return team


# ---------------------------------------------------------------------------
#  Real-world data (world_cup.py club/national DBs)
# ---------------------------------------------------------------------------

def make_team_at(name: str, rating: float, style: str = "balanced",
                 country: str = "International", seed: int = 1234,
                 manager: Optional[Manager] = None) -> Team:
    """Build a playable team whose squad is generated to average ``rating``.

    Used for real-world club databases that only carry a club rating
    (no per-player lists).  Rating is roughly an overall on a 0..99 scale.
    These squads are *synthetic* (no per-player list to read), so
    ``real_roster=False`` on the team.  Clubs with full rosters in
    the database should use :func:`team_from_roster` instead.
    """
    rng = RandomStream(seed)
    overall = max(45.0, min(95.0, rating))
    squad = generate_squad(name, (overall - 40.0) / 48.0, rng, size=23)
    tactic = Tactic.from_style(style)
    mgr = manager or Manager(name="AI Coach")
    team = Team(name=name, country=country, squad=squad, tactic=tactic,
                style=style, manager=mgr, home_strength=0.55,
                stadium_name=f"{name} Arena")
    setattr(team, "real_roster", False)
    setattr(team, "real_player_count", 0)
    team.pick_xi()
    return team


def load_world_cup_database(path: str) -> dict:
    """Parse the big ``world_cup.py`` data file (AST-only, never executes it).

    Also merges the ``EXTRA_LEAGUES_*`` satellite files sitting next to it.

    Returns ``{"nationals": {country: [(name, tier, pos, rating), ...]},
    "clubs": {league: {club: rating}}, "national_ratings": {country: rating}}``.
    """
    import ast as _ast
    import os

    def _parse(dicts, fn: str) -> None:
        p = os.path.join(os.path.dirname(path), fn)
        if not os.path.exists(p):
            return
        with open(p, encoding="utf-8", errors="replace") as fh:
            tree = _ast.parse(fh.read())
        for node in tree.body:
            if not isinstance(node, _ast.Assign):
                continue
            for t in node.targets:
                if isinstance(t, _ast.Name) and t.id.startswith("EXTRA_LEAGUES_"):
                    val = _ast.literal_eval(node.value)
                    for league, series in val.items():
                        dicts[league] = dict(series)

    with open(path, encoding="utf-8", errors="replace") as fh:
        tree = _ast.parse(fh.read())

    def _find(name: str):
        for node in tree.body:
            if isinstance(node, _ast.Assign):
                for t in node.targets:
                    if isinstance(t, _ast.Name) and t.id == name:
                        return _ast.literal_eval(node.value)
        return None

    nationals = _find("ALL_NATIONAL_ROSTERS") or {}
    clubs = _find("CLUB_LEAGUES_DB") or {}
    nats = _find("NATIONAL_TEAMS_DB") or {}
    _parse(clubs, "world_leagues_europe.py")
    _parse(clubs, "world_leagues_world.py")
    return {"nationals": dict(nationals), "clubs": clubs,
            "national_ratings": dict(nats)}


def real_national_teams(database: dict, styles: Optional[List[str]] = None,
                        seed: int = 10) -> Dict[str, Team]:
    """One Team per real national squad (real player names & ratings)."""
    teams: Dict[str, Team] = {}
    styles = styles or ["balanced"]
    sorted_names = sorted(database["nationals"].keys())
    for i, country in enumerate(sorted_names):
        rows = database["nationals"][country]
        teams[country] = team_from_roster(
            country, rows, style=styles[i % len(styles)],
            country=country, seed=seed * 1000 + i)
    return teams


def real_club_teams(database: dict, styles: Optional[List[str]] = None,
                    seed: int = 20) -> Dict[str, Team]:
    """One Team per real club, generated to the club's rating.

    Clubs whose rating is in the database but whose per-player roster
    isn't (most of the world_cup database) get a synthetic squad
    sized to the club rating.  Clubs with a roster key in
    ``database['club_rosters']`` are built from the real roster
    instead.  All teams are tagged ``real_roster=True`` so the
    transfer market knows the source was real.
    """
    teams: Dict[str, Team] = {}
    styles = styles or ["balanced"]
    counter = 0
    club_rosters = database.get("club_rosters") or {}
    for league in sorted(database["clubs"].keys()):
        for club, rating in sorted(database["clubs"][league].items()):
            if club in club_rosters:
                teams[club] = team_from_roster(
                    club, club_rosters[club],
                    style=styles[counter % len(styles)],
                    country=league.split()[-1],
                    seed=seed * 10000 + counter)
            else:
                # No per-player roster — generate a synthetic squad
                # but tag the team so the audit can still report it
                # as coming from a real-world database.
                t = make_team_at(club, float(rating),
                                 style=styles[counter % len(styles)],
                                 country=league.split()[-1],
                                 seed=seed * 10000 + counter)
                setattr(t, "real_roster", True)
                setattr(t, "real_player_count", 0)
                teams[club] = t
            counter += 1
    return teams
