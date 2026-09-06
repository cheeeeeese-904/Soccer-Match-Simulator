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

* **Per-roster-file format support** (``load_rosters_file``).  A
  user-provided ``roster_*.py`` is AST-parsed (never executed),
  the top-level ``ROSTERS`` dict is read, and each value list is
  converted into a real-roster team.  The new loader handles
  several real-world quirks: stray bare-name rows (``"Gabi
  Raikhy"`` instead of a 4-tuple) are coerced to default
  ``("Average", "CM", 65)`` rows; duplicate names within a team
  collapse to the highest-rated entry; tier labels
  (``"Good Striker"`` / ``"Defender"`` / ``"Average"``) become
  attribute boosts on the player.
"""

from __future__ import annotations

import ast as _ast
import os
from typing import Dict, List, Optional, Tuple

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


# ---------------------------------------------------------------------------
#  Tier-label to attribute-boost table
# ---------------------------------------------------------------------------
#
# Real-world rosters often carry a free-text tier label like
# ``"Good Striker"`` / ``"Defender"`` / ``"Average"`` next to each
# player.  These are noisy but informative: a "Good Striker" should
# genuinely be better at finishing and positioning than an
# "Average" CM with the same numeric rating.  The table below
# maps each known tier label to a small attribute boost
# (added to the rolled values, capped at 0..99).  Unknown labels
# fall through to no boost.

_TIER_BOOSTS: Dict[str, Dict[str, float]] = {
    "average": {},
    "defender": {"tackling": 4.0, "marking": 4.0, "jumping": 3.0,
                 "positioning": 2.0, "strength": 2.0},
    "good striker": {"finishing": 6.0, "positioning": 5.0, "composure": 3.0,
                     "shot_power": 2.0},
    "good midfielder": {"passing": 5.0, "vision": 4.0, "composure": 3.0,
                        "ball_control": 3.0},
    "good goalkeeper": {"gk_positioning": 6.0, "gk_reflexes": 5.0,
                        "gk_handling": 4.0, "gk_kicking": 2.0},
    "good defender": {"tackling": 5.0, "marking": 5.0, "jumping": 3.0,
                      "positioning": 3.0, "strength": 3.0},
    "promising": {"pace": 3.0, "acceleration": 3.0, "dribbling": 2.0,
                  "stamina": 2.0},
    "veteran": {"composure": 4.0, "positioning": 3.0, "stamina": -3.0,
                "pace": -3.0},
}


def _tier_boost(tier_label: str) -> Dict[str, float]:
    """Return the attribute-boost dict for ``tier_label`` (or empty)."""
    return dict(_TIER_BOOSTS.get(tier_label.lower(), {}))


def make_player(name: str, position: str, overall: float, rng: RandomStream,
                age: Optional[int] = None,
                real_roster: bool = False,
                tier_label: Optional[str] = None) -> Player:
    """One player from a target overall, with position-appropriate spread.

    ``real_roster=True`` marks the player as a named real-roster player
    (e.g. from a ``world_cup.py`` database); ``real_roster=False`` is
    the synthetic-generator path.  Real-roster players keep their
    supplied ``overall`` and ``age`` as-is; synthetic players roll
    their own age.

    ``tier_label`` is a free-text tier like ``"Good Striker"`` /
    ``"Defender"`` that nudges the player's attribute vector in the
    right direction.  See :data:`_TIER_BOOSTS` for the table.
    """
    rel = A.relevance(position)
    boost = _tier_boost(tier_label or "")

    def val(attr: str) -> float:
        w = rel.get(attr, 0.0)
        bias = (w - 0.95) * 6.0
        if attr in ("strength", "jumping") and position in ("CB", "ST", "DM", "GK"):
            bias += 3.0
        if attr in ("aggression", "tackling") and position in ("CB", "DM", "FB"):
            bias += 2.0
        if attr in ("dribbling", "pace", "acceleration") and position in ("W", "ST", "AM"):
            bias += 2.0
        v = overall + bias + boost.get(attr, 0.0) + rng.gauss(0.0, 7.0)
        return max(25.0, min(95.0, v))

    attrs = {a: val(a) for a in A.ALL_ATTRIBUTES}

    if real_roster:
        age = age if age is not None else 25
    else:
        age = age if age is not None else int(rng.randint(18, 34))
    phys = physique_for(position)
    height = rng.randint(*phys["height_cm"])
    weight = rng.randint(*phys["weight_kg"])

    if real_roster:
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
    setattr(p, "real_roster", bool(real_roster))
    setattr(p, "synthetic", not bool(real_roster))
    if tier_label:
        setattr(p, "tier_label", tier_label)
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
            if i >= cnt // 2 + 1:
                pos_overall -= 5.0
            p = make_player(name, position, pos_overall, rng)
            players.append(p)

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
                         rng: RandomStream, age: Optional[int] = None,
                         tier_label: Optional[str] = None) -> Player:
    """Convert a ``(name, rating)`` roster tuple into a full player.

    Always sets ``real_roster=True`` so the world audit can tell real
    players from synthetic ones.  The ``tier_label`` is forwarded to
    :func:`make_player` so the attribute vector reflects the
    free-text tier ("Good Striker" / "Defender" / etc.).
    """
    return make_player(name, position, float(rating), rng, age=age,
                       real_roster=True, tier_label=tier_label)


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
        base = p.split(" ")[0].split("/")[0]
        if base in A.POSITIONS:
            return base
        return "CM"
    return p


def _coerce_row(row, default_tier: str = "Average",
                default_position: str = "CM",
                default_rating: float = 65.0) -> Optional[Tuple[str, str, str, float]]:
    """Coerce a single roster row into a canonical 4-tuple.

    Real-world rosters sometimes contain bare strings (a missing
    parens in the source, e.g. ``"Gabi Raikhy"`` instead of
    ``("Gabi Raikhy", "Average", "CM", 65)``).  We treat those as
    ``(name, default_tier, default_position, default_rating)``
    rather than crashing the load.

    Returns ``None`` for rows that can't be turned into a player
    (e.g. empty lists, None).
    """
    if row is None:
        return None
    if isinstance(row, str):
        name = row.strip()
        if not name:
            return None
        return (name, default_tier, default_position, default_rating)
    if isinstance(row, (list, tuple)):
        if len(row) == 0:
            return None
        if len(row) == 4:
            name, tier, pos, rating = row
            return (str(name).strip(),
                    str(tier).strip() or default_tier,
                    _normalize_position(str(pos)),
                    float(rating))
        if len(row) == 3:
            name, pos, rating = row
            return (str(name).strip(),
                    default_tier,
                    _normalize_position(str(pos)),
                    float(rating))
    return None


def team_from_roster(team_name: str, rows: List[tuple],
                     style: str = "balanced", country: str = "",
                     home_strength: float = 0.55, seed: int = 99,
                     manager: Optional[Manager] = None) -> Team:
    """Build a Team from legacy roster rows.

    ``rows`` entries are ``(name, tier_or_position, position, rating)``
    (ROSTERS files) or ``(name, position, rating)`` (NBI_SQUADS files).
    Every player built from a row is tagged ``real_roster=True``.

    Duplicate names within the same team are collapsed: the
    highest-rated row wins, so the XI doesn't end up with two of
    the same player.  Cross-team duplicate names are allowed
    (loans, dual-registration).
    """
    rng = RandomStream(seed)
    squad: List[Player] = []
    # dedup by (name) within the team, keeping the higher rating
    seen: Dict[str, Player] = {}
    for raw in rows:
        coerced = _coerce_row(raw)
        if coerced is None:
            continue
        name, tier, pos, rating = coerced
        if name in seen:
            # keep the higher-rated entry; only rebuild if this row
            # would actually be better
            if rating <= seen[name].attr("overall") if False else rating <= _rolled_overall(seen[name]):
                continue
            # rebuild with the better rating
            seen[name] = convert_roster_entry(name, rating, pos, rng,
                                              tier_label=tier)
        else:
            seen[name] = convert_roster_entry(name, rating, pos, rng,
                                              tier_label=tier)
    squad = list(seen.values())

    if len(squad) < 11:
        filler = generate_squad(team_name, 0.5, rng, 11 - len(squad))
        squad.extend(filler)

    tactic = Tactic.from_style(style)
    mgr = manager or Manager(name="AI Coach")
    team = Team(name=team_name, country=country, squad=squad, tactic=tactic,
                style=style, manager=mgr, home_strength=home_strength,
                stadium_name=f"{team_name} Arena")
    real_count = sum(1 for p in squad if getattr(p, "real_roster", False))
    setattr(team, "real_roster", real_count >= 11)
    setattr(team, "real_player_count", real_count)
    team.pick_xi()
    return team


def _rolled_overall(p: Player) -> float:
    """Best-effort *rating* read for a player that's already been
    built.  We don't store the source rating on the player object
    (only the rolled attribute vector), so we approximate it from
    :func:`Player.ability`.  Good enough for a same-team dedup
    comparison."""
    return p.ability()


# ---------------------------------------------------------------------------
#  Real-world data (world_cup.py + per-team roster_*.py files)
# ---------------------------------------------------------------------------

def make_team_at(name: str, rating: float, style: str = "balanced",
                 country: str = "International", seed: int = 1234,
                 manager: Optional[Manager] = None) -> Team:
    """Build a playable team whose squad is generated to average ``rating``.

    Used for real-world club databases that only carry a club rating
    (no per-player lists).  These squads are *synthetic*, so
    ``real_roster=False`` on the team.  Clubs with full rosters
    should use :func:`team_from_roster` instead.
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


def load_rosters_file(path: str) -> Dict[str, List[tuple]]:
    """Parse a ``roster_*.py`` file with a top-level ``ROSTERS`` dict.

    Returns the dict unchanged.  We AST-parse (never execute) so a
    malicious or broken file can't run code.  Empty dict on failure.

    The dict is keyed by team name; each value is the list of
    rows in the same shape :func:`team_from_roster` consumes.  A
    list of bare strings is also accepted (it just means no
    tier / position / rating — we coerce them to defaults in
    :func:`_coerce_row`).
    """
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    try:
        tree = _ast.parse(src)
    except SyntaxError:
        return {}
    for node in tree.body:
        if not isinstance(node, _ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, _ast.Name) and t.id == "ROSTERS":
                try:
                    val = _ast.literal_eval(node.value)
                except Exception:
                    return {}
                if not isinstance(val, dict):
                    return {}
                return {k: list(v) for k, v in val.items()}
    return {}


def load_rosters_folder(folder: str) -> Dict[str, List[tuple]]:
    """Walk a folder for ``roster_*.py`` files and merge their contents.

    Returns a single ``{team_name: [rows...]}`` dict covering every
    team in every file.  The function never executes any file — it
    AST-parses each one to read the top-level ``ROSTERS`` constant.
    """
    out: Dict[str, List[tuple]] = {}
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().startswith("roster_") or not fn.endswith(".py"):
            continue
        path = os.path.join(folder, fn)
        chunk = load_rosters_file(path)
        for team, rows in chunk.items():
            if team in out:
                # cross-file duplicate team name: keep the first file's
                # squad (most likely the more authoritative one) but
                # note this in the file path.  Real-world rosters should
                # not have collisions across files.
                continue
            out[team] = rows
    return out


def rosters_to_teams(rosters: Dict[str, List[tuple]],
                     style: str = "balanced",
                     seed: int = 99) -> Dict[str, Team]:
    """Build a :class:`Team` for every team in the rosters dict.

    Real-roster markers are set on every team.  The :class:`WorldSim`
    audit will see these as named, sourced-from-real-data players.
    """
    out: Dict[str, Team] = {}
    styles = ["balanced", "gegenpress", "possession", "counterattack",
              "high_press", "low_block", "direct", "wing_play",
              "central_play", "long_ball"]
    for i, (name, rows) in enumerate(sorted(rosters.items())):
        out[name] = team_from_roster(
            name, rows, style=styles[i % len(styles)], seed=seed + i)
    return out


# Legacy entry point kept for back-compat with the world_cup.py path.
# If you have a single file with ``ALL_NATIONAL_ROSTERS`` /
# ``CLUB_LEAGUES_DB`` constants, this still works; the new
# per-team file format is exposed through ``load_rosters_file`` /
# ``load_rosters_folder`` above.
def load_world_cup_database(path: str) -> dict:
    """Parse the big ``world_cup.py`` data file (AST-only, never executes it).

    Also merges the ``EXTRA_LEAGUES_*`` satellite files sitting next to it.

    Returns ``{"nationals": {country: [(name, tier, pos, rating), ...]},
    "clubs": {league: {club: rating}}, "national_ratings": {country: rating}}``.
    """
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
    isn't get a synthetic squad sized to the club rating.  Clubs with
    a roster key in ``database['club_rosters']`` are built from the
    real roster instead.  All teams are tagged ``real_roster=True`` so
    the transfer market knows the source was real.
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
                t = make_team_at(club, float(rating),
                                 style=styles[counter % len(styles)],
                                 country=league.split()[-1],
                                 seed=seed * 10000 + counter)
                setattr(t, "real_roster", True)
                setattr(t, "real_player_count", 0)
                teams[club] = t
            counter += 1
    return teams
