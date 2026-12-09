"""Domestic-league registry (competition / world overhaul, workstream A).

The flat "one big world league" model treated every club on Earth as a
single division.  This module instead **seats each club in its domestic
league** so a career can run real national seasons, promotion and
relegation, and a continental cup.

Sources, in priority order (never executed — parsed with :mod:`ast`):

1. ``CLUB_LEAGUES_DB`` in ``world_cup.py`` and the ``EXTRA_LEAGUES_*``
   satellite files, which map ``league -> {club: rating}``.  This is the
   authoritative club→league backbone (~312 leagues).
2. The per-club ``roster_*.py`` files for squads (via
   :mod:`football_sim.world.squads`).

Clubs the backbone doesn't know (mostly composite "rest of the world"
files) are placed by the roster file they came from — and, for
``roster_africa.py``, by the constant name (one national league per
constant).

The public entry point is :func:`build_divisions`, which returns a list of
:class:`Division` objects (country + tier + clubs), already sized into even,
playable leagues and ranked into tiers 1..n within each country.
"""

from __future__ import annotations

import ast
import glob
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from football_sim.world import squads


# ---------------------------------------------------------------------------
#  League-name → country
# ---------------------------------------------------------------------------

#: Leagues whose leading token is a competition format word rather than a
#: country ("Serie A", "EFL League One", "NB I - …"), so the generic parser
#: can't read the country off the front.
_LEAGUE_COUNTRY = {
    "Premier League": "England", "EFL Championship": "England",
    "EFL League One": "England", "EFL League Two": "England",
    "National League": "England", "National League North": "England",
    "National League South": "England",
    "Serie A": "Italy", "Serie B": "Italy",
    "Serie C - Girone A": "Italy", "Serie C - Girone B": "Italy",
    "Serie C - Girone C": "Italy", "Serie D - Representative": "Italy",
    "La Liga": "Spain", "Primera Federacion": "Spain",
    "Segunda Federacion": "Spain", "Segunda Division": "Spain",
    "Ligue 1": "France", "Ligue 2": "France",
    "Bundesliga": "Germany", "2. Bundesliga": "Germany", "3. Liga": "Germany",
    "Eredivisie": "Netherlands", "Eerste Divisie": "Netherlands",
    "Primeira Liga": "Portugal", "Liga Portugal 2": "Portugal",
    "SuperLiga Romania": "Romania", "Liga 1 Romania": "Romania",
    "TFF 1. Lig": "Turkey", "Super Lig": "Turkey",
    "HNL - Croatian First Division": "Croatia",
    "Prva NL - Croatian Second League": "Croatia",
    "NB I - Hungarian First Division": "Hungary",
    "NB II - Hungarian Second Division": "Hungary",
    "Niké Liga - Slovak First League": "Slovakia",
    "Chance Liga - Czech First League": "Czech Republic",
    "Eliteserien": "Norway", "OBOS-ligaen": "Norway",
    "Allsvenskan": "Sweden", "Superettan": "Sweden",
    "Veikkausliiga": "Finland", "Ykkösliiga": "Finland",
    "Ekstraklasa": "Poland",
    "MLS": "United States", "USL Championship": "United States",
    "US Virgin Islands Premier League": "US Virgin Islands",
    "Brasileirao": "Brazil", "J1 League": "Japan", "K League 1": "South Korea",
}

#: Nationality adjective (lower-case) → country, for the generic parser.
_ADJ = {
    "english": "England", "scottish": "Scotland", "welsh": "Wales",
    "northern": "Northern Ireland", "irish": "Ireland", "spanish": "Spain",
    "german": "Germany", "italian": "Italy", "french": "France",
    "dutch": "Netherlands", "portuguese": "Portugal", "belgian": "Belgium",
    "turkish": "Turkey", "greek": "Greece", "russian": "Russia",
    "ukrainian": "Ukraine", "polish": "Poland", "czech": "Czech Republic",
    "slovak": "Slovakia", "slovenian": "Slovenia", "croatian": "Croatia",
    "serbian": "Serbia", "bulgarian": "Bulgaria", "romanian": "Romania",
    "hungarian": "Hungary", "austrian": "Austria", "swiss": "Switzerland",
    "danish": "Denmark", "swedish": "Sweden", "norwegian": "Norway",
    "finnish": "Finland", "icelandic": "Iceland", "cypriot": "Cyprus",
    "israeli": "Israel", "bosnian": "Bosnia", "albanian": "Albania",
    "moldovan": "Moldova", "belarusian": "Belarus", "georgian": "Georgia",
    "armenian": "Armenia", "latvian": "Latvia", "lithuanian": "Lithuania",
    "estonian": "Estonia", "maltese": "Malta", "luxembourg": "Luxembourg",
    "montenegrin": "Montenegro", "macedonian": "North Macedonia",
    "kosovan": "Kosovo", "azerbaijani": "Azerbaijan", "azerbaijan": "Azerbaijan",
    "kazakh": "Kazakhstan", "kazakhstan": "Kazakhstan",
    "american": "United States", "mexican": "Mexico", "canadian": "Canada",
    "colombian": "Colombia", "argentine": "Argentina", "argentinian": "Argentina",
    "brazilian": "Brazil", "chilean": "Chile", "peruvian": "Peru",
    "uruguayan": "Uruguay", "paraguayan": "Paraguay", "ecuadorian": "Ecuador",
    "bolivian": "Bolivia", "venezuelan": "Venezuela",
    "egyptian": "Egypt", "moroccan": "Morocco", "algerian": "Algeria",
    "tunisian": "Tunisia", "nigerian": "Nigeria", "ghanaian": "Ghana",
    "kenyan": "Kenya", "senegalese": "Senegal", "ivorian": "Ivory Coast",
    "cameroonian": "Cameroon", "south": "South Africa",
    "chinese": "China", "japanese": "Japan", "korean": "South Korea",
    "thai": "Thailand", "indian": "India", "indonesian": "Indonesia",
    "vietnamese": "Vietnam", "malaysian": "Malaysia", "singapore": "Singapore",
    "saudi": "Saudi Arabia", "qatari": "Qatar", "iranian": "Iran",
    "iraqi": "Iraq", "iraqi": "Iraq", "jordanian": "Jordan",
    "lebanese": "Lebanon", "syrian": "Syria", "kuwaiti": "Kuwait",
    "bahraini": "Bahrain", "omani": "Oman", "uzbekistan": "Uzbekistan",
    "australian": "Australia", "honduran": "Honduras",
    "guatemalan": "Guatemala", "salvadoran": "El Salvador",
    "panamanian": "Panama", "nicaraguan": "Nicaragua", "costa": "Costa Rica",
    "jamaican": "Jamaica", "haitian": "Haiti", "honduras": "Honduras",
    "angolan": "Angola", "zambian": "Zambia", "zimbabwe": "Zimbabwe",
    "tanzanian": "Tanzania", "ugandan": "Uganda", "ethiopian": "Ethiopia",
    "libyan": "Libya", "sudanese": "Sudan", "mozambican": "Mozambique",
    "dominican": "Dominican Republic", "honduran": "Honduras",
}

#: Club-less fallback: roster file → (country, league display name).  Clubs
#: the backbone doesn't list are seated by the file they came from.  The
#: country-specific ``*_lower`` files are merged into that country's lower
#: tiers; the composite files become regional pools.
_FILE_COUNTRY = {
    "roster_germany_lower.py": ("Germany", "Regionalliga (Lower)"),
    "roster_spain_lower.py": ("Spain", "Primera RFEF (Lower)"),
    "roster_france_lower.py": ("France", "Championnat National"),
    "roster_italy_lower.py": ("Italy", "Serie C (Lower)"),
    "roster_england_l3.py": ("England", "EFL League One"),
    "roster_england_l4.py": ("England", "EFL League Two"),
    "roster_england_national.py": ("England", "National League"),
    "roster_championship_1.py": ("England", "EFL Championship"),
    "roster_championship_2.py": ("England", "EFL Championship"),
    "roster_pl_1.py": ("Poland", "Ekstraklasa"),
    "roster_pl_2.py": ("Poland", "I Liga"),
    "roster_scandinavia.py": ("Scandinavia", "Scandinavian Leagues"),
    "roster_nordic.py": ("Nordic", "Nordic Leagues"),
    "roster_eastern_eu_1.py": ("Eastern Europe", "Eastern Leagues I"),
    "roster_eastern_eu_2.py": ("Eastern Europe", "Eastern Leagues II"),
    "roster_eastern_eu_3.py": ("Eastern Europe", "Eastern Leagues III"),
    "roster_missing_eu_1.py": ("Europe (misc)", "European Leagues I"),
    "roster_missing_eu_2.py": ("Europe (misc)", "European Leagues II"),
    "roster_missing_eu_3.py": ("Europe (misc)", "European Leagues III"),
    "roster_missing_eu_4.py": ("Europe (misc)", "European Leagues IV"),
    "roster_missing_eu_5.py": ("Europe (misc)", "European Leagues V"),
    "roster_missing_af_2.py": ("Africa (misc)", "African Leagues"),
    "roster_small_europe.py": ("Europe (misc)", "European Leagues VI"),
    "roster_south_america.py": ("South America", "South American Leagues"),
    "roster_concacaf.py": ("CONCACAF", "CONCACAF Leagues"),
    "roster_asia_1.py": ("Asia", "Asian Leagues I"),
    "roster_asia_2.py": ("Asia", "Asian Leagues II"),
}

# ``roster_gen_*`` and anything unmapped fall into a generic "World" pool.
_WORLD_POOL = ("World", "International Leagues")


def _normalise(token: str) -> str:
    return token.strip().strip(".-()").lower()


def country_from_league(league: str) -> str:
    """Best-effort country for a backbone league name."""
    if league in _LEAGUE_COUNTRY:
        return _LEAGUE_COUNTRY[league]
    tokens = league.replace("&", " ").split()
    if not tokens:
        return "Unknown"
    first = tokens[0]
    low = _normalise(first)
    if low in _ADJ:
        return _ADJ[low]
    # adjective with a suffix we can trim ("Colombian" handled above; this
    # catches e.g. "Cypriot" style forms already in the map, and otherwise
    # keeps the raw token as the grouping key).
    for suffix in ("ian", "n", "ese", "ish", "i"):
        if low.endswith(suffix) and low[:-len(suffix)] in _ADJ:
            return _ADJ[low[:-len(suffix)]]
    if len(tokens) >= 2 and _normalise(tokens[1]) in _ADJ:
        return _ADJ[_normalise(tokens[1])]
    return first


def _country_from_source(fn: str, const: str) -> Tuple[str, str]:
    """Country + league name for a club the backbone doesn't list.

    ``roster_africa.py`` stores one national league per constant
    (``egyptian_premier_league`` …); the leading adjective names the
    country.  Everything else falls back to the file's regional pool.
    """
    stem = fn[:-3] if fn.endswith(".py") else fn
    if stem == "roster_africa" and const:
        adj = const.split("_", 1)[0]
        country = _ADJ.get(adj, adj.title())
        name = const.replace("_", " ").title()
        return country, name
    if fn in _FILE_COUNTRY:
        return _FILE_COUNTRY[fn]
    return _WORLD_POOL


# ---------------------------------------------------------------------------
#  Backbone loading
# ---------------------------------------------------------------------------

def _iter_backbone(root: str):
    """Yield every ``league -> {club: rating}`` dict in the world data."""
    paths = [os.path.join(root, "world_cup.py")]
    paths += sorted(glob.glob(os.path.join(root, "world_leagues_*.py")))
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            tree = ast.parse(squads._read_source(path))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if not any(n == "CLUB_LEAGUES_DB" or n.startswith("EXTRA_LEAGUES_")
                       for n in names):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(value, dict):
                yield value


def load_backbone(root: str):
    """Return ``(club_league, club_rating)`` parsed from the world data.

    ``club_league`` maps a club to its authoritative league name (first
    occurrence wins, so the top-flight constants in ``world_cup.py`` take
    precedence over the satellite files); ``club_rating`` maps a club to the
    backbone's overall rating.
    """
    club_league: Dict[str, str] = {}
    club_rating: Dict[str, float] = {}
    for table in _iter_backbone(root):
        for league, teams in table.items():
            if not isinstance(teams, dict):
                continue
            for club, rating in teams.items():
                if club in club_league:
                    continue
                club_league[club] = league
                if isinstance(rating, (int, float)) and not isinstance(rating, bool):
                    club_rating[club] = float(rating)
    return club_league, club_rating


# ---------------------------------------------------------------------------
#  Divisions
# ---------------------------------------------------------------------------

@dataclass
class Division:
    """One playable domestic division."""
    country: str
    tier: int
    name: str
    clubs: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.clubs)


def _mean_rating(clubs: List[str], rating: Dict[str, float]) -> float:
    vals = [rating[c] for c in clubs if c in rating]
    return sum(vals) / len(vals) if vals else 0.0


def _split_even(clubs: List[str], max_size: int, min_size: int,
                rating: Dict[str, float]):
    """Split a ranked club list into at most ``max_size`` divisions.

    Returns ``(chunks, leftovers)``.  ``clubs`` must already be sorted
    best-first.  Sizes are as even as possible; parity is *not* forced here
    (odd divisions are repaired across a country by
    :func:`_fix_parity_by_country`).  Only clubs beyond ``max_size`` caps
    are returned as leftovers.
    """
    clubs = list(clubs)
    n = len(clubs)
    if n == 0:
        return [], []
    if n < min_size:
        # too few to be a real league on its own; caller keeps the clubs
        return [], []
    k = max(1, (n + max_size - 1) // max_size)
    while k > 1 and n // k < min_size:
        k -= 1
    base, rem = divmod(n, k)
    sizes = [base + 1] * rem + [base] * (k - rem)
    chunks: List[List[str]] = []
    idx = 0
    for size in sizes:
        chunks.append(clubs[idx:idx + size])
        idx += size
    return chunks, []


def _fix_parity_by_country(divisions: List[Division],
                           rating: Dict[str, float]) -> List[str]:
    """Make every division even by moving clubs between odd siblings.

    Two odd divisions in the same country are fixed by handing one
    (lowest-rated) club from one to the other.  A country left with a single
    odd division sheds exactly one club, which is returned as a leftover.
    """
    leftovers: List[str] = []
    by_country: Dict[str, List[Division]] = {}
    for d in divisions:
        by_country.setdefault(d.country, []).append(d)
    for country, divs in by_country.items():
        odd = [d for d in divs if len(d) % 2 != 0]
        while len(odd) >= 2:
            a = odd.pop()
            b = odd.pop()
            moved = a.clubs.pop()          # weakest club off a…
            b.clubs.append(moved)          # …onto b
        if odd:
            leftovers.append(odd[0].clubs.pop())
    return leftovers


def build_divisions(root: str, min_size: int = 6, max_size: int = 24,
                    ) -> Tuple[List[Division], List[str]]:
    """Build every domestic division from the rosters under ``root``.

    Returns ``(divisions, leftovers)``.  ``divisions`` are sorted so tiers
    within a country run 1..n (1 = top flight); ``leftovers`` are clubs that
    could not be seated in an even division (kept for reporting).
    """
    rosters, origin, embedded, sources = squads.load_rosters_folder_ex(root)
    club_league, club_rating = load_backbone(root)

    rating: Dict[str, float] = {}
    for club in rosters:
        if club in club_rating:
            rating[club] = club_rating[club]
        elif club in embedded:
            rating[club] = embedded[club]
        else:
            rating[club] = 55.0

    # club → (country, league_display)
    seated: Dict[str, Tuple[str, str]] = {}
    for club in rosters:
        league = club_league.get(club)
        if league is not None:
            seated[club] = (country_from_league(league), league)
        else:
            seated[club] = _country_from_source(
                origin.get(club, ""), sources.get(club, ""))

    # group: (country, league_display) → clubs
    groups: Dict[Tuple[str, str], List[str]] = {}
    for club, (country, league) in seated.items():
        groups.setdefault((country, league), []).append(club)

    # country → leagues, ranked by mean rating
    by_country: Dict[str, List[Tuple[str, List[str]]]] = {}
    for (country, league), clubs in groups.items():
        by_country.setdefault(country, []).append((league, clubs))

    divisions: List[Division] = []
    leftovers: List[str] = []
    for country, leagues in by_country.items():
        leagues.sort(key=lambda lc: -_mean_rating(lc[1], rating))
        tier = 1
        for league, clubs in leagues:
            ranked = sorted(clubs, key=lambda c: (-rating[c], c))
            chunks, drop = _split_even(ranked, max_size, min_size, rating)
            leftovers.extend(drop)
            if not chunks:
                # too small to be its own real league, but keep the clubs
                chunks = [ranked] if ranked else []
            for i, chunk in enumerate(chunks):
                name = league if len(chunks) == 1 else f"{league} ({i + 1})"
                divisions.append(Division(country, tier, name, chunk))
                tier += 1

    leftovers.extend(_fix_parity_by_country(divisions, rating))
    divisions = [d for d in divisions if d.clubs and len(d.clubs) >= 2]
    divisions.sort(key=lambda d: (d.country, d.tier, d.name))
    return divisions, leftovers


def division_summary(divisions: List[Division]) -> str:
    """Human-readable census of the world built by :func:`build_divisions`."""
    total = sum(len(d) for d in divisions)
    countries = sorted({d.country for d in divisions})
    lines = [f"{len(divisions)} divisions across {len(countries)} countries "
             f"({total} clubs)"]
    for country in countries:
        tiers = [d for d in divisions if d.country == country]
        sizes = ", ".join(str(len(d)) for d in tiers)
        lines.append(f"  {country:<22} {len(tiers)} tier(s): {sizes}")
    return "\n".join(lines)
