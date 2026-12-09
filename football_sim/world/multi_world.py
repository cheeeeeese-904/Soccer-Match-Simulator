"""Multi-league world simulation (workstream A, part 2).

``WorldSim`` runs exactly **one** league (plus a cup) over the whole flat
team list.  :class:`MultiLeagueWorld` instead runs a *pyramid*: every
division returned by :mod:`football_sim.world.league_registry` gets its own
domestic season, clubs are promoted and relegated between tiers of the same
country, and the best clubs qualify for a continental cup.

Everything is deterministic from a top-level seed, and the class can build
from either a real-roster directory (:meth:`from_root`) or an explicit set
of divisions (:meth:`from_divisions`), which keeps it testable without
touching the 4,000-club data set.
"""

from __future__ import annotations

import hashlib
import random as _random
from typing import Dict, List, Optional, Sequence, Tuple

from football_sim.core.rng import RandomStream
from football_sim.teams.team import Team
from football_sim.teams import team_strength
from football_sim.tournaments.cup import Cup
from football_sim.tournaments.league import League
from football_sim.world import finances
from football_sim.world.history import SeasonRecord, WorldHistory
from football_sim.world import league_registry
from football_sim.world import squads
from football_sim.world.transfers import TransferMarket

_STYLES = ["balanced", "gegenpress", "possession", "counterattack",
           "high_press", "low_block", "direct", "wing_play",
           "central_play", "long_ball"]


def _seed(*parts) -> int:
    token = "|".join(str(p) for p in parts)
    return int(hashlib.md5(token.encode()).hexdigest()[:8], 16)


def _reputation_for(rating: float) -> float:
    return max(0.12, min(0.95, (rating - 30.0) / 65.0))


def _poisson(rng: "_random.Random", mean: float) -> int:
    """Knuth's Poisson sampler (small-to-moderate means)."""
    import math
    limit = math.exp(-max(0.01, mean))
    k = 0
    p = 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1
        if k > 12:
            return k


def _fast_score(home_strength: float, away_strength: float,
                rng: "_random.Random") -> Tuple[int, int]:
    """A plausible scoreline from two 0..100 team strengths.

    Total goals centre on ~2.6 with a home edge; the split follows the
    strength gap.  Used only by the full-world *fast* batch mode.
    """
    diff = home_strength - away_strength
    home_xg = 1.45 + diff * 0.030 + 0.12
    away_xg = 1.20 - diff * 0.030
    home_xg = max(0.2, min(4.5, home_xg))
    away_xg = max(0.15, min(4.0, away_xg))
    return _poisson(rng, home_xg), _poisson(rng, away_xg)


class MultiLeagueWorld:
    """A season-based pyramid of domestic divisions plus a continental cup."""

    def __init__(self, divisions: List["league_registry.Division"],
                 squads_by_club: Dict[str, list],
                 ratings: Optional[Dict[str, float]] = None,
                 seed: int = 1234, season: int = 1,
                 cup_name: str = "Continental Champions Cup",
                 promote_count: int = 2) -> None:
        self.divisions = list(divisions)
        self.squads_by_club = squads_by_club
        self.ratings = dict(ratings or {})
        self.base_seed = seed
        self.season = season
        self.cup_name = cup_name
        self.promote_count = promote_count
        self.history = WorldHistory()
        self.transfers: List = []
        self._teams: Dict[str, Team] = {}
        self._overall_cache: Dict[str, float] = {}

    # ------------------------------------------------------------------
    #  Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_divisions(cls, divisions, squads_by_club, ratings=None,
                       **kw) -> "MultiLeagueWorld":
        return cls(divisions, squads_by_club, ratings=ratings, **kw)

    @classmethod
    def from_root(cls, root: str, seed: int = 1234, season: int = 1,
                  min_size: int = 6, max_size: int = 24,
                  countries: Optional[Sequence[str]] = None,
                  max_divisions: Optional[int] = None,
                  **kw) -> "MultiLeagueWorld":
        """Build a world from the roster files under ``root``.

        ``countries`` restricts the build to a focus set (the "focus-country
        quick" mode); ``max_divisions`` caps the pyramid for smoke tests.
        """
        divisions, _leftovers = league_registry.build_divisions(
            root, min_size=min_size, max_size=max_size)
        if countries is not None:
            keep = set(countries)
            divisions = [d for d in divisions if d.country in keep]
        if max_divisions is not None:
            divisions = divisions[:max_divisions]
        rosters, _origin, embedded, _sources = squads.load_rosters_folder_ex(root)
        _club_league, club_rating = league_registry.load_backbone(root)
        ratings = {}
        for club in rosters:
            ratings[club] = club_rating.get(club, embedded.get(club, 55.0))
        return cls(divisions, rosters, ratings=ratings, seed=seed,
                   season=season, **kw)

    # ------------------------------------------------------------------
    #  Team pool
    # ------------------------------------------------------------------
    def _team(self, club: str, country: str) -> Team:
        team = self._teams.get(club)
        if team is not None:
            return team
        rows = self.squads_by_club.get(club, [])
        style = _STYLES[_seed("style", club) % len(_STYLES)]
        team = squads.team_from_roster(
            club, rows, style=style, country=country,
            seed=_seed("team", club) % 100000)
        if club in self.ratings:
            team.reputation = _reputation_for(self.ratings[club])
        setattr(team, "division_country", country)
        self._teams[club] = team
        return team

    def _division_teams(self, division) -> List[Team]:
        return [self._team(c, division.country) for c in division.clubs]

    def _overall(self, team: Team) -> float:
        value = self._overall_cache.get(team.name)
        if value is None:
            value = team_strength.overall(team)
            self._overall_cache[team.name] = value
        return value

    # ------------------------------------------------------------------
    #  Season
    # ------------------------------------------------------------------
    def _simulate_division(self, division, fast: bool):
        """Play one division, either through the full engine or fast mode.

        The full engine is ~0.5-0.8s per match, so a whole-world season of
        tens of thousands of fixtures is a *batch* job.  ``fast=True``
        replaces each fixture with a strength-based scoreline draw (a
        Poisson pair driven by :mod:`football_sim.teams.team_strength`), which
        keeps the table, promotion/relegation and finances realistic in a
        fraction of the time — the "full-world batch" mode.  It never touches
        the match engine, so the realism gates are unaffected.
        """
        teams = self._division_teams(division)
        seed = _seed(self.base_seed, self.season, division.country,
                     division.tier, division.name)
        league = League(
            division.name, teams, season=self.season,
            competition=f"{division.country}: {division.name}", seed=seed)
        if not fast:
            league.simulate()
            return division, league
        rng = _random.Random(seed)
        strength = [self._overall(t) for t in teams]
        for pairs in league.fixtures:
            for home_idx, away_idx in pairs:
                hg, ag = _fast_score(strength[home_idx], strength[away_idx], rng)
                league.standings[home_idx].register(hg, ag)
                league.standings[away_idx].register(ag, hg)
        league.matchday = len(league.fixtures)
        return division, league

    def play_season(self, progress: Optional[callable] = None,
                    fast: bool = False) -> dict:
        for team in self._teams.values():
            team.begin_season()
            team.reset_match_state()

        leagues: List[Tuple[object, League]] = []
        for i, division in enumerate(self.divisions):
            leagues.append(self._simulate_division(division, fast))
            if progress:
                progress(i + 1, len(self.divisions))

        self._apply_finances(leagues)
        moved = self._promote_relegate(leagues)
        cup_result = self._continental_cup(leagues)

        self._record_history(leagues, cup_result)
        self._rollover_market()
        summary = {
            "season": self.season,
            "divisions": len(self.divisions),
            "champions": self._tier1_champions(leagues),
            "cup_winner": cup_result["winner"] if cup_result else None,
            "promoted_relegated": len(moved),
            "transfers": len(getattr(self, "_last_transfers", [])),
        }
        self.season += 1
        return summary

    # ------------------------------------------------------------------
    def _tier1_champions(self, leagues) -> List[Tuple[str, str]]:
        champs = []
        for division, league in leagues:
            if division.tier != 1:
                continue
            table = league.table()
            if table:
                champs.append((division.country,
                               league.teams[table[0].idx].name))
        return sorted(champs)

    # ------------------------------------------------------------------
    def _apply_finances(self, leagues) -> None:
        for division, league in leagues:
            n = len(league.standings)
            # higher tiers pay more; a top-flight club earns ~1.0, a
            # fourth-tier club ~0.55 of the base.
            tier_mult = max(0.4, 1.0 - 0.15 * (division.tier - 1))
            for pos, row in enumerate(league.table()):
                team = league.teams[row.idx]
                home_games = row.played // 2
                team.money += finances.matchday_income(team) * home_games * tier_mult
                team.money += finances.prize_money(pos + 1, n) * tier_mult
                team.money -= finances.annual_wage_bill(team)

    # ------------------------------------------------------------------
    def _promote_relegate(self, leagues) -> List[Tuple[str, str, str]]:
        """Swap the drop zone of tier *k* with the top of tier *k+1*."""
        by_country: Dict[str, List[Tuple[object, League]]] = {}
        for division, league in leagues:
            by_country.setdefault(division.country, []).append((division, league))
        moved: List[Tuple[str, str, str]] = []
        for country, tiers in by_country.items():
            tiers.sort(key=lambda dl: dl[0].tier)
            for upper, lower in zip(tiers, tiers[1:]):
                du, lu = upper
                dl, ll = lower
                k = self.promote_count
                k = min(k, max(1, len(du.clubs) // 6), max(1, len(dl.clubs) // 6))
                if k <= 0 or len(du.clubs) < k + 2 or len(dl.clubs) < k + 2:
                    continue
                relegated = [lu.teams[row.idx].name
                             for row in lu.table()[-k:]]
                promoted = [ll.teams[row.idx].name
                            for row in ll.table()[:k]]
                # swap membership
                du.clubs = [c for c in du.clubs if c not in relegated] + list(promoted)
                dl.clubs = [c for c in dl.clubs if c not in promoted] + list(relegated)
                for name in relegated:
                    moved.append((country, du.name, dl.name))
                for name in promoted:
                    moved.append((country, dl.name, du.name))
        return moved

    # ------------------------------------------------------------------
    def _continental_cup(self, leagues) -> Optional[dict]:
        field: List[Team] = []
        for division, league in leagues:
            if division.tier != 1:
                continue
            table = league.table()
            for row in table[:2]:
                team = league.teams[row.idx]
                if team not in field:
                    field.append(team)
        if len(field) < 4:
            return None
        field = sorted(field, key=lambda t: (-t.reputation, t.name))[:32]
        cup = Cup(self.cup_name, sorted(field, key=lambda t: t.name),
                  season=self.season,
                  seed=_seed(self.base_seed, self.season, "cup"),
                  with_group_stage=len(field) >= 12)
        cup.run()
        return {"winner": cup.champion.name if cup.champion else None,
                "field": len(field)}

    # ------------------------------------------------------------------
    def _record_history(self, leagues, cup_result) -> None:
        champions: List[str] = []
        for division, league in leagues:
            n = len(league.standings)
            for i, row in enumerate(league.table()):
                team = league.teams[row.idx]
                self.history.records[(team.name, self.season)] = SeasonRecord(
                    team=team.name, season=self.season, league_pos=i + 1,
                    league_teams=n, won=row.won, drawn=row.drawn,
                    lost=row.lost, goals_for=row.gf, goals_against=row.ga,
                    points=row.pts)
                if division.tier == 1 and i == 0:
                    champions.append(team.name)
        if cup_result and cup_result.get("winner"):
            self.history.join_trophy(cup_result["winner"], self.season,
                                     self.cup_name)
        self.history.seasons.append({"season": self.season,
                                     "champions": sorted(champions),
                                     "top_scorer": None})

    def _rollover_market(self) -> None:
        teams = list(self._teams.values())
        market = TransferMarket(
            RandomStream(_seed(self.base_seed, self.season, "market")),
            season=self.season)
        market.run(teams, window="summer")
        self._last_transfers = market.transfers
        self.transfers.extend(market.transfers)
        for team in teams:
            for p in list(team.squad):
                p.age += 1
                if p.age >= 37:
                    team.squad.remove(p)
                    continue
                delta = 0.6 if p.age <= 26 else (-0.3 if p.age <= 30 else -0.8)
                for attr, val in p.attributes.items():
                    p.attributes[attr] = round(
                        max(1.0, min(99.0, val + delta * 0.4)), 1)

    # ------------------------------------------------------------------
    def seasons_played(self) -> int:
        return len(self.history.seasons)
