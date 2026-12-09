#!/usr/bin/env python3
"""
SOCCER LEGEND - A Full Soccer Simulation Game
Features: Career Mode & Manager Mode with league systems, transfers, training, tactics, and match simulation.
"""

import random
import time
import os
import sys
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────

SCREEN_WIDTH = 72

POSITIONS = ["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW", "ST"]
POSITION_NAMES = {
    "GK": "Goalkeeper", "CB": "Center Back", "LB": "Left Back", "RB": "Right Back",
    "CDM": "Defensive Midfielder", "CM": "Central Midfielder", "CAM": "Attacking Midfielder",
    "LW": "Left Winger", "RW": "Right Winger", "ST": "Striker"
}

FORMATIONS = {
    "4-4-2": {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 4, "ST": 2},
    "4-3-3": {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 3, "LW": 1, "RW": 1, "ST": 1},
    "3-5-2": {"GK": 1, "CB": 3, "CM": 3, "CDM": 2, "ST": 2},
    "4-2-3-1": {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CDM": 2, "CAM": 1, "LW": 1, "RW": 1, "ST": 1},
    "5-3-2": {"GK": 1, "CB": 3, "LB": 1, "RB": 1, "CM": 3, "ST": 2},
}

PLAY_STYLES = ["Balanced", "Attacking", "Defensive", "Counter-Attack", "Possession"]

NATIONALITIES = [
    "England", "Spain", "Germany", "France", "Brazil", "Argentina", "Italy",
    "Portugal", "Netherlands", "Belgium", "Croatia", "Uruguay", "Colombia",
    "Morocco", "Nigeria", "Japan", "South Korea", "USA", "Mexico", "Senegal"
]

FIRST_NAMES = [
    "Carlos", "Marco", "Diego", "Lucas", "Mateo", "Gabriel", "Rafael", "Luis",
    "Andres", "Pedro", "Sergio", "David", "Alejandro", "Bruno", "Kai", "Leon",
    "Emiliano", "Julian", "Thiago", "Antoine", "Kylian", "Erling", "Jude",
    "Bukayo", "Florian", "Federico", "Lautaro", "Vinicius", "Rodrygo", "Martin",
    "Mohamed", "Sadio", "Son", "Takumi", "Christian", "Robert", "Kevin",
    "Marco", "Paulo", "Neymar", "Ousmane", "Raphael", "Jamal", "Ilkay",
    "Joshua", "Nicolo", "Aurelien", "Achraf", "Joao", "Bernardo"
]

LAST_NAMES = [
    "Silva", "Santos", "Costa", "Lopez", "Martinez", "Rodriguez", "Fernandez",
    "Gonzalez", "Perez", "Sanchez", "Ramirez", "Torres", "Flores", "Rivera",
    "Mueller", "Schmidt", "Weber", "Wagner", "Becker", "Fischer",
    "Rossi", "Russo", "Bianchi", "Romano", "Colombo", "Ferrari",
    "Dupont", "Laurent", "Moreau", "Petit", "Diaz", "Alvarez",
    "Hernandez", "Moreno", "Jimenez", "Morata", "Asensio", "Rashford",
    "Foden", "Bellingham", "Haaland", "Mbappe", "Griezmann", "Modric",
    "Kante", "Salah", "Mane", "Son", "Neymar", "De Bruyne"
]

CLUBS_DATA = {
    "Premier League": [
        {"name": "Manchester City", "short": "MCI", "rating": 88, "budget": 200, "colors": ("#6CABDD", "#FFFFFF")},
        {"name": "Arsenal", "short": "ARS", "rating": 86, "budget": 180, "colors": ("#EF0107", "#FFFFFF")},
        {"name": "Liverpool", "short": "LIV", "rating": 87, "budget": 170, "colors": ("#C8102E", "#FFFFFF")},
        {"name": "Manchester United", "short": "MUN", "rating": 82, "budget": 190, "colors": ("#DA291C", "#FBE122")},
        {"name": "Chelsea", "short": "CHE", "rating": 83, "budget": 200, "colors": ("#034694", "#FFFFFF")},
        {"name": "Tottenham", "short": "TOT", "rating": 81, "budget": 150, "colors": ("#132257", "#FFFFFF")},
        {"name": "Newcastle United", "short": "NEW", "rating": 82, "budget": 160, "colors": ("#241F20", "#FFFFFF")},
        {"name": "Aston Villa", "short": "AVL", "rating": 80, "budget": 120, "colors": ("#670E36", "#95BFE5")},
    ],
    "La Liga": [
        {"name": "Real Madrid", "short": "RMA", "rating": 90, "budget": 250, "colors": ("#FFFFFF", "#00529F")},
        {"name": "Barcelona", "short": "BAR", "rating": 87, "budget": 200, "colors": ("#A50044", "#004D98")},
        {"name": "Atletico Madrid", "short": "ATM", "rating": 84, "budget": 120, "colors": ("#CB3524", "#FFFFFF")},
        {"name": "Real Sociedad", "short": "RSO", "rating": 80, "budget": 60, "colors": ("#003DA5", "#FFFFFF")},
        {"name": "Villarreal", "short": "VIL", "rating": 79, "budget": 50, "colors": ("#FFE114", "#005DAA")},
    ],
    "Bundesliga": [
        {"name": "Bayern Munich", "short": "BAY", "rating": 89, "budget": 220, "colors": ("#DC052D", "#FFFFFF")},
        {"name": "Borussia Dortmund", "short": "BVB", "rating": 83, "budget": 100, "colors": ("#FDE100", "#000000")},
        {"name": "Bayer Leverkusen", "short": "LEV", "rating": 84, "budget": 90, "colors": ("#E32221", "#000000")},
        {"name": "RB Leipzig", "short": "RBL", "rating": 82, "budget": 80, "colors": ("#DD0741", "#FFFFFF")},
        {"name": "Eintracht Frankfurt", "short": "SGE", "rating": 78, "budget": 50, "colors": ("#E1000F", "#000000")},
    ],
    "Serie A": [
        {"name": "Inter Milan", "short": "INT", "rating": 86, "budget": 130, "colors": ("#0068A8", "#000000")},
        {"name": "AC Milan", "short": "MIL", "rating": 84, "budget": 120, "colors": ("#FB090B", "#000000")},
        {"name": "Juventus", "short": "JUV", "rating": 83, "budget": 140, "colors": ("#000000", "#FFFFFF")},
        {"name": "Napoli", "short": "NAP", "rating": 84, "budget": 80, "colors": ("#12A0D7", "#FFFFFF")},
        {"name": "Roma", "short": "ROM", "rating": 80, "budget": 70, "colors": ("#8E1F2F", "#F0BC42")},
    ],
    "Ligue 1": [
        {"name": "Paris Saint-Germain", "short": "PSG", "rating": 87, "budget": 300, "colors": ("#004170", "#DA291C")},
        {"name": "Monaco", "short": "MON", "rating": 79, "budget": 70, "colors": ("#E7192D", "#FFFFFF")},
        {"name": "Lyon", "short": "OL", "rating": 78, "budget": 50, "colors": ("#0F4C81", "#FFFFFF")},
        {"name": "Marseille", "short": "OM", "rating": 78, "budget": 60, "colors": ("#2FAEE0", "#FFFFFF")},
    ],
}

LEAGUE_NAMES = list(CLUBS_DATA.keys())


# ──────────────────────────────────────────────
# UTILITY / DISPLAY
# ──────────────────────────────────────────────

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")

def slow_print(text: str, delay: float = 0.02):
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def print_header(title: str):
    border = "=" * SCREEN_WIDTH
    print(f"\n{border}")
    print(f"  {title.upper()}")
    print(f"{border}")

def print_sub_header(title: str):
    border = "-" * SCREEN_WIDTH
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")

def print_divider():
    print("-" * SCREEN_WIDTH)

def print_centered(text: str, width: int = SCREEN_WIDTH):
    print(text.center(width))

def prompt_choice(options: list, prompt: str = "Choose an option") -> int:
    print()
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    print()
    while True:
        try:
            choice = int(input(f"  {prompt} (1-{len(options)}): "))
            if 1 <= choice <= len(options):
                return choice - 1
        except (ValueError, EOFError):
            pass
        print(f"  Invalid choice. Try again.")

def prompt_input(prompt: str, default: str = "") -> str:
    val = input(f"  {prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return val if val else default

def prompt_yn(prompt: str) -> bool:
    val = input(f"  {prompt} (y/n): ").strip().lower()
    return val in ("y", "yes")

def stat_bar(value: int, max_val: int = 99, length: int = 20) -> str:
    filled = int((value / max_val) * length)
    filled = min(filled, length)
    return f"[{'█' * filled}{'░' * (length - filled)}] {value}"

def overall_color(rating: int) -> str:
    if rating >= 85: return "★★★★★"
    if rating >= 78: return "★★★★☆"
    if rating >= 70: return "★★★☆☆"
    if rating >= 60: return "★★☆☆☆"
    return "★☆☆☆☆"


# ──────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────

@dataclass
class PlayerStats:
    pace: int = 50
    shooting: int = 50
    passing: int = 50
    dribbling: int = 50
    defending: int = 50
    physical: int = 50
    goalkeeping: int = 10

    def overall(self, position: str) -> int:
        if position == "GK":
            weights = {"goalkeeping": 40, "physical": 15, "pace": 10, "passing": 15, "reflexes": 20}
            reflexes = min(99, self.pace + self.physical) // 2
            return int((self.goalkeeping * 0.4 + self.physical * 0.15 + self.pace * 0.1 +
                        self.passing * 0.15 + reflexes * 0.2))

        pos_weights = {
            "CB":  {"pace": 10, "shooting": 5, "passing": 15, "dribbling": 10, "defending": 35, "physical": 25},
            "LB":  {"pace": 25, "shooting": 5, "passing": 20, "dribbling": 15, "defending": 25, "physical": 10},
            "RB":  {"pace": 25, "shooting": 5, "passing": 20, "dribbling": 15, "defending": 25, "physical": 10},
            "CDM": {"pace": 10, "shooting": 5, "passing": 25, "dribbling": 15, "defending": 30, "physical": 15},
            "CM":  {"pace": 15, "shooting": 15, "passing": 25, "dribbling": 20, "defending": 10, "physical": 15},
            "CAM": {"pace": 15, "shooting": 25, "passing": 30, "dribbling": 25, "defending": 2, "physical": 3},
            "LW":  {"pace": 25, "shooting": 20, "passing": 15, "dribbling": 30, "defending": 3, "physical": 7},
            "RW":  {"pace": 25, "shooting": 20, "passing": 15, "dribbling": 30, "defending": 3, "physical": 7},
            "ST":  {"pace": 20, "shooting": 35, "passing": 10, "dribbling": 20, "defending": 2, "physical": 13},
        }
        w = pos_weights.get(position, pos_weights["CM"])
        total = (self.pace * w["pace"] + self.shooting * w["shooting"] + self.passing * w["passing"] +
                 self.dribbling * w["dribbling"] + self.defending * w["defending"] + self.physical * w["physical"])
        return min(99, max(1, total // 100))

    def to_dict(self) -> dict:
        return {"pace": self.pace, "shooting": self.shooting, "passing": self.passing,
                "dribbling": self.dribbling, "defending": self.defending, "physical": self.physical,
                "goalkeeping": self.goalkeeping}

    @classmethod
    def from_dict(cls, d: dict) -> "PlayerStats":
        return cls(**d)


@dataclass
class Player:
    name: str
    age: int
    position: str
    nationality: str
    stats: PlayerStats
    overall: int = 0
    potential: int = 0
    morale: int = 75
    fitness: int = 100
    goals_season: int = 0
    assists_season: int = 0
    appearances: int = 0
    value: float = 0.0
    wage: float = 0.0
    jersey_number: int = 0
    is_injured: bool = False
    injury_weeks: int = 0
    id: int = 0

    def __post_init__(self):
        self.overall = self.stats.overall(self.position)

    def market_value(self) -> float:
        age_factor = max(0.5, 1.0 - max(0, self.age - 28) * 0.08) * (1 + max(0, (25 - self.age)) * 0.03)
        return round(self.overall * self.overall * 0.05 * age_factor * (self.potential / 90), 1)

    def can_improve(self) -> bool:
        return self.age < 32 and self.overall < self.potential

    def train(self, focus: str = "random"):
        if not self.can_improve():
            return "No improvement possible."
        chance = max(0.05, 0.6 - (self.age - 18) * 0.03)
        if random.random() < chance:
            attrs = ["pace", "shooting", "passing", "dribbling", "defending", "physical"]
            if focus == "random":
                attr = random.choice(attrs)
            else:
                attr = focus if focus in attrs else random.choice(attrs)
            current = getattr(self.stats, attr)
            if current < 99:
                gain = random.randint(1, 3)
                setattr(self.stats, attr, min(99, current + gain))
                self.overall = self.stats.overall(self.position)
                self.value = self.market_value()
                return f"+{gain} {attr.title()}! (OVR: {self.overall})"
        return "No improvement this session."

    def age_up(self):
        self.age += 1
        decay = 0
        if self.age > 30:
            decay = random.randint(1, 3)
            self.stats.pace = max(1, self.stats.pace - decay)
        if self.age > 33:
            decay = random.randint(1, 2)
            self.stats.physical = max(1, self.stats.physical - decay)
        self.overall = self.stats.overall(self.position)
        self.value = self.market_value()

    def generate_value(self):
        self.value = self.market_value()
        self.wage = round(self.overall * self.overall * 0.003 + random.uniform(0.5, 2.0), 1)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "age": self.age, "position": self.position,
            "nationality": self.nationality, "stats": self.stats.to_dict(),
            "overall": self.overall, "potential": self.potential,
            "morale": self.morale, "fitness": self.fitness,
            "goals_season": self.goals_season, "assists_season": self.assists_season,
            "appearances": self.appearances, "value": self.value, "wage": self.wage,
            "jersey_number": self.jersey_number, "is_injured": self.is_injured,
            "injury_weeks": self.injury_weeks, "id": self.id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Player":
        d["stats"] = PlayerStats.from_dict(d["stats"])
        return cls(**d)


def _real_name_pool(nationality):
    """Return a real footballer full-name pool for a nationality."""
    try:
        from football_sim.world.squads import _pick_pool, GENERIC_NAMES
    except Exception:
        _pick_pool = None
        GENERIC_NAMES = []
    if _pick_pool is not None:
        pool = _pick_pool(nationality)
        if pool:
            return pool
    return GENERIC_NAMES


def generate_player(min_ovr: int = 55, max_ovr: int = 85, age_range: Tuple[int, int] = (17, 33)) -> Player:
    age = random.randint(*age_range)
    position = random.choice(POSITIONS)
    base = random.randint(min_ovr, max_ovr)
    potential = min(99, base + random.randint(0, 15)) if age < 24 else base

    stat_range = (max(1, base - 15), min(99, base + 15))
    stats = PlayerStats(
        pace=random.randint(*stat_range), shooting=random.randint(*stat_range),
        passing=random.randint(*stat_range), dribbling=random.randint(*stat_range),
        defending=random.randint(*stat_range), physical=random.randint(*stat_range),
        goalkeeping=random.randint(10, 30) if position != "GK" else random.randint(60, 95)
    )

    nationality = random.choice(NATIONALITIES)
    name_pool = _real_name_pool(nationality)
    if name_pool:
        name = random.choice(name_pool)
    else:
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

    p = Player(
        name=name,
        age=age, position=position, nationality=nationality,
        stats=stats, potential=potential, jersey_number=random.randint(1, 99),
        id=random.randint(10000, 99999)
    )
    p.overall = p.stats.overall(p.position)
    p.generate_value()
    return p


@dataclass
class Team:
    name: str
    short_name: str
    league: str
    base_rating: int
    budget: float
    players: List[Player] = field(default_factory=list)
    formation: str = "4-3-3"
    play_style: str = "Balanced"
    points: int = 0
    goals_for: int = 0
    goals_against: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    position_in_table: int = 0
    is_user_team: bool = False
    morale_bonus: int = 0

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against

    def team_rating(self) -> int:
        if not self.players:
            return self.base_rating
        top_11 = sorted(self.players, key=lambda p: p.overall, reverse=True)[:11]
        return round(sum(p.overall for p in top_11) / 11)

    def starters(self) -> List[Player]:
        formation_slots = FORMATIONS.get(self.formation, FORMATIONS["4-3-3"])
        starters = []
        used = set()
        for pos, count in formation_slots.items():
            available = [p for p in self.players if p.position == pos and p.id not in used and not p.is_injured]
            available.sort(key=lambda x: x.overall, reverse=True)
            for p in available[:count]:
                starters.append(p)
                used.add(p.id)
        if len(starters) < 11:
            remaining = [p for p in self.players if p.id not in used and not p.is_injured]
            remaining.sort(key=lambda x: x.overall, reverse=True)
            for p in remaining:
                if len(starters) >= 11:
                    break
                starters.append(p)
                used.add(p.id)
        return starters[:11]

    def squad_depth_display(self):
        print_sub_header(f"{self.name} - Squad ({len(self.players)} players)")
        print(f"  {'#':<4} {'Name':<24} {'Pos':<5} {'Age':<5} {'OVR':<5} {'POT':<5} {'Nat':<14} {'Value(M)':<10}")
        print_divider()
        for p in sorted(self.players, key=lambda x: x.overall, reverse=True):
            inj = " [INJ]" if p.is_injured else ""
            print(f"  {p.jersey_number:<4} {p.name:<24} {p.position:<5} {p.age:<5} "
                  f"{p.overall:<5} {p.potential:<5} {p.nationality:<14} {p.value:<10.1f}{inj}")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "short_name": self.short_name, "league": self.league,
            "base_rating": self.base_rating, "budget": self.budget,
            "players": [p.to_dict() for p in self.players],
            "formation": self.formation, "play_style": self.play_style,
            "points": self.points, "goals_for": self.goals_for, "goals_against": self.goals_against,
            "wins": self.wins, "draws": self.draws, "losses": self.losses,
            "is_user_team": self.is_user_team,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Team":
        players_data = d.pop("players", [])
        d.pop("position_in_table", None)
        d.pop("morale_bonus", None)
        t = cls(**d)
        t.players = [Player.from_dict(p) for p in players_data]
        return t


# ──────────────────────────────────────────────
# LEAGUE / SEASON
# ──────────────────────────────────────────────

@dataclass
class LeagueTable:
    name: str
    teams: List[Team] = field(default_factory=list)
    fixtures: List = field(default_factory=list)
    results: List = field(default_factory=list)
    current_week: int = 0
    total_weeks: int = 0
    season: int = 1

    def generate_fixtures(self):
        self.fixtures = []
        team_names = [t.short_name for t in self.teams]
        n = len(team_names)
        if n % 2 != 0:
            team_names.append("BYE")
            n += 1
        schedule = []
        teams_list = list(range(n))
        for _ in range(n - 1):
            week = []
            for i in range(n // 2):
                t1 = teams_list[i]
                t2 = teams_list[n - 1 - i]
                if team_names[t1] != "BYE" and team_names[t2] != "BYE":
                    week.append((team_names[t1], team_names[t2]))
            schedule.append(week)
            teams_list = [teams_list[0]] + [teams_list[-1]] + teams_list[1:-1]
        self.fixtures = schedule
        self.total_weeks = len(schedule)

    def display_table(self):
        sorted_teams = sorted(self.teams, key=lambda t: (t.points, t.goal_difference, t.goals_for), reverse=True)
        for i, t in enumerate(sorted_teams):
            t.position_in_table = i + 1

        print_sub_header(f"{self.name} - Season {self.season} - Week {self.current_week}/{self.total_weeks}")
        header = f"  {'#':<4} {'Team':<22} {'P':<4} {'W':<4} {'D':<4} {'L':<4} {'GF':<5} {'GA':<5} {'GD':<5} {'Pts':<5}"
        print(header)
        print_divider()
        for t in sorted_teams:
            played = t.wins + t.draws + t.losses
            gd = t.goal_difference
            marker = " *" if t.is_user_team else ""
            print(f"  {t.position_in_table:<4} {t.name:<22} {played:<4} {t.wins:<4} {t.draws:<4} "
                  f"{t.losses:<4} {t.goals_for:<5} {t.goals_against:<5} {gd:>+4}  {t.points:<5}{marker}")


def simulate_match(home: Team, away: Team, user_playing: bool = False) -> Tuple[int, int]:
    home_starters = home.starters()
    away_starters = away.starters()
    if not home_starters or not away_starters:
        return 0, 0

    home_attack = sum(p.overall for p in home_starters) / 11
    away_attack = sum(p.overall for p in away_starters) / 11

    home_bonus = 3 if home.is_user_team else 0
    away_bonus = 3 if away.is_user_team else 0

    home_style_mod = {"Attacking": 1.1, "Defensive": 0.9, "Possession": 1.05, "Counter-Attack": 0.95, "Balanced": 1.0}
    away_style_mod = {"Attacking": 1.1, "Defensive": 0.9, "Possession": 1.05, "Counter-Attack": 0.95, "Balanced": 1.0}

    home_strength = home_attack + home_bonus + home_style_mod.get(home.play_style, 1.0) * 5
    away_strength = away_attack + away_bonus + away_style_mod.get(away.play_style, 1.0) * 5

    home_xg = max(0.3, (home_strength / 100) * 2.8 + random.uniform(-0.5, 0.5))
    away_xg = max(0.2, (away_strength / 100) * 2.5 + random.uniform(-0.5, 0.5))

    home_goals = 0
    away_goals = 0

    for _ in range(90):
        if random.random() < home_xg / 90:
            home_goals += 1
        if random.random() < away_xg / 90:
            away_goals += 1

    home.goals_for += home_goals
    home.goals_against += away_goals
    away.goals_for += away_goals
    away.goals_against += home_goals

    if home_goals > away_goals:
        home.wins += 1
        home.points += 3
        away.losses += 1
    elif home_goals < away_goals:
        away.wins += 1
        away.points += 3
        home.losses += 1
    else:
        home.draws += 1
        away.draws += 1
        home.points += 1
        away.points += 1

    return home_goals, away_goals


def play_interactive_match(user_team: Team, opponent: Team) -> Tuple[int, int]:
    user_starters = user_team.starters()
    opp_starters = opponent.starters()
    if not user_starters or not opp_starters:
        return 0, 0

    user_goals = 0
    opp_goals = 0
    user_xg = sum(p.overall for p in user_starters) / 100 * 2.5
    opp_xg = sum(p.overall for p in opp_starters) / 100 * 2.5

    print_header(f"⚽  {user_team.name}  vs  {opponent.name}  ⚽")
    print(f"\n  Formation: {user_team.formation}  |  Style: {user_team.play_style}")
    print()

    events_log = []

    for minute in range(1, 91):
        event_roll = random.random()

        if event_roll < 0.032:
            if random.random() < user_xg / (user_xg + opp_xg):
                scorer = random.choice(user_starters[:5]) if len(user_starters) >= 5 else random.choice(user_starters)
                user_goals += 1
                events_log.append(f"⚽ {minute}' GOAL! {user_team.name}: {scorer.name}")
                print(f"  ⚽ {minute}' GOAL! {user_team.name}: {scorer.name}  ({user_goals}-{opp_goals})")
            else:
                scorer = random.choice(opp_starters[:5]) if len(opp_starters) >= 5 else random.choice(opp_starters)
                opp_goals += 1
                events_log.append(f"⚽ {minute}' GOAL! {opponent.name}: {scorer.name}")
                print(f"  ⚽ {minute}' GOAL! {opponent.name}: {scorer.name}  ({user_goals}-{opp_goals})")

        elif event_roll < 0.045:
            if minute in [45, 90] or (minute > 89):
                extra = random.randint(1, 5)
                print(f"  ⏱  +{extra} minutes of stoppage time")
            else:
                player = random.choice(user_starters)
                if player.position in ["CDM", "CM", "CB"]:
                    if random.random() < 0.4:
                        print(f"  🟨 {minute}' Yellow card: {player.name}")

        if minute == 45:
            print(f"\n  --- HALF TIME: {user_team.name} {user_goals} - {opp_goals} {opponent.name} ---\n")
        if minute == 90:
            print(f"\n  --- FULL TIME: {user_team.name} {user_goals} - {opp_goals} {opponent.name} ---")

        if minute == 60 and user_goals < opp_goals:
            print(f"  📋 {user_team.name} making attacking substitutions...")
        elif minute == 60 and user_goals > opp_goals:
            print(f"  📋 {user_team.name} bringing on fresh legs to hold the lead...")

    user_team.goals_for += user_goals
    user_team.goals_against += opp_goals
    opponent.goals_for += opp_goals
    opponent.goals_against += user_goals

    if user_goals > opp_goals:
        user_team.wins += 1
        user_team.points += 3
        opponent.losses += 1
    elif user_goals < opp_goals:
        opponent.wins += 1
        opponent.points += 3
        user_team.losses += 1
    else:
        user_team.draws += 1
        opponent.draws += 1
        user_team.points += 1
        opponent.points += 1

    return user_goals, opp_goals


# ──────────────────────────────────────────────
# SEASON MANAGER
# ──────────────────────────────────────────────

class SeasonManager:
    def __init__(self):
        self.leagues: Dict[str, LeagueTable] = {}
        self.all_teams: Dict[str, Team] = {}
        self.transfer_market: List[Player] = []
        self.season = 1

    def initialize_leagues(self):
        for league_name, clubs in CLUBS_DATA.items():
            lt = LeagueTable(name=league_name)
            for club in clubs:
                team = Team(
                    name=club["name"], short_name=club["short"], league=league_name,
                    base_rating=club["rating"], budget=club["budget"],
                )
                team.players = self._generate_squad(club["rating"])
                lt.teams.append(team)
                self.all_teams[club["short"]] = team
            lt.generate_fixtures()
            self.leagues[league_name] = lt
        self._populate_transfer_market()

    def _generate_squad(self, team_rating: int) -> List[Player]:
        squad = []
        position_slots = {"GK": 3, "CB": 4, "LB": 2, "RB": 2, "CDM": 2, "CM": 3, "CAM": 2, "LW": 2, "RW": 2, "ST": 3}
        jersey = 1
        for pos, count in position_slots.items():
            for i in range(count):
                min_o = max(50, team_rating - 18 + i * 3)
                max_o = min(95, team_rating + 5)
                if i == 0:
                    min_o = max(60, team_rating - 5)
                age = random.randint(17, 34) if pos != "GK" else random.randint(20, 36)
                p = generate_player(min_ovr=min_o, max_ovr=max_o, age_range=(age, age))
                p.jersey_number = jersey
                jersey += 1
                squad.append(p)
        return squad

    def _populate_transfer_market(self):
        self.transfer_market = []
        for _ in range(30):
            p = generate_player(min_ovr=58, max_ovr=82, age_range=(18, 31))
            self.transfer_market.append(p)

    def simulate_week(self, league_name: str, user_team_short: Optional[str] = None):
        lt = self.leagues[league_name]
        if lt.current_week >= lt.total_weeks:
            return
        week_fixtures = lt.fixtures[lt.current_week]
        results = []
        team_map = {t.short_name: t for t in lt.teams}

        for home_short, away_short in week_fixtures:
            if home_short not in team_map or away_short not in team_map:
                continue
            home = team_map[home_short]
            away = team_map[away_short]
            user_playing = (home_short == user_team_short or away_short == user_team_short)

            if user_playing:
                hg, ag = play_interactive_match(home, away)
            else:
                hg, ag = simulate_match(home, away)

            results.append((home.name, away.name, hg, ag))
            lt.results.append((lt.current_week + 1, home.name, away.name, hg, ag))

        lt.current_week += 1
        return results

    def get_standings(self, league_name: str) -> LeagueTable:
        return self.leagues[league_name]

    def end_season(self):
        self.season += 1
        for league_name, lt in self.leagues.items():
            for team in lt.teams:
                team.points = 0
                team.wins = 0
                team.draws = 0
                team.losses = 0
                team.goals_for = 0
                team.goals_against = 0
                for p in team.players:
                    p.goals_season = 0
                    p.assists_season = 0
                    p.appearances = 0
                for p in team.players:
                    p.age_up()
                    if p.is_injured:
                        p.injury_weeks -= 1
                        if p.injury_weeks <= 0:
                            p.is_injured = False
                            p.injury_weeks = 0
                    p.fitness = min(100, p.fitness + random.randint(10, 30))
                injured_count = sum(1 for p in team.players if p.is_injured)
                if injured_count < 2 and len(team.players) < 28:
                    new_p = generate_player(
                        min_ovr=max(50, team.base_rating - 20),
                        max_ovr=min(90, team.base_rating + 5),
                        age_range=(17, 22)
                    )
                    team.players.append(new_p)
            lt.season = self.season
            lt.current_week = 0
            lt.generate_fixtures()
            lt.results = []

        self._populate_transfer_market()
        for _ in range(15):
            self.transfer_market.append(generate_player(min_ovr=60, max_ovr=83, age_range=(18, 28)))

    def display_transfer_market(self, budget: float = 999, min_ovr: int = 0):
        print_sub_header("Transfer Market")
        available = [p for p in self.transfer_market if p.overall >= min_ovr]
        available.sort(key=lambda x: x.overall, reverse=True)
        print(f"  {'#':<4} {'Name':<24} {'Pos':<5} {'Age':<5} {'OVR':<5} {'Nat':<14} {'Value(M)':<10}")
        print_divider()
        for i, p in enumerate(available[:20], 1):
            afford = "  ✓" if p.value <= budget else ""
            print(f"  {i:<4} {p.name:<24} {p.position:<5} {p.age:<5} "
                  f"{p.overall:<5} {p.nationality:<14} {p.value:<10.1f}{afford}")
        return available


# ──────────────────────────────────────────────
# CAREER MODE
# ──────────────────────────────────────────────

class CareerMode:
    def __init__(self):
        self.player: Optional[Player] = None
        self.club: Optional[Team] = None
        self.season_manager = SeasonManager()
        self.career_week = 0
        self.career_season = 1
        self.reputation = 30
        self.career_stats = {"goals": 0, "assists": 0, "appearances": 0, "trophies": []}
        self.national_team_caps = 0
        self.national_team_goals = 0
        self.contract_years_left = 3
        self.salary = 0.0
        self.savings = 0.0

    def setup(self):
        clear_screen()
        print_header("⚽ Career Mode - Create Your Player")
        name = prompt_input("Player Name", "Carlos Rodriguez")
        print("\n  Positions:")
        for i, pos in enumerate(POSITIONS, 1):
            print(f"    [{i}] {pos} - {POSITION_NAMES[pos]}")
        pos_idx = prompt_choice(POSITIONS, "Choose your position") 
        position = POSITIONS[pos_idx]
        nationality = prompt_input("Nationality", random.choice(NATIONALITIES))

        print("\n  Choose your starting ability:")
        choice = prompt_choice(["Bronze (OVR 55-62)", "Silver (OVR 63-70)", "Gold (OVR 71-78)", "Star (OVR 79-85)"])
        ovr_ranges = [(55, 62), (63, 70), (71, 78), (79, 85)]
        min_o, max_o = ovr_ranges[choice]

        print("\n  Choose your potential:")
        choice2 = prompt_choice(["Modest (+3-5)", "Good (+6-10)", "World Class (+11-15)", "Legendary (+16-20)"])
        pot_bonuses = [(3, 5), (6, 10), (11, 15), (16, 20)]
        pb = pot_bonuses[choice2]

        self.player = generate_player(min_ovr=min_o, max_ovr=max_o, age_range=(17, 19))
        self.player.name = name
        self.player.position = position
        self.player.nationality = nationality
        self.player.potential = self.player.overall + random.randint(*pb)
        self.player.age = random.randint(17, 19)
        self.player.jersey_number = random.randint(1, 30)
        self.player.generate_value()
        self.salary = round(self.player.wage * 0.3, 1)

        self.season_manager.initialize_leagues()
        self._assign_to_club()

    def _assign_to_club(self):
        league = random.choice(LEAGUE_NAMES)
        teams = self.season_manager.leagues[league].teams
        suitable = [t for t in teams if abs(t.team_rating() - self.player.overall) < 12]
        if not suitable:
            suitable = teams
        club = random.choice(suitable)
        self.club = club
        club.players.append(self.player)
        club.is_user_team = True
        club.budget = round(club.budget * 1.1, 1)

    def _display_player_card(self):
        p = self.player
        print_sub_header(f"Player Card - {p.name}")
        print(f"  Name:         {p.name}")
        print(f"  Age:          {p.age}")
        print(f"  Nationality:  {p.nationality}")
        print(f"  Position:     {p.position} ({POSITION_NAMES[p.position]})")
        print(f"  Club:         {self.club.name}")
        print(f"  Overall:      {p.overall}  {overall_color(p.overall)}")
        print(f"  Potential:    {p.potential}  {overall_color(p.potential)}")
        print(f"  Reputation:   {self.reputation}/100")
        print(f"\n  Stats:")
        print(f"    Pace:       {stat_bar(p.stats.pace)}")
        print(f"    Shooting:   {stat_bar(p.stats.shooting)}")
        print(f"    Passing:    {stat_bar(p.stats.passing)}")
        print(f"    Dribbling:  {stat_bar(p.stats.dribbling)}")
        print(f"    Defending:  {stat_bar(p.stats.defending)}")
        print(f"    Physical:   {stat_bar(p.stats.physical)}")
        if p.position == "GK":
            print(f"    Goalkeeping:{stat_bar(p.stats.goalkeeping)}")
        print(f"\n  Season: {p.appearances} apps, {p.goals_season} goals, {p.assists_season} assists")
        print(f"  Career: {self.career_stats['appearances']} apps, {self.career_stats['goals']} goals, {self.career_stats['assists']} assists")
        print(f"  National Team: {self.national_team_caps} caps, {self.national_team_goals} goals")
        print(f"  Contract: {self.contract_years_left} years left | Salary: {self.salary}M/week")
        print(f"  Fitness: {stat_bar(p.fitness, length=15)}  Morale: {stat_bar(p.morale, length=15)}")

    def _train_menu(self):
        print_sub_header("Training")
        options = ["Train Pace", "Train Shooting", "Train Passing", "Train Dribbling",
                   "Train Defending", "Train Physical", "Random Training", "Back"]
        choice = prompt_choice(options)
        if choice == 7:
            return
        attrs = ["pace", "shooting", "passing", "dribbling", "defending", "physical"]
        focus = "random" if choice == 6 else attrs[choice]
        result = self.player.train(focus)
        print(f"\n  {result}")
        self.player.fitness = max(1, self.player.fitness - random.randint(3, 8))
        input("\n  Press Enter to continue...")

    def _rest_menu(self):
        self.player.fitness = min(100, self.player.fitness + random.randint(15, 30))
        self.player.morale = min(100, self.player.morale + random.randint(3, 8))
        print(f"\n  You rested this week. Fitness restored to {self.player.fitness}.")
        input("  Press Enter to continue...")

    def _view_league_table(self):
        league = self.club.league
        lt = self.season_manager.get_standings(league)
        lt.display_table()
        input("\n  Press Enter to continue...")

    def _view_transfer_market(self):
        available = self.season_manager.display_transfer_market(budget=self.savings)
        print(f"\n  Your savings: {self.savings:.1f}M")
        choice = prompt_input("Enter player # to request transfer (or blank to go back)")
        if choice:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(available):
                    target_player = available[idx]
                    print(f"\n  {target_player.name} ({target_player.position}, OVR {target_player.overall}) - Value: {target_player.value}M")
                    if self.reputation < 40:
                        print("  Your reputation is too low for top players to consider joining.")
                    elif target_player.value > self.savings:
                        print("  You don't have enough savings for the signing bonus.")
                    else:
                        print(f"  Transfer fee: ~{target_player.value * 0.5:.1f}M + signing bonus of {target_player.value:.1f}M")
                        if prompt_yn("  Proceed with transfer request?"):
                            self.savings -= target_player.value
                            self.reputation = min(100, self.reputation + 5)
                            print(f"  {target_player.name} has been added to {self.club.name}!")
                            self.club.players.append(target_player)
            except ValueError:
                pass
        input("  Press Enter to continue...")

    def _weekly_match(self):
        league = self.club.league
        lt = self.season_manager.get_standings(league)
        if lt.current_week >= lt.total_weeks:
            print("\n  Season is over!")
            input("  Press Enter to continue...")
            return

        team_map = {t.short_name: t for t in lt.teams}
        fixture = lt.fixtures[lt.current_week]
        opponent = None
        is_home = False
        for home_s, away_s in fixture:
            if home_s == self.club.short_name:
                opponent = team_map.get(away_s)
                is_home = True
            elif away_s == self.club.short_name:
                opponent = team_map.get(home_s)
                is_home = False

        if not opponent:
            print("\n  No match this week (bye).")
            input("  Press Enter to continue...")
            return

        if self.player.is_injured:
            print(f"\n  {self.player.name} is injured for {self.player.injury_weeks} more weeks. You can only watch.")
            input("  Press Enter to watch the match...")
            hg, ag = simulate_match(self.club, opponent)
            print(f"\n  Result: {self.club.name} {hg} - {ag} {opponent.name}")
            self.player.injury_weeks = max(0, self.player.injury_weeks - 1)
            if self.player.injury_weeks <= 0:
                self.player.is_injured = False
                print(f"  {self.player.name} has recovered from injury!")
            input("  Press Enter to continue...")
            return

        if self.player.fitness < 30:
            print(f"\n  {self.player.name} is too fatigued (Fitness: {self.player.fitness}). You should rest.")
            if not prompt_yn("  Play anyway? (risk of injury)"):
                return

        venue = "Home" if is_home else "Away"
        print(f"\n  Matchday! {self.club.name} vs {opponent.name} ({venue})")
        print(f"  Your fitness: {self.player.fitness}  |  Formation: {self.club.formation}")

        input("\n  Press Enter to start the match...")

        if is_home:
            hg, ag = play_interactive_match(self.club, opponent)
        else:
            ag, hg = play_interactive_match(opponent, self.club)

        self.player.appearances += 1
        self.career_stats["appearances"] += 1
        self.player.fitness = max(1, self.player.fitness - random.randint(8, 18))

        if hg > ag:
            self.reputation = min(100, self.reputation + random.randint(1, 3))
            self.player.morale = min(100, self.player.morale + random.randint(3, 7))
        elif hg < ag:
            self.reputation = max(0, self.reputation - random.randint(1, 2))
            self.player.morale = max(0, self.player.morale - random.randint(2, 5))

        perf = random.random()
        if perf < 0.15:
            self.player.goals_season += 1
            self.career_stats["goals"] += 1
            print(f"\n  🎉 You scored a goal!")
        elif perf < 0.30:
            self.player.assists_season += 1
            self.career_stats["assists"] += 1
            print(f"\n  🎯 You made an assist!")
        else:
            print(f"\n  You played a solid match.")

        if random.random() < 0.05:
            self.player.is_injured = True
            self.player.injury_weeks = random.randint(2, 8)
            print(f"\n  😰 You got injured! Out for {self.player.injury_weeks} weeks.")

        input("  Press Enter to continue...")

    def _international_callup(self):
        if self.reputation >= 50 and random.random() < 0.15:
            print(f"\n  🌍 INTERNATIONAL CALLUP! {self.player.nationality} national team wants you!")
            self.national_team_caps += 1
            if random.random() < 0.2:
                self.national_team_goals += 1
                print(f"  ⚽ You scored for your national team! ({self.national_team_caps} caps, {self.national_team_goals} goals)")
            else:
                print(f"  You played well for your country. ({self.national_team_caps} caps)")

    def _end_of_week(self):
        self.career_week += 1
        self.savings += self.salary
        if random.random() < 0.3:
            self._international_callup()
        if random.random() < 0.08:
            change = random.randint(1, 5)
            self.player.morale = max(0, min(100, self.player.morale + random.choice([-1, 1]) * change))

    def _change_club_menu(self):
        print_sub_header("Transfer Request")
        print("  You can request to move to another club.")
        print(f"  Your current reputation: {self.reputation}/100")
        all_teams = []
        for league_name, lt in self.season_manager.leagues.items():
            for t in lt.teams:
                if t.short_name != self.club.short_name:
                    diff = abs(t.team_rating() - self.player.overall)
                    all_teams.append((t, diff))
        all_teams.sort(key=lambda x: x[1])
        print(f"\n  {'#':<4} {'Team':<24} {'League':<18} {'Rating':<8} {'Difficulty'}")
        print_divider()
        display = all_teams[:15]
        for i, (t, diff) in enumerate(display, 1):
            diff_str = "Easy" if diff < 5 else "Good Fit" if diff < 10 else "Challenging" if diff < 15 else "Hard"
            print(f"  {i:<4} {t.name:<24} {t.league:<18} {t.team_rating():<8} {diff_str}")
        choice = prompt_input("\nEnter team # to request transfer (or blank to cancel)")
        if choice:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(display):
                    new_team, diff = display[idx]
                    if self.reputation < 30 and diff < -5:
                        print("  Your reputation is too low for this move.")
                    else:
                        fee = self.player.value * 0.3
                        print(f"\n  Transfer to {new_team.name} for a fee of {fee:.1f}M?")
                        if prompt_yn("  Confirm?"):
                            self.club.players = [p for p in self.club.players if p.id != self.player.id]
                            self.club.is_user_team = False
                            self.club = new_team
                            new_team.players.append(self.player)
                            new_team.is_user_team = True
                            self.reputation = max(0, self.reputation - 5)
                            self.savings += fee
                            print(f"  Welcome to {new_team.name}!")
            except ValueError:
                pass
        input("  Press Enter to continue...")

    def _end_season_summary(self):
        print_header(f"End of Season {self.career_season}")
        league = self.club.league
        lt = self.season_manager.get_standings(league)
        lt.display_table()
        print(f"\n  Your season stats:")
        print(f"    Appearances: {self.player.appearances}")
        print(f"    Goals:       {self.player.goals_season}")
        print(f"    Assists:     {self.player.assists_season}")
        print(f"    Overall:     {self.player.overall}")

        champion = sorted(lt.teams, key=lambda t: (t.points, t.goal_difference), reverse=True)[0]
        print(f"\n  🏆 League Champion: {champion.name}")
        if champion.short_name == self.club.short_name:
            print(f"  🎉 YOU WON THE LEAGUE!")
            self.career_stats["trophies"].append(f"League Title ({self.career_season})")
            self.reputation = min(100, self.reputation + 15)
        elif champion.position_in_table <= 4:
            print(f"  Your club finished {champion.position_in_table}th.")

        self.contract_years_left = max(0, self.contract_years_left - 1)
        if self.contract_years_left == 0:
            print(f"\n  ⚠  Your contract has expired! You need to negotiate a new one.")
            new_wage = round(self.salary * random.uniform(0.8, 1.5), 1)
            if prompt_yn(f"  Accept new contract at {new_wage}M/week for 3 years?"):
                self.salary = new_wage
                self.contract_years_left = 3
            else:
                self.salary = round(self.salary * 0.7, 1)
                self.contract_years_left = 2
                print(f"  You signed a reduced contract: {self.salary}M/week for 2 years.")

        if self.player.age >= 35:
            print(f"\n  You are {self.player.age} years old. Time to think about retirement...")
            if prompt_yn("  Retire from professional football?"):
                return False

        self.season_manager.end_season()
        self.career_season += 1
        input("\n  Press Enter to continue...")
        return True

    def run(self):
        self.setup()
        running = True
        while running:
            clear_screen()
            print_header(f"Career Mode - Season {self.career_season}")
            print(f"  {self.player.name} | {self.club.name} | {self.club.league}")
            print(f"  Week {self.season_manager.leagues[self.club.league].current_week}/"
                  f"{self.season_manager.leagues[self.club.league].total_weeks}")
            print(f"  Reputation: {self.reputation} | Savings: {self.savings:.1f}M")
            if self.player.is_injured:
                print(f"  ⚠ INJURED - {self.player.injury_weeks} weeks remaining")
            print()

            options = [
                "Player Card",
                "Play Weekly Match",
                "Train",
                "Rest",
                "View League Table",
                "Transfer Market",
                "Request Transfer",
                "End Week (Advance)",
                "End Season",
                "Save & Quit",
            ]
            choice = prompt_choice(options)

            if choice == 0:
                self._display_player_card()
                input("\n  Press Enter to continue...")
            elif choice == 1:
                self._weekly_match()
                self._end_of_week()
            elif choice == 2:
                self._train_menu()
            elif choice == 3:
                self._rest_menu()
            elif choice == 4:
                self._view_league_table()
            elif choice == 5:
                self._view_transfer_market()
            elif choice == 6:
                self._change_club_menu()
            elif choice == 7:
                self._end_of_week()
            elif choice == 8:
                running = self._end_season_summary()
            elif choice == 9:
                self._save_game()
                print("  Game saved. Goodbye!")
                return

    def _save_game(self):
        try:
            data = {
                "player": self.player.to_dict(),
                "club_short": self.club.short_name,
                "career_week": self.career_week,
                "career_season": self.career_season,
                "reputation": self.reputation,
                "career_stats": self.career_stats,
                "national_team_caps": self.national_team_caps,
                "national_team_goals": self.national_team_goals,
                "contract_years_left": self.contract_years_left,
                "salary": self.salary,
                "savings": self.savings,
            }
            with open("career_save.json", "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"  Save failed: {e}")


# ──────────────────────────────────────────────
# MANAGER MODE
# ──────────────────────────────────────────────

class ManagerMode:
    def __init__(self):
        self.manager_name = ""
        self.team: Optional[Team] = None
        self.season_manager = SeasonManager()
        self.season = 1
        self.reputation = 50
        self.wage = 5.0
        self.savings = 0.0
        self.trophy_cabinet = []
        self.transfer_budget = 0.0
        self.weekly_schedule = []

    def setup(self):
        clear_screen()
        print_header("⚽ Manager Mode - Start Your Career")
        self.manager_name = prompt_input("Manager Name", "John Smith")
        self.season_manager.initialize_leagues()

        print("\n  Choose your starting league:")
        league_idx = prompt_choice(LEAGUE_NAMES)
        league_name = LEAGUE_NAMES[league_idx]
        lt = self.season_manager.get_standings(league_name)

        print(f"\n  Choose your team in {league_name}:")
        team_options = [f"{t.name} (Rating: {t.team_rating()})" for t in lt.teams]
        team_idx = prompt_choice(team_options)
        self.team = lt.teams[team_idx]
        self.team.is_user_team = True
        self.transfer_budget = self.team.budget * 0.4
        self.team.formation = "4-3-3"
        self.team.play_style = "Balanced"

    def _manager_card(self):
        print_sub_header(f"Manager: {self.manager_name}")
        print(f"  Club:          {self.team.name}")
        print(f"  League:        {self.team.league}")
        print(f"  Formation:     {self.team.formation}")
        print(f"  Play Style:    {self.team.play_style}")
        print(f"  Reputation:    {self.reputation}/100")
        print(f"  Season Wage:   {self.wage}M/week")
        print(f"  Savings:       {self.savings:.1f}M")
        print(f"  Transfer Budget: {self.transfer_budget:.1f}M")
        print(f"  Squad Size:    {len(self.team.players)}")
        print(f"  Trophies:      {', '.join(self.trophy_cabinet) if self.trophy_cabinet else 'None yet'}")

    def _squad_view(self):
        self.team.squad_depth_display()
        input("\n  Press Enter to continue...")

    def _tactics_menu(self):
        print_sub_header("Tactics Board")
        print(f"\n  Current Formation: {self.team.formation}")
        print(f"  Current Style:     {self.team.play_style}\n")

        print("  Formations:")
        for i, f in enumerate(FORMATIONS.keys(), 1):
            print(f"    [{i}] {f}")
        print()
        print("  Play Styles:")
        for i, s in enumerate(PLAY_STYLES, len(FORMATIONS) + 1):
            print(f"    [{i}] {s}")
        print(f"    [{len(FORMATIONS) + len(PLAY_STYLES) + 1}] Back")

        choice = prompt_choice(PLAY_STYLES + ["Back"] + ["Back2"], "Choose formation or style")
        formations_list = list(FORMATIONS.keys())
        if choice < len(formations_list):
            self.team.formation = formations_list[choice]
            print(f"\n  Formation changed to {self.team.formation}")
        elif choice < len(formations_list) + len(PLAY_STYLES):
            style_idx = choice - len(formations_list)
            self.team.play_style = PLAY_STYLES[style_idx]
            print(f"\n  Play style changed to {self.team.play_style}")
        input("  Press Enter to continue...")

    def _training_menu(self):
        print_sub_header("Team Training Session")
        options = ["Fitness Training", "Tactical Drill", "Set Piece Practice", "Scrimmage Match",
                   "Individual Coaching", "Rest Day", "Back"]
        choice = prompt_choice(options)

        if choice == 0:
            for p in self.team.players:
                p.fitness = min(100, p.fitness + random.randint(5, 15))
            print("  Team fitness improved!")
        elif choice == 1:
            for p in self.team.players:
                if random.random() < 0.4:
                    attrs = ["defending", "passing"]
                    attr = random.choice(attrs)
                    cur = getattr(p.stats, attr)
                    if cur < 99:
                        setattr(p.stats, attr, min(99, cur + random.randint(1, 2)))
                        p.overall = p.stats.overall(p.position)
            print("  Tactical training complete. Some players improved!")
        elif choice == 2:
            for p in self.team.players:
                if p.position in ["ST", "CAM", "CM"]:
                    if random.random() < 0.3:
                        p.stats.shooting = min(99, p.stats.shooting + random.randint(1, 2))
                        p.overall = p.stats.overall(p.position)
            print("  Set piece practice done!")
        elif choice == 3:
            for p in self.team.players:
                p.fitness = max(1, p.fitness - random.randint(3, 8))
                if random.random() < 0.25:
                    attr = random.choice(["pace", "shooting", "passing", "dribbling"])
                    cur = getattr(p.stats, attr)
                    if cur < 99:
                        setattr(p.stats, attr, min(99, cur + 1))
                        p.overall = p.stats.overall(p.position)
            print("  Scrimmage played! Some improvement, but fitness dropped.")
        elif choice == 4:
            player_names = [f"{p.name} ({p.position})" for p in self.team.players[:10]]
            idx = prompt_choice(player_names + ["Cancel"], "Select player for individual coaching")
            if idx < len(self.team.players):
                p = self.team.players[idx]
                attr = random.choice(["pace", "shooting", "passing", "dribbling", "defending", "physical"])
                cur = getattr(p.stats, attr)
                gain = random.randint(1, 3)
                setattr(p.stats, attr, min(99, cur + gain))
                p.overall = p.stats.overall(p.position)
                print(f"  {p.name} improved {attr.title()} by {gain}!")
        elif choice == 5:
            for p in self.team.players:
                p.fitness = min(100, p.fitness + random.randint(10, 25))
                if p.is_injured and random.random() < 0.5:
                    p.is_injured = False
                    p.injury_weeks = 0
                    print(f"  {p.name} recovered from injury!")
            print("  Rest day complete.")

        input("  Press Enter to continue...")

    def _transfer_market_view(self):
        print_sub_header(f"Transfer Market (Budget: {self.transfer_budget:.1f}M)")
        available = self.season_manager.display_transfer_market(budget=self.transfer_budget, min_ovr=55)
        print(f"\n  Buy a player:")
        choice = prompt_input("Enter player # to sign (or blank to go back)")
        if choice:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(available):
                    target = available[idx]
                    fee = target.value * 0.8
                    print(f"\n  {target.name} ({target.position}, OVR {target.overall})")
                    print(f"  Transfer fee: {fee:.1f}M  |  Your budget: {self.transfer_budget:.1f}M")
                    if fee > self.transfer_budget:
                        print("  Insufficient budget!")
                    else:
                        if prompt_yn("  Complete transfer?"):
                            self.transfer_budget -= fee
                            self.season_manager.transfer_market = [
                                p for p in self.season_manager.transfer_market if p.id != target.id
                            ]
                            self.team.players.append(target)
                            print(f"  {target.name} signed! Welcome to {self.team.name}!")
            except ValueError:
                pass
        input("  Press Enter to continue...")

    def _sell_player_menu(self):
        print_sub_header("Sell / Release Players")
        print(f"  {'#':<4} {'Name':<24} {'Pos':<5} {'OVR':<5} {'Age':<5} {'Value(M)':<10}")
        print_divider()
        for i, p in enumerate(self.team.players, 1):
            print(f"  {i:<4} {p.name:<24} {p.position:<5} {p.overall:<5} {p.age:<5} {p.value:<10.1f}")
        choice = prompt_input("\nEnter player # to sell (or blank to go back)")
        if choice:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(self.team.players):
                    target = self.team.players[idx]
                    sale_price = target.value * 0.6
                    print(f"\n  Sell {target.name} for {sale_price:.1f}M?")
                    if prompt_yn("  Confirm sale?"):
                        self.transfer_budget += sale_price
                        self.team.players.remove(target)
                        self.season_manager.transfer_market.append(target)
                        print(f"  {target.name} sold for {sale_price:.1f}M!")
                        if len(self.team.players) < 14:
                            print("  Warning: Squad is getting thin!")
            except ValueError:
                pass
        input("  Press Enter to continue...")

    def _weekly_match(self):
        lt = self.season_manager.get_standings(self.team.league)
        if lt.current_week >= lt.total_weeks:
            print("\n  Season is over!")
            input("  Press Enter to continue...")
            return

        team_map = {t.short_name: t for t in lt.teams}
        fixture = lt.fixtures[lt.current_week]
        opponent = None
        is_home = False
        for home_s, away_s in fixture:
            if home_s == self.team.short_name:
                opponent = team_map.get(away_s)
                is_home = True
            elif away_s == self.team.short_name:
                opponent = team_map.get(home_s)
                is_home = False

        if not opponent:
            print("\n  No match this week.")
            input("  Press Enter to continue...")
            return

        venue = "Home" if is_home else "Away"
        print(f"\n  Matchday! {self.team.name} ({'H' if is_home else 'A'}) vs {opponent.name}")
        print(f"  Formation: {self.team.formation} | Style: {self.team.play_style}")
        print(f"  Team Rating: {self.team.team_rating()} vs {opponent.team_rating()}")

        starters = self.team.starters()
        print(f"\n  Your Starting XI:")
        for i, p in enumerate(starters, 1):
            inj = " [INJ]" if p.is_injured else ""
            print(f"    {i}. {p.name} ({p.position}) - OVR {p.overall}{inj}")

        print(f"\n  Options during match:")
        match_options = ["Play normal", "Go attacking", "Park the bus", "Make a sub", "Watch sim"]
        mc = prompt_choice(match_options)

        if mc == 1:
            self.team.play_style = "Attacking"
            print("  Manager shouts: ATTACK! ATTACK! ATTACK!")
        elif mc == 2:
            self.team.play_style = "Defensive"
            print("  Manager orders: DEFEND! DEFEND!")
        elif mc == 3:
            if len(starters) >= 2:
                sub_options = [f"{p.name} ({p.position})" for p in self.team.players if p.id not in [s.id for s in starters]]
                if sub_options:
                    si = prompt_choice(sub_options[:5] + ["Cancel"])
                    if si < len(sub_options):
                        out = starters[-1] if starters else None
                        bench = [p for p in self.team.players if p.id not in [s.id for s in starters]]
                        if bench and si < len(bench):
                            new_p = bench[si]
                            print(f"  Substitution: {new_p.name} comes on!")

        print()
        input("  Press Enter to start the match...")

        if is_home:
            hg, ag = play_interactive_match(self.team, opponent)
        else:
            ag, hg = play_interactive_match(opponent, self.team)

        self.team.play_style = "Balanced"

        if hg > ag:
            self.reputation = min(100, self.reputation + random.randint(2, 5))
            self.team.morale_bonus = min(10, self.team.morale_bonus + 1)
            print(f"\n  Great win! Your reputation grows.")
        elif hg < ag:
            self.reputation = max(0, self.reputation - random.randint(1, 4))
            self.team.morale_bonus = max(-5, self.team.morale_bonus - 1)
            print(f"\n  Tough loss. Pressure mounts.")
        else:
            print(f"\n  A draw. Not bad.")

        self.savings += self.wage
        input("  Press Enter to continue...")

    def _sim_week(self):
        league = self.team.league
        lt = self.season_manager.get_standings(league)
        if lt.current_week >= lt.total_weeks:
            print("\n  Season is over!")
            input("  Press Enter to continue...")
            return

        results = self.season_manager.simulate_week(league, user_team_short=None)
        if results:
            print_sub_header(f"Week {lt.current_week} Results")
            for home, away, hg, ag in results:
                marker = ""
                if home == self.team.name or away == self.team.name:
                    marker = " ◄"
                print(f"  {home} {hg} - {ag} {away}{marker}")
        input("\n  Press Enter to continue...")

    def _league_table(self):
        lt = self.season_manager.get_standings(self.team.league)
        lt.display_table()
        input("\n  Press Enter to continue...")

    def _end_season(self):
        print_header(f"End of Season {self.season}")
        lt = self.season_manager.get_standings(self.team.league)
        lt.display_table()

        sorted_teams = sorted(lt.teams, key=lambda t: (t.points, t.goal_difference), reverse=True)
        champion = sorted_teams[0]

        print(f"\n  🏆 Champion: {champion.name}")
        if champion.short_name == self.team.short_name:
            print(f"  🎉 YOU WON THE LEAGUE!")
            self.trophy_cabinet.append(f"League Title (Season {self.season})")
            self.reputation = min(100, self.reputation + 20)
        else:
            user_pos = next((i+1 for i, t in enumerate(sorted_teams) if t.short_name == self.team.short_name), "N/A")
            print(f"  Your club finished: {user_pos}")
            if isinstance(user_pos, int) and user_pos <= 3:
                self.reputation = min(100, self.reputation + 5)

        for team in lt.teams:
            for p in team.players:
                p.goals_season = 0
                p.assists_season = 0
                p.appearances = 0
                p.age_up()
                if p.is_injured:
                    p.injury_weeks -= 1
                    if p.injury_weeks <= 0:
                        p.is_injured = False
                        p.injury_weeks = 0
                p.fitness = min(100, p.fitness + random.randint(10, 30))

        self.season_manager.end_season()
        self.season += 1

        print(f"\n  Season {self.season} begins!")
        print(f"  New transfer budget: {self.transfer_budget:.1f}M")
        input("\n  Press Enter to continue...")

    def _run_week(self):
        clear_screen()
        lt = self.season_manager.get_standings(self.team.league)
        print_header(f"Manager Mode - Season {self.season} - Week {lt.current_week + 1}/{lt.total_weeks}")
        print(f"  Manager: {self.manager_name} | Club: {self.team.name}")
        print(f"  Formation: {self.team.formation} | Style: {self.team.play_style}")
        print(f"  Budget: {self.transfer_budget:.1f}M | Reputation: {self.reputation}")
        injured = [p for p in self.team.players if p.is_injured]
        if injured:
            print(f"  Injured players: {', '.join(p.name for p in injured)}")
        print()

        options = [
            "Play Next Match",
            "Simulate Other Matches",
            "View League Table",
            "Squad Management",
            "Tactics",
            "Training",
            "Transfer Market (Buy)",
            "Sell / Release Players",
            "Manager Profile",
            "End Season",
            "Save & Quit",
        ]
        choice = prompt_choice(options)

        if choice == 0:
            self._weekly_match()
        elif choice == 1:
            self._sim_week()
        elif choice == 2:
            self._league_table()
        elif choice == 3:
            self._squad_view()
        elif choice == 4:
            self._tactics_menu()
        elif choice == 5:
            self._training_menu()
        elif choice == 6:
            self._transfer_market_view()
        elif choice == 7:
            self._sell_player_menu()
        elif choice == 8:
            self._manager_card()
            input("\n  Press Enter to continue...")
        elif choice == 9:
            self._end_season()
        elif choice == 10:
            self._save_game()
            print("  Game saved. Goodbye!")
            return False
        return True

    def run(self):
        self.setup()
        running = True
        while running:
            running = self._run_week()

    def _save_game(self):
        try:
            data = {
                "manager_name": self.manager_name,
                "team_short": self.team.short_name,
                "season": self.season,
                "reputation": self.reputation,
                "wage": self.wage,
                "savings": self.savings,
                "trophy_cabinet": self.trophy_cabinet,
                "transfer_budget": self.transfer_budget,
            }
            with open("manager_save.json", "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"  Save failed: {e}")


# ──────────────────────────────────────────────
# MAIN MENU
# ──────────────────────────────────────────────

def main():
    while True:
        clear_screen()
        print()
        print_centered("╔══════════════════════════════════════════════╗")
        print_centered("║                                              ║")
        print_centered("║           ⚽  SOCCER LEGEND  ⚽             ║")
        print_centered("║                                              ║")
        print_centered("║          The Ultimate Soccer Game            ║")
        print_centered("║                                              ║")
        print_centered("╚══════════════════════════════════════════════╝")
        print()
        print_centered("── Main Menu ──")
        print()

        options = [
            "Career Mode - Rise from academy to legend",
            "Manager Mode - Build a dynasty from the dugout",
            "Quick Match - Jump into a one-off game",
            "Credits",
            "Quit",
        ]

        for i, opt in enumerate(options, 1):
            print_centered(f"  [{i}] {opt}")
        print()

        try:
            choice = int(input("  Select mode (1-5): "))
        except (ValueError, EOFError):
            continue

        if choice == 1:
            career = CareerMode()
            career.run()
        elif choice == 2:
            manager = ManagerMode()
            manager.run()
        elif choice == 3:
            quick_match()
        elif choice == 4:
            show_credits()
        elif choice == 5:
            print("\n  Thanks for playing Soccer Legend!\n")
            break


def quick_match():
    clear_screen()
    print_header("Quick Match")
    league = random.choice(LEAGUE_NAMES)
    teams = CLUBS_DATA[league]
    t1_data, t2_data = random.sample(teams, 2)

    t1 = Team(name=t1_data["name"], short_name=t1_data["short"], league=league,
              base_rating=t1_data["rating"], budget=t1_data["budget"])
    t2 = Team(name=t2_data["name"], short_name=t2_data["short"], league=league,
              base_rating=t2_data["rating"], budget=t2_data["budget"])

    sm = SeasonManager()
    t1.players = sm._generate_squad(t1_data["rating"])
    t2.players = sm._generate_squad(t2_data["rating"])

    print(f"\n  {t1.name} (Rating: {t1.team_rating()})")
    print(f"  vs")
    print(f"  {t2.name} (Rating: {t2.team_rating()})")

    options = [f"Play as {t1.name}", f"Play as {t2.name}", "Simulate (CPU vs CPU)"]
    choice = prompt_choice(options)

    if choice == 0:
        t1.is_user_team = True
        hg, ag = play_interactive_match(t1, t2)
    elif choice == 1:
        t2.is_user_team = True
        hg, ag = play_interactive_match(t2, t1)
        hg, ag = ag, hg
    else:
        hg, ag = simulate_match(t1, t2)

    print(f"\n  Final: {t1.name} {hg} - {ag} {t2.name}")
    input("\n  Press Enter to continue...")


def show_credits():
    clear_screen()
    print_header("Credits")
    print()
    print_centered("SOCCER LEGEND")
    print_centered("A Python Soccer Simulation Game")
    print()
    print_centered("Features:")
    print_centered("- Career Mode with player progression")
    print_centered("- Manager Mode with tactics & transfers")
    print_centered("- Full league system with promotion/relegation")
    print_centered("- Interactive match simulation")
    print_centered("- Transfer market & squad management")
    print_centered("- International callups")
    print_centered("- Training & development system")
    print()
    print_centered("Built with Python")
    print()
    input("  Press Enter to return to main menu...")


if __name__ == "__main__":
    main()
