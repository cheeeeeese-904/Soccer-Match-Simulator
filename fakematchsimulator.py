import random
import numpy as np
from scipy.stats import poisson
from collections import Counter
from tabulate import tabulate

# ---------- TEAM CLASS ----------
class Team:
    def __init__(self, name, attack, defense, home_boost=1.0):
        self.name = name
        self.base_attack = attack
        self.base_defense = defense
        self.current_attack = attack
        self.current_defense = defense
        self.home_boost = home_boost
        self.goals = 0
        self.cards = []          # list of ("yellow"/"red", minute)
        self.fatigue = 1.0       # 1.0 = full
        self.day_form = random.uniform(0.95, 1.05)
        # Season stats
        self.points = 0
        self.gf = 0
        self.ga = 0
        self.wins = self.draws = self.losses = 0

    def reset_match(self):
        self.goals = 0
        self.cards = []
        self.fatigue = 1.0
        self.current_attack = self.base_attack
        self.current_defense = self.base_defense

    def apply_home_advantage(self, is_home):
        if is_home:
            self.current_attack = self.base_attack * 1.12 * self.day_form
            self.current_defense = self.base_defense * 0.90 * self.day_form
        else:
            self.current_attack = self.base_attack * 0.95 * self.day_form
            self.current_defense = self.base_defense * 1.05 * self.day_form

    def apply_fatigue(self, minute):
        if minute > 60:
            decay = np.exp(-0.025 * (minute - 60))
            self.fatigue = decay
            self.current_attack *= decay
            self.current_defense *= (1 + 0.20 * (1 - decay))

    def apply_game_state(self, minute, is_losing):
        if is_losing and minute >= 70:
            self.current_attack *= 1.25
            self.current_defense *= 0.75

# ---------- 16 PRE‑LOADED TEAMS ----------
def create_teams():
    teams_data = [
        # Name                Attack  Defense
        ("Manchester City",    9.2,    8.5),
        ("Liverpool",          8.9,    8.2),
        ("Arsenal",            8.5,    8.8),
        ("Chelsea",            8.0,    7.5),
        ("Manchester United",  7.8,    7.2),
        ("Tottenham",          7.5,    7.0),
        ("Newcastle",          7.2,    7.8),
        ("Aston Villa",        7.0,    6.5),
        ("Brighton",           6.8,    6.2),
        ("West Ham",           6.5,    6.0),
        ("Everton",            6.2,    6.8),
        ("Crystal Palace",     6.0,    6.5),
        ("Fulham",             5.8,    5.5),
        ("Brentford",          5.5,    5.0),
        ("Wolves",             5.2,    5.8),
        ("Nottingham Forest",  5.0,    5.2),
    ]
    return [Team(name, atk, df) for name, atk, df in teams_data]

# ---------- MATCH SIMULATION ----------
def simulate_match(home, away, verbose=False):
    home.reset_match()
    away.reset_match()

    home.apply_home_advantage(True)
    away.apply_home_advantage(False)

    for minute in range(1, 91):
        home.apply_fatigue(minute)
        away.apply_fatigue(minute)

        home.apply_game_state(minute, home.goals < away.goals)
        away.apply_game_state(minute, away.goals < home.goals)

        # Possession (simplified midfield battle)
        possession_team = random.choices(
            [home, away],
            weights=[home.current_attack, away.current_attack]
        )[0]

        action = random.choices(
            ["recycle", "turnover", "chance"],
            weights=[0.45, 0.35, 0.20]
        )[0]

        if action == "chance":
            xg_shot = possession_team.current_attack * 0.08
            # Shot success vs defender + keeper
            if random.random() < xg_shot / (possession_team.current_defense + 0.6):
                possession_team.goals += 1
                if verbose:
                    print(f"⚽ {minute}' {possession_team.name} scores!")

        # Cards (0.4% per minute, scaled by fatigue)
        if random.random() < 0.004 * (1.5 - possession_team.fatigue * 0.5):
            card = "yellow" if random.random() < 0.75 else "red"
            possession_team.cards.append((card, minute))
            if card == "red":
                possession_team.current_attack *= 0.75
                if verbose:
                    print(f"🟥 RED CARD! {possession_team.name} at {minute}'")

    # Update season stats
    home.gf += home.goals
    home.ga += away.goals
    away.gf += away.goals
    away.ga += home.goals

    if home.goals > away.goals:
        home.points += 3
        home.wins += 1
        away.losses += 1
    elif away.goals > home.goals:
        away.points += 3
        away.wins += 1
        home.losses += 1
    else:
        home.points += 1
        away.points += 1
        home.draws += 1
        away.draws += 1

    return home.goals, away.goals

# ---------- LEAGUE SCHEDULE (Double Round‑Robin) ----------
def generate_fixtures(teams):
    fixtures = []
    n = len(teams)
    for i in range(n):
        for j in range(n):
            if i != j:
                fixtures.append((teams[i], teams[j]))
    return fixtures

# ---------- RUN SEASON ----------
def run_season(teams, verbose=False):
    fixtures = generate_fixtures(teams)
    for home, away in fixtures:
        simulate_match(home, away, verbose)

    # Standings
    sorted_teams = sorted(teams, key=lambda t: (-t.points, -t.gf, t.ga))
    table = []
    for idx, t in enumerate(sorted_teams, 1):
        table.append([
            idx, t.name, t.points, t.wins, t.draws, t.losses,
            t.gf, t.ga, t.gf - t.ga
        ])
    print("\n🏆 FINAL STANDINGS")
    print(tabulate(table, headers=["Pos", "Team", "Pts", "W", "D", "L", "GF", "GA", "GD"], tablefmt="grid"))

# ---------- SINGLE MATCH SCORELINE PROBABILITIES (Monte Carlo) ----------
def scoreline_probabilities(home, away, n_sims=10000):
    outcomes = []
    for _ in range(n_sims):
        h_copy = Team(home.name, home.base_attack, home.base_defense)
        a_copy = Team(away.name, away.base_attack, away.base_defense)
        hg, ag = simulate_match(h_copy, a_copy)
        outcomes.append((hg, ag))
    counter = Counter(outcomes)
    print(f"\n📊 Scoreline probabilities (out of {n_sims} sims):")
    for (hg, ag), count in counter.most_common(10):
        print(f"  {hg}–{ag}: {count/n_sims*100:.2f}%")

# ---------- MAIN ----------
if __name__ == "__main__":
    teams = create_teams()

    # 1. Run full season
    run_season(teams, verbose=False)

    # 2. Show detailed probabilities for a specific match
    city = teams[0]   # Manchester City
    liverpool = teams[1]
    scoreline_probabilities(city, liverpool, n_sims=5000)
