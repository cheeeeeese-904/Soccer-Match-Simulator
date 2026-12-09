"""
world_soccer.py
===============
A cause-and-effect football (soccer) match simulator.

Builds matches in layers: context -> tactics -> possession -> phases ->
actions -> chances -> shots -> goals -> reactions. All statistics emerge
from simulated gameplay rather than being generated independently.

Core principles
---------------
* Match built in layers (not "attack number -> random goals").
* Teams have football identity (15 attributes + a tactical style).
* Every player carries meaningful attributes + personality.
* We simulate attacking sequences / opportunities, not raw shots.
* Possession is a chain of actions with survival probabilities.
* Tactics genuinely interact (pressing vs build-up, high line vs pace ...).
* The pitch is divided into zones (attacking/middle/defensive thirds).
* xG is computed from each chance's actual situation.
* Chance quality is separated from finishing.
* Goalkeepers participate based on the type of shot they face.
* Match state (score/minute/fatigue/momentum/morale/urgency/risk) matters.
* Fatigue changes behaviour, not just ratings.
* Players carry personalities (risk-taking, composure, big-game ...).
* Referee behaviour derives from strictness/intensity/aggression/game state.
* Injuries are caused (fatigue, proneness, sprints, collisions, contact).
* Substitutions are strategic and driven by manager personality.
* Outcomes = skill + tactics + circumstances + a little randomness.
* Appropriate distributions are used (Beta, Normal, Logistic, Gamma ...).
* Every meaningful event keeps a causal trail for commentary/analysis.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Some later code uses a single RNG we can seed for reproducible bench tests.
_RNG = random.Random()


# ============================================================================
#  DISTRIBUTION HELPERS  (Requirement #19)
# ============================================================================

def set_seed(seed: Optional[int] = None) -> None:
    """Seed the global RNG for reproducible benchmark runs."""
    global _RNG
    _RNG = random.Random(seed)


def rand() -> float:
    return _RNG.random()


def uniform(lo: float, hi: float) -> float:
    return lo + (hi - lo) * _RNG.random()


def gauss(mean: float = 0.0, sigma: float = 1.0) -> float:
    """Normal distribution for small performance variation."""
    return _RNG.gauss(mean, sigma)


def poisson(lam: float) -> int:
    """Poisson distribution for event counts (via Knuth's algorithm)."""
    if lam <= 0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= _RNG.random()
        if p <= L:
            return k - 1


def beta(alpha: float, beta_: float) -> float:
    """Beta distribution for probabilities / conversion rates."""
    a = _RNG.gammavariate(alpha, 1.0)
    b = _RNG.gammavariate(beta_, 1.0)
    return a / (a + b)


def logistic(x: float, scale: float = 1.0) -> float:
    """Sigmoid / logistic function to map a score to a probability."""
    return 1.0 / (1.0 + math.exp(-x / scale))


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ============================================================================
#  PITCH ZONES  (Requirement #7)
# ============================================================================

# Attacking third |  halfspace | center | halfspace | right
#                  A3_L  A3_HS  A3_C  A3_HS  A3_R
# Middle third ->   M_L   M_L    M_C   M_R    M_R  (keep it simple: L/C/R)
# Defensive third-> D_L   D_C    D_R


class Zone:
    """A part of the pitch. Attributes influence what actions suit the zone."""

    # Forward progress (0 = deep, higher = closer to goal)
    PROGRESS = {
        "D_L": 0.0, "D_C": 0.0, "D_R": 0.0,
        "M_L": 0.33, "M_L2": 0.33, "M_C": 0.38, "M_R2": 0.33, "M_R": 0.33,
        "A_L": 0.66, "A_HS_L": 0.75, "A_C": 0.80, "A_HS_R": 0.75, "A_R": 0.66,
    }

    WING = {"D_L": True, "D_R": True, "M_L": True, "M_R": True,
            "A_L": True, "A_R": True}
    CENTRE = {"D_C": True, "M_C": True, "A_C": True, "A_HS_L": True, "A_HS_R": True}

    @staticmethod
    def is_wing(z: str) -> bool:
        return Zone.WING.get(z, False)

    @staticmethod
    def is_centre(z: str) -> bool:
        return Zone.CENTRE.get(z, False)

    @staticmethod
    def is_attacking_third(z: str) -> bool:
        return z.startswith("A")

    @staticmethod
    def is_middle_third(z: str) -> bool:
        return z.startswith("M")

    @staticmethod
    def is_defensive_third(z: str) -> bool:
        return z.startswith("D")


PITCH_ZONES = [
    "D_L", "D_C", "D_R",
    "M_L", "M_L2", "M_C", "M_R2", "M_R",
    "A_L", "A_HS_L", "A_C", "A_HS_R", "A_R",
]


# ============================================================================
#  PLAYER  (Requirement #3 + #13)
# ============================================================================

OUTFIELD_ATTRIBUTES = [
    "finishing", "shot_power", "positioning", "acceleration",
    "sprint_speed", "dribbling", "passing", "vision", "crossing",
    "ball_control", "composure", "strength", "stamina",
    "defensive_awareness", "tackling", "heading",
]

GK_ATTRIBUTES = [
    "positioning", "reflexes", "handling", "one_on_ones",
    "cross_claiming", "distribution", "sweeping",
]

PERSONALITY_TRAITS = [
    "composure", "risk_taking", "consistency", "big_game_mentality",
    "aggression", "creativity", "decision_making", "work_rate",
    "leadership", "temperament", "injury_prone",
]


@dataclass
class Player:
    """A footballer. Attributes live in [0,100] scaled to [0,1] internally."""

    name: str
    position: str  # GK, CB, FB, DM, CM, AM, W, ST
    attributes: Dict[str, float]  # name -> 0..100
    personality: Dict[str, float] = field(default_factory=dict)
    age: int = 25

    # Match-time mutable state
    fatigue: float = 0.0          # 0 = fresh, 1 = exhausted
    minutes_played: int = 0
    yellow_cards: int = 0
    red_card: bool = False
    injured: bool = False
    current_injury: Optional[str] = None
    morale_shift: float = 0.0     # +/- small adjustment for current match

    # Substitution bookkeeping
    subbed_on_minute: int = 0
    subbed_off: bool = False

    def __post_init__(self) -> None:
        # Fill missing attributes with a sensible default (average = 50)
        defaults = OUTFIELD_ATTRIBUTES if self.position != "GK" else GK_ATTRIBUTES
        for attr in defaults:
            self.attributes.setdefault(attr, 50.0)
        # Personality traits default to 50 (neutral)
        for trait in PERSONALITY_TRAITS:
            self.personality.setdefault(trait, 50.0)

    # ------------------------------------------------------------------
    @property
    def is_goalkeeper(self) -> bool:
        return self.position == "GK"

    def attr(self, name: str) -> float:
        """Return attribute normalised to [0,1] with fatigue effects applied."""
        raw = self.attributes.get(name, 50.0) / 100.0
        # Fatigue reduces stamina-sensitive attributes slightly
        if name in ("sprint_speed", "acceleration", "work_rate", "stamina",
                    "defensive_awareness", "decision_making", "passing",
                    "positioning", "ball_control"):
            raw *= (1.0 - 0.30 * self.fatigue)
        return clamp(raw)

    def p_trait(self, name: str) -> float:
        return clamp(self.personality.get(name, 50.0) / 100.0)

    def take_fatigue(self, amount: float) -> None:
        self.fatigue = clamp(self.fatigue + amount)

    def reset_match_state(self) -> None:
        self.fatigue = 0.0
        self.minutes_played = 0
        self.yellow_cards = 0
        self.red_card = False
        self.injured = False
        self.current_injury = None
        self.morale_shift = 0.0
        self.subbed_off = False
        self.subbed_on_minute = 0


# ============================================================================
#  TACTICAL STYLES  (Requirement #2)
# ============================================================================

# Each tactical style modifies the base team attributes in specific ways,
# giving the identity real, mechanical meaning.


class Tactic:
    def __init__(self, name: str, mods: Dict[str, float], style_flags: set):
        self.name = name
        self.mods = mods                 # attribute name -> additive modifier (0..1 scale)
        self.style_flags = style_flags   # tags used by interaction logic


TACTICS = {
    "possession": Tactic("Possession", {
        "possession": +0.20, "build_up": +0.20, "creativity": +0.10,
        "tempo": -0.15, "transition_attack": -0.10,
    }, {"seeks_possession", "patient"}),
    "high_press": Tactic("High Press", {
        "pressing": +0.25, "defensive_line": +0.15, "tempo": +0.10,
        "stamina_needed": +0.15, "transition_defense": +0.10,
    }, {"press_high", "direct"}),
    "gegenpress": Tactic("Gegenpress", {
        "pressing": +0.30, "transition_attack": +0.25, "tempo": +0.20,
        "stamina_needed": +0.25, "transition_defense": +0.15,
    }, {"press_high", "direct", "vertical"}),
    "low_block": Tactic("Low Block", {
        "defensive_line": -0.25, "defense": +0.10, "tempo": -0.20,
        "pressing": -0.15, "counterattack": +0.15,
    }, {"deep", "counter"}),
    "mid_block": Tactic("Mid Block", {
        "defensive_line": -0.05, "pressing": +0.05,
        "possession": +0.05,
    }, {"organised"}),
    "direct": Tactic("Direct", {
        "tempo": +0.20, "transition_attack": +0.20,
        "build_up": -0.10, "possession": -0.10,
    }, {"direct", "vertical"}),
    "counterattack": Tactic("Counter Attack", {
        "counterattack": +0.25, "transition_attack": +0.20,
        "tempo": +0.15, "possession": -0.15,
    }, {"counter", "vertical"}),
    "wing_play": Tactic("Wing Play", {
        "width": +0.20, "crossing": +0.20, "tempo": +0.10,
    }, {"wide", "cross"}),
    "overlapping": Tactic("Overlapping", {
        "width": +0.15, "creativity": +0.15, "transition_attack": +0.10,
    }, {"wide"}),
    "cross_heavy": Tactic("Cross Heavy", {
        "crossing": +0.30, "width": +0.20, "heading": +0.10,
        "creativity": -0.10,
    }, {"cross", "wide"}),
    "vertical": Tactic("Vertical", {
        "tempo": +0.15, "transition_attack": +0.20, "creativity": +0.10,
        "possession": -0.10, "build_up": -0.05,
    }, {"vertical", "direct"}),
}


# ============================================================================
#  TEAM  (Requirement #2)
# ============================================================================

TEAM_ATTRIBUTES = [
    "attack", "defense", "possession", "build_up", "pressing",
    "counterattack", "width", "crossing", "set_pieces",
    "transition_defense", "transition_attack", "defensive_line",
    "tempo", "creativity", "physicality", "composure",
]


@dataclass
class Team:
    """A football team: identity attributes + a tactic + a squad."""

    name: str
    attributes: Dict[str, float]      # 0..100 base ratings
    tactic: Tactic
    players: List[Player]             # full squad; first 11 = starters
    is_home: bool = False
    manager_personality: str = "balanced"  # conservative/aggressive/tactician/youth/rotation

    # Bookkeeping
    stats: Dict[str, float] = field(default_factory=dict)
    # Per-match lineup (rebuilt from players on reset so substitutions never
    # permanently corrupt the squad).
    xi: List[Player] = field(default_factory=list)

    def __post_init__(self) -> None:
        for attr in TEAM_ATTRIBUTES:
            self.attributes.setdefault(attr, 50.0)
        if not self.xi:
            self.xi = list(self.players[:11])

    # ------------------------------------------------------------------
    def start_attackers(self) -> List[Player]:
        return [p for p in self.xi if p.position in ("ST", "W", "AM")]

    def start_midfielders(self) -> List[Player]:
        return [p for p in self.xi if p.position in ("CM", "DM", "AM")]

    def start_defenders(self) -> List[Player]:
        return [p for p in self.xi if p.position in ("CB", "FB")]

    def goalkeeper(self) -> Player:
        return next((p for p in self.xi if p.position == "GK"), self.xi[0] if self.xi else self.players[0])

    def on_pitch(self) -> List[Player]:
        return [p for p in self.xi if not p.subbed_off and not p.red_card]

    def bench(self) -> List[Player]:
        on_xi = set(id(p) for p in self.xi)
        return [p for p in self.players if id(p) not in on_xi]

    def starting_xi(self) -> List[Player]:
        return self.xi

    def attr(self, name: str) -> float:
        raw = self.attributes.get(name, 50.0) / 100.0
        raw += self.tactic.mods.get(name, 0.0)
        return clamp(raw)

    def overall_attack(self) -> float:
        return (self.attr("attack") * 0.5
                + self.attr("creativity") * 0.15
                + self.attr("transition_attack") * 0.15
                + self.attr("width") * 0.10
                + self.attr("crossing") * 0.10)

    def overall_defense(self) -> float:
        return (self.attr("defense") * 0.5
                + self.attr("transition_defense") * 0.20
                + self.attr("defensive_line") * 0.15
                + self.attr("physicality") * 0.15)

    def reset_match_state(self) -> None:
        for p in self.players:
            p.reset_match_state()
        # Restore the true starting XI (so subs never corrupt the squad).
        self.xi = list(self.players[:11])
        for i in range(len(self.xi)):
            self.xi[i].subbed_off = False
            self.xi[i].subbed_on_minute = 0
        self.stats = {}

    # ------------------------------------------------------------------
    def squad_avg(self, attr_name: str) -> float:
        vals = [p.attr(attr_name) for p in self.on_pitch()]
        return sum(vals) / len(vals) if vals else 0.5


# ============================================================================
#  MANAGER PERSONALITY  (Requirement #16)
# ============================================================================

# Personality affects substitution timing & risk appetite.
MANAGER_PERSONALITIES = {
    "conservative": {"sub_timing": 0.15, "risk": -0.2, "press_change": -0.1},
    "aggressive": {"sub_timing": 0.05, "risk": +0.4, "press_change": +0.3},
    "tactician": {"sub_timing": 0.10, "risk": +0.1, "press_change": +0.1},
    "youth": {"sub_timing": 0.08, "risk": +0.2, "press_change": +0.05},
    "rotation": {"sub_timing": 0.02, "risk": +0.0, "press_change": +0.0},
    "balanced": {"sub_timing": 0.10, "risk": +0.0, "press_change": +0.0},
}


# ============================================================================
#  MATCH CONTEXT & STATE  (Requirement #1, #11)
# ============================================================================

@dataclass
class MatchContext:
    """Static context established before the first kick: the 'context' layer."""

    home: Team
    away: Team
    weather: str = "clear"           # clear/rain/wind/heat - affects tempo & errors
    importance: str = "regular"      # regular/derby/cup/league - magnifies tension
    referee_strictness: float = 0.5  # 0 lenient .. 1 strict

    def __post_init__(self) -> None:
        self.attacking_style = self.home.tactic.name
        self.defending_style = self.away.tactic.name


@dataclass
class MatchState:
    """Dynamic state of a live match (the 'reactions' layer)."""

    minute: int = 0
    score: Tuple[int, int] = (0, 0)          # (home, away)
    momentum: float = 0.5                    # 0 favour away .. 1 favour home
    fatigue_scale: float = 0.0               # global late-match fatigue factor

    # Per-team dynamic modifiers used by the action model
    home_tempo_mod: float = 0.0
    away_tempo_mod: float = 0.0
    home_press_mod: float = 0.0
    away_press_mod: float = 0.0
    home_line_mod: float = 0.0               # 0 deep .. 1 high
    away_line_mod: float = 0.0

    # Possession bookkeeping
    possessions: int = 0
    home_possession_actions: int = 0
    away_possession_actions: int = 0

    # Statistical accumulators (home/away)
    shots: List[Tuple[int, float]] = field(default_factory=list)   # (team_idx, xG)
    xg: List[float] = field(default_factory=lambda: [0.0, 0.0])
    on_target: List[int] = field(default_factory=lambda: [0, 0])
    corners: List[int] = field(default_factory=lambda: [0, 0])
    fouls: List[int] = field(default_factory=lambda: [0, 0])
    cards: List[List[int]] = field(default_factory=lambda: [[0, 0], [0, 0]])  # [team][yellow, red]
    touches_final_third: List[int] = field(default_factory=lambda: [0, 0])
    progressive_passes: List[int] = field(default_factory=lambda: [0, 0])
    high_turnovers: List[int] = field(default_factory=lambda: [0, 0])
    penalty_area_entries: List[int] = field(default_factory=lambda: [0, 0])
    wing_attacks: List[int] = field(default_factory=lambda: [0, 0])
    central_attacks: List[int] = field(default_factory=lambda: [0, 0])
    interceptions: List[int] = field(default_factory=lambda: [0, 0])

    # Causal / commentary trail (Requirement #20)
    events: List[Dict] = field(default_factory=list)

    def goal_differential(self, team_idx: int) -> int:
        """Net goals for team 0 (home) or team 1 (away) from their POV."""
        home, away = self.score
        return (home - away) if team_idx == 0 else (away - home)

    def add_event(self, events: List[str]) -> None:
        """Record a causal chain of events (Requirement #20)."""
        if events:
            self.events.append({
                "minute": self.minute,
                "chain": list(events),
            })

    def team_urgency(self, team_idx: int) -> float:
        """0 calm .. 1 desperate. Losing late -> high urgency."""
        gd = self.goal_differential(team_idx)
        if self.minute < 60:
            return 0.0
        late = (self.minute - 60) / 30.0
        if gd < 0:
            return clamp(late * (0.5 + 0.3 * abs(gd)))
        if gd == 0:
            return clamp(late * 0.25)
        return 0.0

    def team_morale(self, team_idx: int) -> float:
        """Overall morale 0..1 derived from score, momentum & phase."""
        gd = self.goal_differential(team_idx)
        base = 0.5
        base += 0.15 * clamp(gd, -2, 2)
        if team_idx == 0:
            base += (self.momentum - 0.5)
        else:
            base -= (self.momentum - 0.5)
        return clamp(base)

    def possession_percentage(self, team_idx: int) -> float:
        total = self.home_possession_actions + self.away_possession_actions
        if total == 0:
            return 50.0 if team_idx == 0 else 50.0
        if team_idx == 0:
            return 100.0 * self.home_possession_actions / total
        return 100.0 * self.away_possession_actions / total


# ============================================================================
#  CHANCE (a shot opportunity)  (Requirement #8, #9)
# ============================================================================

@dataclass
class Chance:
    """A concrete scoring opportunity built from the attacking sequence."""

    zone: str
    distance: float            # metres from goal
    angle_quality: float       # 0 poor .. 1 excellent (open angle)
    pressure: float            # 0 no pressure .. 1 heavily marked
    body_part: str             # foot/head
    shot_type: str             # volley/half_volley/header/shot/through/shoot
    is_counter: bool = False
    is_1v1: bool = False
    assist_type: str = "pass"
    xg: float = 0.0

    def compute_xg(self) -> float:
        """Requirement #8: xG emerges from the actual situation."""
        # Base independent of player: distance decay (steep - long shots are hard)
        base = math.exp(-self.distance / 9.0)
        # Angle bonus: open angles are more valuable
        base *= (0.65 + 0.35 * self.angle_quality)
        # Pressure reduces conversion strongly
        base *= (1.0 - 0.65 * self.pressure)
        # Headers slightly harder
        if self.body_part == "head":
            base *= 0.85
        # 1v1 situations have notably higher conversion
        if self.is_1v1:
            base = base * 1.25 + 0.02
        # Counter-attacks create slightly cleaner chances
        if self.is_counter:
            base *= 1.05
        self.xg = clamp(base, 0.005, 0.70)
        return self.xg


# ============================================================================
#  REFEREE  (Requirement #14)
# ============================================================================

class Referee:
    """Derives fouls & cards from strictness, intensity, aggression, game state."""

    def __init__(self, strictness: float = 0.5):
        self.strictness = clamp(strictness)
        self.fouls_this_match = 0

    def foul_probability(self, match_state: MatchState, committing_team_idx: int,
                         teams: List[Team], intensity: float) -> float:
        agg = teams[committing_team_idx].attr("physicality")
        urgency = match_state.team_urgency(committing_team_idx)
        tactical = 0.0
        if urgency > 0.2:
            # Desperate team protects a deficit -> more tactical fouls
            gd = match_state.goal_differential(committing_team_idx)
            if gd < 0:
                tactical = clamp(urgency * 0.4)
        base = 0.30 + 0.4 * intensity + 0.5 * agg - 0.2 * (urgency * tactical)
        return clamp(base)

    def adjudicate(self, severity: float, temperament: float,
                   match_state: MatchState, team_idx: int,
                   cards: List[List[int]]) -> Optional[str]:
        """Return 'yellow'/'red'/None. Severity 0..1, temperament 0 calm..1 volatile."""
        # Accumulate a bit: same team getting many fouls -> stricter
        repeat_factor = 0.05 * cards[team_idx][0]
        tension = abs(match_state.momentum - 0.5) * 0.4
        strict = self.strictness

        red_thresh = 0.78 + 0.08 * temperament + 0.05 * strict + repeat_factor
        yellow_thresh = 0.32 + 0.08 * temperament - 0.04 * strict - repeat_factor

        roll = severity + gauss(0, 0.06)
        if roll > red_thresh:
            return "red"
        if roll > yellow_thresh:
            return "yellow"
        return None


# ============================================================================
#  POSSESSION / ACTION MODEL  (Requirement #4, #5, #6)
# ============================================================================

# Action types and their basic properties
SAFE_ACTIONS = ["pass", "carry", "switch"]
RISK_ACTIONS = ["direct_pass", "through_ball", "cross", "dribble", "shot"]


class PossessionModel:
    """Simulates a possession as a chain of actions. Returns a sequence + result."""

    def __init__(self, home: Team, away: Team, context: MatchContext):
        self.home = home
        self.away = away
        self.context = context

    # ------------------------------------------------------------------
    def _attacking_team(self, state: MatchState, team_idx: int,
                        possession_team_idx: int) -> Tuple[Team, Team]:
        """Return (attacking_team, defending_team) given current possession holder."""
        if possession_team_idx == team_idx:
            return self.home if team_idx == 0 else self.away, \
                   self.away if team_idx == 0 else self.home
        # Else the other team holds it
        other = 1 - team_idx
        attacker = self.home if other == 0 else self.away
        defender = self.away if other == 0 else self.home
        return attacker, defender

    # ------------------------------------------------------------------
    def _possession_team(self, state: MatchState, idx: int) -> Team:
        return self.home if idx == 0 else self.away

    def _other_team(self, idx: int) -> Team:
        return self.away if idx == 0 else self.home

    # ------------------------------------------------------------------
    def _pass_success(self, passer: Player, receiver: Player, defender: Team,
                      attacker: Team, zone: str, state: MatchState,
                      proximity_pressure: float, progression: float) -> float:
        """Probability a pass/carry/switch succeeds. Basis of possession survival."""

        pass_skill = (passer.attr("passing") * 0.5
                      + passer.attr("vision") * 0.2
                      + passer.attr("ball_control") * 0.2
                      + receiver.attr("ball_control") * 0.1)

        # Opponent pressing quality reduces success
        press = defender.attr("pressing")
        # Attacker build-up/press resistance offsets pressing
        build = attacker.attr("build_up") + attacker.attr("creativity") * 0.3

        # Matchup: high press vs good build-up (Requirement #6)
        press_effect = clamp(press * (1.0 - 0.7 * build))
        # Midfield midfield quality shields possession
        mid_quality = (attacker.attr("possession") + attacker.attr("build_up")) / 2

        base = pass_skill + 0.2
        base -= 0.7 * press_effect
        base += 0.3 * mid_quality
        base -= proximity_pressure * 0.3
        base -= progression * 0.25           # deeper passes are riskier

        # Risk-taking personality: riskier passes succeed a bit less but go further
        base -= 0.1 * passer.p_trait("risk_taking")

        # Fatigue erodes decision making / passing accuracy
        base -= 0.25 * passer.fatigue

        # Match state modifiers (tempo urgency -> sloppier, panic)
        gd = state.goal_differential(1 if attacker is self.home else 0)
        # Use attacker index
        attacker_idx = 0 if attacker is self.home else 1
        if state.team_urgency(attacker_idx) > 0.3:
            base -= 0.1 * state.team_urgency(attacker_idx)

        return clamp(base)

    # ------------------------------------------------------------------
    def _dribble_success(self, dribbler: Player, defender: Team, state: MatchState) -> float:
        skill = (dribbler.attr("dribbling") * 0.5
                 + dribbler.attr("ball_control") * 0.2
                 + dribbler.attr("acceleration") * 0.2)
        defender_skill = defender.squad_avg("tackling") * 0.5 + defender.attr("defense") * 0.5
        base = skill - 0.5 * defender_skill
        base -= 0.2 * dribbler.fatigue
        base += 0.1 * dribbler.p_trait("aggression")
        return clamp(0.4 + base)

    # ------------------------------------------------------------------
    def _shot(self, shooter: Player, chance: Chance, attacker: Team,
              defender: Team, defender_gk: Player, state: MatchState) -> Dict:
        """Requirement #9, #10: separate chance quality from finishing; GK participates."""

        # --- Chance quality is already computed (Requirement #8) ---
        chance_goodness = chance.xg

        # --- Finishing ability of the shooter ---
        if chance.body_part == "head":
            finishing = shooter.attr("heading")
        elif chance.shot_type in ("volley", "half_volley"):
            finishing = (shooter.attr("finishing") * 0.6 + shooter.attr("composure") * 0.4)
        elif chance.is_1v1:
            finishing = (shooter.attr("finishing") * 0.5 + shooter.attr("composure") * 0.5)
        else:
            finishing = shooter.attr("finishing")

        shot_power = shooter.attr("shot_power")
        composure = shooter.attr("composure")
        composure *= (0.85 + 0.15 * shooter.p_trait("big_game_mentality"))

        # Defensive pressure already baked into chance.pressure; add natural defender quality
        def_pressure = chance.pressure + 0.3 * defender.overall_defense()
        # Fatigue hurts
        fatigue_pen = 0.15 * shooter.fatigue
        # Risk-takers can rush -> slight composure penalty on hard chances
        if chance_is_hard := chance.angle_quality < 0.35:
            composure *= (1.0 - 0.15 * shooter.p_trait("risk_taking"))

        # --- Do they even get it on target? ---
        # on_target_prob depends on finishing, composure, pressure, angle, fatigue
        on_target = clamp(0.55
                          + 0.30 * finishing
                          + 0.20 * composure
                          - 0.35 * def_pressure
                          - 0.20 * fatigue_pen
                          - 0.25 * (1.0 - chance.angle_quality))

        # --- Goalkeeper behaviour depends on the type of shot (Requirement #10) ---
        gk = defender_gk
        if chance.distance < 10.0:
            # Close-range -> reflexes & positioning dominate
            gk_save = (gk.attr("reflexes") * 0.5 + gk.attr("positioning") * 0.3
                       + 0.2 * gk.attr("one_on_ones")) * (0.5 + 0.5 * shot_power * 0.1)
        elif chance.distance > 22.0:
            # Long shot -> positioning & vision, power matters
            gk_save = (gk.attr("positioning") * 0.4 + gk.attr("sweeping") * 0.2
                       + gk.attr("reflexes") * 0.2) * 0.5
        elif chance.is_1v1:
            gk_save = (gk.attr("one_on_ones") * 0.5 + gk.attr("positioning") * 0.3
                       + gk.attr("reflexes") * 0.2)
        elif chance.body_part == "head":
            gk_save = (gk.attr("cross_claiming") * 0.4 + gk.attr("positioning") * 0.3
                       + gk.attr("handling") * 0.3)
        else:
            gk_save = (gk.attr("reflexes") * 0.4 + gk.attr("positioning") * 0.3
                       + gk.attr("handling") * 0.3)

        # A few shots are simply unsavable regardless (Requirement #10).
        # We nudge the goal probability up slightly for spectacular tough chances.
        unsavable_bonus = 0.0
        if chance_is_hard and chance.is_counter:
            unsavable_bonus = 0.04

        # --- Bring it together into goal / save / miss / block ---
        # The chance's xG already bakes in distance/angle/pressure. Here we let
        # the shooter's finishing & composure and the GK's ability shift that
        # baseline modestly, keeping goals ≈ xG on aggregate (realistic).
        goal_prob = chance_goodness * (0.66 + 0.56 * finishing) * (0.72 + 0.36 * composure)
        # Goalkeeper is a separate, meaningful factor on top of the xG baseline.
        goal_prob *= (1.0 - 0.55 * gk_save)
        goal_prob += unsavable_bonus
        goal_prob = clamp(goal_prob, 0.01, 0.90)

        # A missed/blocked result needs the shot to at least get off (which it did,
        # since a shot is a shot). Now decide between on/off target and blocks.
        roll = rand()
        if roll < goal_prob:
            return {"outcome": "goal", "on_target": True, "xg": chance.xg}
        # Remaining split of on-target saves vs misses vs blocks, weighted
        remaining = 1.0 - goal_prob
        save_weight = 0.5 * gk_save
        miss_weight = 0.25 + 0.25 * (1.0 - chance.angle_quality) + 0.2 * def_pressure
        block_weight = 0.15 + 0.2 * def_pressure
        total_w = save_weight + miss_weight + block_weight
        r = rand() * total_w
        if r < save_weight:
            return {"outcome": "save", "on_target": True, "xg": chance.xg}
        elif r < save_weight + block_weight:
            return {"outcome": "block", "on_target": False, "xg": chance.xg}
        else:
            return {"outcome": "miss", "on_target": False, "xg": chance.xg}

    # ------------------------------------------------------------------
    def _advance_zone(self, zone: str, prog: float, side_bias: float) -> str:
        """Move from a zone to a more advanced zone, with side bias."""
        # Defensive / middle thirds advance to the middle / attacking third.
        if zone.startswith("D"):
            return _RNG.choice(["M_L", "M_C", "M_R"])
        if zone.startswith("M"):
            # Progress into the attacking third.
            if side_bias > 0.6:
                return _RNG.choice(["A_L", "A_HS_L", "A_R", "A_HS_R"])
            return _RNG.choice(["A_HS_L", "A_C", "A_HS_R"])
        # Already in attacking third: push closer to the centre/box.
        if zone in ("A_L", "A_R"):
            return "A_HS_L" if zone == "A_L" else "A_HS_R"
        if zone in ("A_HS_L", "A_HS_R"):
            return "A_C"
        return zone

    # ------------------------------------------------------------------
    def run_possession(self, state: MatchState, team_idx: int) -> Dict:
        """Simulate one full attacking possession for team_idx (0=home,1=away).

        Returns a dict describing the outcome: a goal, a shot, a turnover,
        a foul, a corner, etc., plus the causal chain.
        """
        attacker = self.home if team_idx == 0 else self.away
        defender = self.other_team(team_idx)

        # Current zone starts in midfield or already progressing
        zone = _RNG.choice(["M_C", "M_L", "M_R", "D_C", "D_L", "D_R"])

        chain: List[str] = [f"{attacker.name} win possession"]
        action_count = 0
        max_actions = 30

        for _ in range(max_actions):
            action_count += 1
            state.possessions += 1
            if team_idx == 0:
                state.home_possession_actions += 1
            else:
                state.away_possession_actions += 1

            # Has momentum started swinging? Later = more high-risk decisions.
            # Choose action type based on zone & style & urgency
            action = self._choose_action(attacker, defender, state, zone, team_idx)
            is_risky = action in RISK_ACTIONS

            progress_gain = 0.0
            proximity_pressure = self._proximity_pressure(defender, state, zone, attacker)

            # --- Execute the action ---
            if action in ("pass", "switch", "carry"):
                passer = random.choice(attacker.on_pitch())
                receiver = random.choice(attacker.on_pitch())
                success = self._pass_success(passer, receiver, defender, attacker,
                                             zone, state, proximity_pressure, 0.0)
                if action == "switch":
                    success -= 0.1
                if rand() < success:
                    chain.append(f"{passer.name} {action} to {receiver.name}")
                    if self._is_progressive(zone, progress_gain):
                        state.progressive_passes[team_idx] += 1
                    zone = self._advance_zone(zone, 0.3, self._side_bias(attacker))
                    if Zone.is_attacking_third(zone):
                        state.touches_final_third[team_idx] += 1
                else:
                    # turnover / interception
                    chain.append(f"pass {action} intercepted")
                    state.interceptions[1 - team_idx] += 1
                    return self._turnover_result(chain, attacker, defender)

            elif action == "dribble":
                dribbler = random.choice(attacker.on_pitch())
                if rand() < self._dribble_success(dribbler, defender, state):
                    chain.append(f"{dribbler.name} dribbles forward")
                    zone = self._advance_zone(zone, 0.4, self._side_bias(attacker))
                    if Zone.is_attacking_third(zone):
                        state.touches_final_third[team_idx] += 1
                else:
                    chain.append(f"{dribbler.name} loses the ball")
                    state.interceptions[1 - team_idx] += 1
                    return self._turnover_result(chain, attacker, defender)

            elif action in ("direct_pass", "through_ball"):
                passer = random.choice(attacker.on_pitch())
                # Through balls are risky but can create chances
                chance_created = self._through_ball(attacker, defender, state,
                                                    zone, passer, chain, team_idx)
                if chance_created is not None:
                    return chance_created
                # else it's a turnover or just continues
                if rand() > self._pass_success(passer, random.choice(attacker.on_pitch()),
                                               defender, attacker, zone, state,
                                               proximity_pressure, 0.4):
                    chain.append("through ball is cut out")
                    state.interceptions[1 - team_idx] += 1
                    return self._turnover_result(chain, attacker, defender)

            elif action == "cross":
                crosser = random.choice(attacker.on_pitch())
                cross_chance = self._cross(attacker, defender, state, zone,
                                           crosser, chain, team_idx)
                if cross_chance is not None:
                    return cross_chance

            elif action == "shot":
                # Must be in attacking third to shoot
                if not Zone.is_attacking_third(zone):
                    zone = self._advance_zone(zone, 0.5, self._side_bias(attacker))
                shooter = random.choice(attacker.start_attackers() or attacker.on_pitch())
                chance = self._build_chance(attacker, defender, zone, shooter,
                                            state, is_counter=False)
                return self._finish_shot(attacker, defender, state, team_idx,
                                         chance, shooter, chain,
                                         f"{shooter.name} shoots from {chance.zone}")

            elif action == "foul":
                # being fouled: free kick / potential set piece
                if rand() < 0.5:
                    chain.append("foul won - set piece")
                    return self._set_piece(chain, attacker, defender, state, team_idx)

        # Reached max actions without a shot -> eventual turnover
        chain.append("possession breaks down")
        return {"result": "turnover", "chain": chain, "team": team_idx,
                "shot": False}

    # ------------------------------------------------------------------
    def _choose_action(self, attacker: Team, defender: Team, state: MatchState,
                       zone: str, team_idx: int) -> str:
        """Pick the next action based on zone, style, urgency and tempo."""
        is_att_third = Zone.is_attacking_third(zone)
        urgency = state.team_urgency(team_idx)

        weights = {}
        build = attacker.attr("build_up")
        tempo = attacker.attr("tempo")
        width = attacker.attr("width")
        crossing = attacker.attr("crossing")
        creativity = attacker.attr("creativity")
        counter = attacker.attr("counterattack")

        # Base weights
        weights["pass"] = 0.38 + 0.2 * build + 0.1 * tempo
        weights["carry"] = 0.14 + 0.15 * build
        weights["dribble"] = 0.06 + 0.12 * creativity + 0.08 * width
        weights["switch"] = 0.04 + 0.08 * width
        weights["direct_pass"] = 0.04 + 0.12 * tempo + 0.08 * counter
        weights["through_ball"] = 0.03 + (0.08 if not is_att_third else 0.03)
        # Being fouled near the box yields set pieces
        weights["foul"] = 0.02 + 0.03 * attacker.attr("creativity")

        if is_att_third:
            weights["cross"] = 0.10 + 0.16 * crossing
            weights["shot"] = 0.16 + 0.12 * creativity
            weights["pass"] *= 0.85
        else:
            weights["cross"] = 0.04 + 0.12 * crossing
            weights["shot"] = 0.015

        # Urgency raises risk & shot weights when losing late
        if urgency > 0.2:
            weights["shot"] += 0.15 * urgency
            weights["through_ball"] += 0.1 * urgency
            weights["direct_pass"] += 0.1 * urgency
            weights["pass"] -= 0.1 * urgency

        # Defending pressing forces more direct play (if opponent presses high)
        if "press_high" in defender.tactic.style_flags:
            weights["direct_pass"] += 0.08
            weights["pass"] -= 0.08

        # Explore/exploit a bit: pick weighted
        total = sum(max(0.0, v) for v in weights.values())
        r = rand() * total
        for k, v in weights.items():
            r -= max(0.0, v)
            if r <= 0:
                return k
        return "pass"

    # ------------------------------------------------------------------
    def _proximity_pressure(self, defender: Team, state: MatchState,
                            zone: str, attacker: Team) -> float:
        """Pressure applied on the ball carrier from defending team pressing."""
        press = defender.attr("pressing")
        line = defender.attr("defensive_line")
        # Pressing is more effective in more advanced zones where the press engages
        zone_factor = 0.4 + 0.6 * Zone.PROGRESS.get(zone, 0.5)
        # Press resistance from attacker build-up
        resist = attacker.attr("build_up") * 0.5
        base = press * zone_factor - resist * 0.4
        return clamp(base)

    def _is_progressive(self, zone: str, gain: float) -> bool:
        return gain > 0.2 or Zone.PROGRESS.get(zone, 0) > 0.5

    def _side_bias(self, team: Team) -> float:
        # Bias toward the team's preferred side based on width/tempo style.
        return clamp(0.5 + 0.3 * (team.attr("width") - 0.5))

    def _turnover_result(self, chain, attacker, defender):
        chain.append("possession lost")
        return {"result": "turnover", "chain": chain, "team": 0 if attacker is self.home else 1,
                "shot": False}

    def _through_ball(self, attacker, defender, state, zone, passer,
                      chain, team_idx):
        """Try a through ball into the attacking third. High risk/reward.

        A through ball often beats the first line but the chance is snuffed
        out (defender recovers, GK sweeps, ball cut out) before a shot. Only a
        fraction of successful through balls actually produce a shot.
        """
        # Does it beat the first line? (pace vs line/urgency)
        if rand() >= self._through_ball_success(attacker, defender, zone, state):
            chain.append("through ball cut out by the defence")
            state.interceptions[1 - team_idx] += 1
            return self._turnover_result(chain, attacker, defender)

        chain.append("through ball played in behind")
        state.progressive_passes[team_idx] += 1

        # Even when it beats the line, most runs end without a clean shot.
        # Only a fraction of successful through balls become actual shots.
        become_shot = 0.30 + 0.15 * attacker.attr("transition_attack") - 0.15 * defender.attr("defense")
        if rand() >= clamp(become_shot):
            # defender recovers / GK sweeps / attack breaks down
            if rand() < 0.5:
                chain.append("defender recovers to snuff out the chance")
            else:
                chain.append("GK sweeps up behind the defence")
            return self._turnover_result(chain, attacker, defender)

        # It does become a shot.
        striker = random.choice(attacker.start_attackers() or attacker.on_pitch())
        zone_new = "A_C" if Zone.is_centre(zone) else _RNG.choice(["A_HS_L", "A_HS_R"])
        chance = Chance(
            zone=zone_new,
            distance=uniform(9, 16) if rand() < 0.6 else uniform(16, 24),
            angle_quality=uniform(0.4, 0.9),
            pressure=uniform(0.1, 0.5),
            body_part="foot",
            shot_type="through",
            is_1v1=True,
            is_counter=False,
            assist_type="through ball",
        )
        chance.compute_xg()
        return self._finish_shot(attacker, defender, state, team_idx, chance,
                                 striker, chain,
                                 f"{striker.name} through on goal from {chance.zone}")

    def _finish_shot(self, attacker, defender, state, team_idx, chance,
                     shooter, chain, description):
        """Shared path for resolving a shot: record stats + causal + return."""
        state.shots.append((team_idx, chance.xg))
        state.xg[team_idx] += chance.xg
        result = self._shot(shooter, chance, attacker, defender,
                            defender.goalkeeper(), state)
        if result["on_target"]:
            state.on_target[team_idx] += 1
        chain.append(f"{description} ({chance.xg:.2f} xG)")
        chain.append(f"-> {result['outcome'].upper()}")
        # Blocks and some saves deflect the ball for a corner (Requirement: corners
        # emerge from game events).
        if result["outcome"] == "block" and Zone.PROGRESS.get(chance.zone, 0) > 0.7:
            if rand() < 0.55:
                state.corners[team_idx] += 1
                chain.append("corner won off the block")
        elif result["outcome"] == "save" and chance.distance < 12:
            if rand() < 0.25:
                state.corners[team_idx] += 1
                chain.append("corner won off the save")
        self._record_shot_stat(state, team_idx, chance, result)
        return {"result": result["outcome"], "xg": chance.xg,
                "chain": chain, "team": team_idx, "shot": True, "chance": chance}

    def _through_ball_success(self, attacker, defender, zone, state) -> float:
        pace = attacker.squad_avg("sprint_speed")
        vision = attacker.squad_avg("vision")
        line = defender.attr("defensive_line")
        # high line + fast/wing-heavy attack = more success
        base = 0.12 + 0.4 * pace + 0.2 * vision
        if line > 0.6:
            base += 0.15   # high line exploited
        if "press_high" in defender.tactic.style_flags:
            base += 0.08
        return clamp(base)

    def _cross(self, attacker, defender, state, zone, crosser, chain, team_idx) -> Optional[Dict]:
        """Attempt a cross into the box. Returns chance if it leads to a shot."""
        if not Zone.is_attacking_third(zone):
            zone = self._advance_zone(zone, 0.6, 1.0 if Zone.is_wing(zone) else 0.5)
        if not Zone.is_attacking_third(zone):
            chain.append("cross blocked before the final third")
            return self._turnover_result(chain, attacker, defender)

        cross_quality = (crosser.attr("crossing") + attacker.attr("crossing")) / 2
        claim = defender.goalkeeper().attr("cross_claiming")
        defender_heading = defender.squad_avg("heading")

        # Crossing success depends on cross quality vs GK claiming + defenders
        success = clamp(0.4 + 0.3 * cross_quality - 0.4 * claim - 0.2 * defender_heading)
        if rand() >= success:
            if rand() < 0.5:
                chain.append("GK claims the cross")
            else:
                chain.append("defender heads the cross clear")
                state.high_turnovers[1 - team_idx] += 1
            return self._turnover_result(chain, attacker, defender)

        chain.append(f"{crosser.name} delivers a cross")
        state.touches_final_third[team_idx] += 1
        if Zone.is_wing(zone):
            state.wing_attacks[team_idx] += 1
        else:
            state.central_attacks[team_idx] += 1

        # A cross into attack does not always yield a headed shot.
        become_shot = 0.50 + 0.12 * attacker.attr("transition_attack") - 0.15 * defender.attr("defense")
        if rand() >= clamp(become_shot):
            chain.append("cross is scrambled clear")
            return self._turnover_result(chain, attacker, defender)

        target = random.choice(attacker.start_attackers() or attacker.on_pitch())
        chance = Chance(
            zone=zone,
            distance=uniform(6, 12),
            angle_quality=uniform(0.2, 0.6),
            pressure=uniform(0.4, 0.8),
            body_part=_RNG.choice(["head", "foot"]),
            shot_type="volley" if rand() < 0.5 else "shot",
            is_counter=False,
            assist_type="cross",
        )
        chance.compute_xg()
        return self._finish_shot(attacker, defender, state, team_idx, chance,
                                 target, chain,
                                 f"{target.name} attacks the cross in {chance.zone}")

    def _set_piece(self, chain, attacker, defender, state, team_idx):
        # Set pieces -> corner or free kick -> chance
        set_power = attacker.attr("set_pieces")
        if rand() < clamp(0.5 + 0.3 * set_power):
            state.corners[team_idx] += 1
            chain.append("corner won")
        chain.append("chance from set piece")
        return {"result": "set_piece", "chain": chain, "team": team_idx,
                "shot": False}

    def _build_chance(self, attacker, defender, zone, shooter, state, is_counter) -> Chance:
        # Generic build of a chance given a shooter & zone
        # Distance from goal based on zone
        if Zone.is_attacking_third(zone):
            distance = uniform(8, 26)
            angle = uniform(0.2, 0.9)
            pressure = uniform(0.2, 0.8)
        else:
            distance = uniform(20, 32)
            angle = uniform(0.1, 0.5)
            pressure = uniform(0.1, 0.6)
        body = "foot"
        shot_type = "shot"
        return Chance(
            zone=zone, distance=distance, angle_quality=angle, pressure=pressure,
            body_part=body, shot_type=shot_type, is_counter=is_counter,
            is_1v1=False, assist_type="carry",
        )

    def _record_shot_stat(self, state, team_idx, chance, result):
        if Zone.is_attacking_third(chance.zone):
            state.touches_final_third[team_idx] += 1
        if chance.zone in ("A_L", "A_HS_L", "A_HS_R", "A_R"):
            state.wing_attacks[team_idx] += 1
        elif chance.zone in ("A_C", "A_HS_L", "A_HS_R"):
            state.central_attacks[team_idx] += 1
        if Zone.PROGRESS.get(chance.zone, 0) > 0.7:
            state.penalty_area_entries[team_idx] += 1

    def other_team(self, idx):
        return self.away if idx == 0 else self.home


# ============================================================================
#  INJURY SYSTEM  (Requirement #15)
# ============================================================================

INJURY_TYPES = {
    "minor_knock": {"severity": 0.2, "chance_boost": 0.02},
    "muscle_issue": {"severity": 0.4, "chance_boost": 0.03},
    "fatigue_problem": {"severity": 0.5, "chance_boost": 0.04},
    "collision": {"severity": 0.6, "chance_boost": 0.05},
    "serious": {"severity": 0.9, "chance_boost": 0.06},
}


def injury_probability(player: Player, intensity: float, sprint_now: bool = False,
                       collision_now: bool = False, match_state: Optional[MatchState] = None) -> Tuple[float, Optional[str]]:
    """Compute injury probability from fatigue, proneness, workload, contact etc."""
    fatigue_contrib = player.fatigue * 0.06
    proneness = player.p_trait("injury_prone") * 0.05
    workload = clamp(player.minutes_played / 45.0 - 0.3) * 0.01
    if sprint_now:
        proneness += 0.02
    if collision_now:
        proneness += 0.08
    total_prob = 0.002 + fatigue_contrib + proneness + workload + intensity * 0.005

    # pick injury type proportional to severity
    if rand() < total_prob:
        type_roll = rand()
        if type_roll > 0.96:
            return 1.0, "serious"
        if type_roll > 0.85:
            return 1.0, "collision"
        if type_roll > 0.7:
            return 1.0, "fatigue_problem"
        if type_roll > 0.5:
            return 1.0, "muscle_issue"
        return 1.0, "minor_knock"
    return 0.0, None


# ============================================================================
#  SUBSTITUTION MANAGER  (Requirement #16)
# ============================================================================

def choose_substitution(team: Team, team_idx: int, state: MatchState) -> Optional[Tuple[Player, Player]]:
    """Decision: who comes off, who comes on, given game state & manager personality."""
    gd = state.goal_differential(team_idx)
    minute = state.minute
    personality = MANAGER_PERSONALITIES.get(team.manager_personality, MANAGER_PERSONALITIES["balanced"])
    bench = team.bench()
    if not bench:
        return None

    # Candidates to take off: highest fatigue, injured, or yellow-carded
    on = team.on_pitch()
    if not on:
        return None

    # Injury forces it
    injured = [p for p in on if p.injured and p.current_injury in ("muscle_issue", "fatigue_problem", "collision", "serious")]
    if injured and bench:
        return injured[0], pick_incomer(bench, team, team_idx, state)

    # Scoring search: find the "most replaceable" player
    def replace_score(p: Player) -> float:
        score = 0.0
        # Fatigue raises sub likelihood
        score += p.fatigue * 1.5
        # Yellow card increases it
        score += p.yellow_cards * 1.0
        # Positional preference based on game state
        if gd > 0:
            # winning: prefer defensive / wing reinforcements
            if p.position in ("FB", "CB", "DM", "W"):
                score += 0.3
        elif gd < 0:
            # losing: prefer attack
            if p.position in ("W", "ST", "AM", "CM"):
                score += 0.4
        # Conservative manager subs later; aggressive sooner
        score -= personality["sub_timing"] * 2
        return score

    # Timing gate: only from 55' onwards generally, but earlier for defensive need
    if minute < 55 and gd >= 0:
        return None
    if minute < 45 and gd >= 0:
        return None

    # Pick worst replacement candidate
    best = max(on, key=replace_score)
    if best.fatigue < 0.25 and best.yellow_cards == 0 and not best.injured:
        if minute < 65 and gd >= 0:
            return None  # too early / nothing wrong

    return best, pick_incomer(bench, team, team_idx, state)


def pick_incomer(bench: List[Player], team: Team, team_idx: int, state: MatchState) -> Player:
    """Pick a substitute suited to the game state."""
    gd = state.goal_differential(team_idx)
    if gd < 0:
        # need attack: prefer ST/W/AM
        for pos in ("ST", "W", "AM", "CM"):
            for p in bench:
                if p.position == pos and not p.injured:
                    return p
    elif gd > 0:
        for pos in ("CB", "DM", "FB", "W"):
            for p in bench:
                if p.position == pos and not p.injured:
                    return p
    # mixed/Player choice
    for p in bench:
        if not p.injured:
            return p
    return bench[0]


# ============================================================================
#  MATCH ENGINE  (Requirement #1 - the orchestrator)
# ============================================================================

class Match:
    """Runs a full simulated match between two teams."""

    def __init__(self, home: Team, away: Team, context: Optional[MatchContext] = None,
                 minutes: int = 90, referee_strictness: float = 0.5):
        self.home = home
        self.away = away
        self.context = context or MatchContext(home, away)
        self.context.referee_strictness = referee_strictness
        self.minutes = minutes
        self.state = MatchState()
        self.referee = Referee(referee_strictness)
        self.poss_model = PossessionModel(home, away, self.context)
        self.minute_resolution = 1.0  # sim minute = real minute (can add injury time)

        home.is_home = True
        away.is_home = False

    # ------------------------------------------------------------------
    def _intensity(self) -> float:
        """Overall match intensity 0..1 rising late in a close game."""
        ald = self.state.minute / self.minutes
        closeness = 1.0 - clamp(abs(self.state.score[0] - self.state.score[1]) / 3.0)
        return clamp(0.4 + 0.3 * ald + 0.3 * closeness)

    # ------------------------------------------------------------------
    def _possession_decider(self) -> int:
        """Decide which team wins the opening kick (just alternates / random)."""
        return _RNG.randint(0, 1)

    # ------------------------------------------------------------------
    def _update_state_effects(self, team_idx: int) -> None:
        """Requirement #11 & #12: apply score/minute-driven tactical & fatigue effects."""
        state = self.state
        team = self.home if team_idx == 0 else self.away

        urgency = state.team_urgency(team_idx)
        morale = state.team_morale(team_idx)
        minute = state.minute

        if team_idx == 0:
            state.home_tempo_mod = clamp(0.0 + 0.3 * urgency - (1 - morale) * 0.2)
            state.home_press_mod = clamp(0.0 + 0.4 * urgency)
            state.home_line_mod = clamp(0.5 + 0.3 * urgency - 0.15 * (1 - morale))
        else:
            state.away_tempo_mod = clamp(0.0 + 0.3 * urgency - (1 - morale) * 0.2)
            state.away_press_mod = clamp(0.0 + 0.4 * urgency)
            state.away_line_mod = clamp(0.5 + 0.3 * urgency - 0.15 * (1 - morale))

        # Fatigue accumulation across all starters
        for p in team.on_pitch():
            p.take_fatigue(0.012 + 0.008 * self._intensity())
            p.minutes_played += 1

    # ------------------------------------------------------------------
    def _do_possession(self, possession_team_idx: int) -> None:
        """Run one possession sequence and apply its consequences."""
        state = self.state
        poss = self.poss_model.run_possession(state, possession_team_idx)
        chain = poss.get("chain", [])
        result = poss.get("result", "turnover")

        # Record the causal chain (Requirement #20)
        state.add_event(chain)

        # Handle goal consequence
        if result == "goal":
            if poss["team"] == 0:
                state.score = (state.score[0] + 1, state.score[1])
            else:
                state.score = (state.score[0], state.score[1] + 1)
            # momentum swings to the scorer
            if poss["team"] == 0:
                state.momentum = clamp(state.momentum + 0.15)
            else:
                state.momentum = clamp(state.momentum - 0.15)
            state.add_event([f"GOAL {state.score[0]}-{state.score[1]}"])

        # Foul / card from intensity (Requirement #14)
        if rand() < self._foul_event_chance(poss):
            self._adjudicate_foul(poss["team"])

        # Injury checks (Requirement #15)
        self._check_injuries(poss)

    def _foul_event_chance(self, poss) -> float:
        # Fouls tied to intensity and possession pressure
        return clamp(0.05 + 0.1 * poss.get("xg", 0.0))

    def _adjudicate_foul(self, team_idx: int) -> None:
        state = self.state
        team = self.home if team_idx == 0 else self.away
        state.fouls[team_idx] += 1
        # which player fouled?
        if team.on_pitch():
            fouler = random.choice(team.on_pitch())
            severity = random.uniform(0.1, 0.7) + team.attr("physicality") * 0.3
            card = self.referee.adjudicate(severity, fouler.p_trait("temperament"),
                                           state, team_idx, state.cards)
            if card == "yellow":
                fouler.yellow_cards += 1
                state.cards[team_idx][0] += 1
                state.add_event([f"YELLOW {fouler.name}"])
            elif card == "red":
                fouler.red_card = True
                state.cards[team_idx][1] += 1
                state.add_event([f"RED {fouler.name}"])

    def _check_injuries(self, poss) -> None:
        state = self.state
        for team_idx, team in ((0, self.home), (1, self.away)):
            for p in team.on_pitch():
                prob, itype = injury_probability(p, self._intensity(),
                                                 sprint_now=rand() < 0.1)
                if itype:
                    p.injured = True
                    p.current_injury = itype
                    state.add_event([f"{p.name} {itype.replace('_', ' ')}"])

    # ------------------------------------------------------------------
    def simulate(self) -> MatchState:
        """Run the whole match minute by minute."""

        minutes = self.minutes
        # possession alternates/decided by momentum; start with a coin flip
        possession_team = self._possession_decider()

        for minute in range(1, minutes + 1):
            self.state.minute = minute

            # Update state-derived effects (fatigue, tactics) each minute
            for ti in (0, 1):
                self._update_state_effects(ti)

            # How many attacking sequences occur this minute (~2 typically)
            n_possessions = poisson(2.0 + 0.3 * self._intensity())
            n_possessions = max(1, min(4, n_possessions))
            for _ in range(n_possessions):
                # Choose who has it: base on possession battle (skill + momentum)
                p_home = self._possession_battle_prob()
                if rand() < p_home:
                    possession_team = 0
                else:
                    possession_team = 1
                self._do_possession(possession_team)

            # Substitutions opportunities around / after 60'
            if minute in (61, 70, 79, 88):
                for ti, team in ((0, self.home), (1, self.away)):
                    self._maybe_substitute(ti, team)

        # fill stats summary
        return self.state

    def _possession_battle_prob(self) -> float:
        """Probability home team wins the next possession, weighted by identity+momentum."""
        home_pos = self.home.attr("possession") * 0.5 + self.home.attr("build_up") * 0.3 + self.home.attr("creativity") * 0.2
        away_pos = self.away.attr("possession") * 0.5 + self.away.attr("build_up") * 0.3 + self.away.attr("creativity") * 0.2
        base = 0.5 + (home_pos - away_pos) * 0.28
        # home advantage (kept modest so it's present but not absurd)
        base += 0.015
        # momentum
        base += (self.state.momentum - 0.5) * 0.15
        # The trailing team presses harder and wins more balls back late (team 0 = home)
        delta = self.state.goal_differential(0)
        if abs(delta) >= 1 and self.state.minute > 60:
            base += 0.06 * delta
        return clamp(base)

    def _maybe_substitute(self, team_idx: int, team: Team) -> None:
        """Apply substitution decision (Requirement #16)."""
        sub = choose_substitution(team, team_idx, self.state)
        if sub:
            off, on = sub
            # Mark the outgoing player off and bring the substitute into the XI.
            off.subbed_off = True
            on.subbed_on_minute = self.state.minute
            try:
                idx = team.xi.index(off)
                team.xi[idx] = on
            except ValueError:
                # off no longer in the XI; just note the event
                pass
            self.state.add_event([f"SUB: {on.name} replaces {off.name}"])


# ============================================================================
#  STATS / SUMMARY  (Requirement #18 support)
# ============================================================================

def summarize(state: MatchState) -> Dict:
    """Extract a concise statistics dict from a final match state."""
    shots_home = sum(1 for t, _ in state.shots if t == 0)
    shots_away = sum(1 for t, _ in state.shots if t == 1)
    return {
        "score": state.score,
        "xg": [state.xg[0], state.xg[1]],
        "shots": [shots_home, shots_away],
        "on_target": state.on_target,
        "possession": [round(state.possession_percentage(0), 1),
                       round(state.possession_percentage(1), 1)],
        "fouls": state.fouls,
        "cards": state.cards,
        "corners": state.corners,
        "touches_final_third": state.touches_final_third,
        "progressive_passes": state.progressive_passes,
        "high_turnovers": state.high_turnovers,
        "penalty_area_entries": state.penalty_area_entries,
        "wing_attacks": state.wing_attacks,
        "central_attacks": state.central_attacks,
        "interceptions": state.interceptions,
    }


# ============================================================================
#  TEAM BUILDER & PRESETS  (Requirement #2)
# ============================================================================

def make_player(name, position, attributes: Dict[str, float],
                personality: Optional[Dict[str, float]] = None, age=25) -> Player:
    return Player(name=name, position=position, attributes=attributes,
                  personality=personality or {}, age=age)


def make_team(name, base_attributes: Dict[str, float], tactic_name: str,
              players: List[Player], manager="balanced", is_home=False) -> Team:
    tactic = TACTICS[tactic_name]
    # scale base attrs to 0..100 if user provides 0..1? We'll assume 0..100.
    attrs = dict(base_attributes)
    return Team(name=name, attributes=attrs, tactic=tactic, players=players,
                manager_personality=manager, is_home=is_home)


# ============================================================================
#  BENCHMARK TESTING  (Requirement #18)
# ============================================================================

def run_benchmark(home: Team, away: Team, n_matches: int = 10000,
                  seed: Optional[int] = None) -> Dict:
    """Run n_matches between the same two teams and aggregate results."""
    if seed is not None:
        set_seed(seed)

    results = {
        "home_wins": 0, "draws": 0, "away_wins": 0,
        "home_goals": 0, "away_goals": 0,
        "home_xg": 0.0, "away_xg": 0.0,
        "home_shots": 0, "away_shots": 0,
        "home_possession": 0.0, "away_possession": 0.0,
        "home_cards": 0, "away_cards": 0,
        "home_corners": 0, "away_corners": 0,
    }

    for _ in range(n_matches):
        home.reset_match_state()
        away.reset_match_state()
        m = Match(home, away, referee_strictness=uniform(0.2, 0.8))
        state = m.simulate()
        s = summarize(state)

        h, a = s["score"]
        results["home_goals"] += h
        results["away_goals"] += a
        results["home_xg"] += s["xg"][0]
        results["away_xg"] += s["xg"][1]
        results["home_shots"] += s["shots"][0]
        results["away_shots"] += s["shots"][1]
        results["home_possession"] += s["possession"][0]
        results["away_possession"] += s["possession"][1]
        results["home_cards"] += s["cards"][0][0] + s["cards"][0][1]
        results["away_cards"] += s["cards"][1][0] + s["cards"][1][1]
        results["home_corners"] += s["corners"][0]
        results["away_corners"] += s["corners"][1]

        if h > a:
            results["home_wins"] += 1
        elif h < a:
            results["away_wins"] += 1
        else:
            results["draws"] += 1

    n = n_matches
    pct = lambda v: round(100.0 * v / n, 2)
    return {
        "n": n,
        "home_win_pct": pct(results["home_wins"]),
        "draw_pct": pct(results["draws"]),
        "away_win_pct": pct(results["away_wins"]),
        "avg_home_goals": round(results["home_goals"] / n, 2),
        "avg_away_goals": round(results["away_goals"] / n, 2),
        "avg_home_xg": round(results["home_xg"] / n, 3),
        "avg_away_xg": round(results["away_xg"] / n, 3),
        "avg_home_shots": round(results["home_shots"] / n, 1),
        "avg_away_shots": round(results["away_shots"] / n, 1),
        "avg_home_possession": round(results["home_possession"] / n, 1),
        "avg_away_possession": round(results["away_possession"] / n, 1),
        "avg_home_cards": round(results["home_cards"] / n, 2),
        "avg_away_cards": round(results["away_cards"] / n, 2),
        "avg_home_corners": round(results["home_corners"] / n, 1),
        "avg_away_corners": round(results["away_corners"] / n, 1),
    }


# ============================================================================
#  SAMPLE TEAMS  (for quick demos / tests)
# ============================================================================

def _base_squad(name_prefix: str, level=0.7) -> List[Player]:
    """Generate a generic squad of 18 players at a given quality level (0..1)."""
    def r(mult):
        return 100 * clamp(level + (rand() - 0.5) * 0.2 * (1 - level) * 2)

    positions = ["GK", "CB", "CB", "FB", "FB", "DM", "CM", "CM", "W", "W", "ST",
                 "GK", "CB", "CM", "W", "ST", "FB", "DM"]
    names = []
    for i, pos in enumerate(positions):
        names.append(f"{name_prefix} {pos}{i}")
    players = []
    for i, (pos, nm) in enumerate(zip(positions, names)):
        if pos == "GK":
            attrs = {k: r(level) for k in GK_ATTRIBUTES}
        else:
            attrs = {k: r(level) for k in OUTFIELD_ATTRIBUTES}
        players.append(make_player(nm, pos, attrs))
    return players


def default_teams() -> Tuple[Team, Team]:
    """Two sample teams suitable for quick testing."""
    home_players = _base_squad("Home", 0.7)
    away_players = _base_squad("Away", 0.55)

    home_attrs = {"attack": 78, "defense": 74, "possession": 75, "build_up": 80,
                  "pressing": 65, "counterattack": 60, "width": 70, "crossing": 65,
                  "set_pieces": 70, "transition_defense": 62, "transition_attack": 68,
                  "defensive_line": 70, "tempo": 66, "creativity": 74, "physicality": 68,
                  "composure": 72}
    away_attrs = {"attack": 62, "defense": 70, "possession": 55, "build_up": 55,
                  "pressing": 72, "counterattack": 75, "width": 60, "crossing": 62,
                  "set_pieces": 65, "transition_defense": 74, "transition_attack": 78,
                  "defensive_line": 78, "tempo": 74, "creativity": 60, "physicality": 74,
                  "composure": 60}

    home = make_team("Technical FC", home_attrs, "possession", home_players, manager="tactician")
    away = make_team("Pressing United", away_attrs, "gegenpress", away_players, manager="aggressive")
    return home, away


def demo_teams() -> Tuple[Team, Team]:
    """Two stylised, very different teams for narrative tests."""
    # Spain-like tiki-taka possession team
    spain_players = _base_squad("Spain", 0.8)
    spain_attrs = {"attack": 79, "defense": 73, "possession": 88, "build_up": 90,
                   "pressing": 70, "counterattack": 50, "width": 74, "crossing": 60,
                   "set_pieces": 65, "transition_defense": 62, "transition_attack": 70,
                   "defensive_line": 72, "tempo": 55, "creativity": 86, "physicality": 60,
                   "composure": 80}
    spain = make_team("La Roja", spain_attrs, "possession", spain_players, manager="tactician")

    # Germany-like vertical/direct team
    germany_players = _base_squad("Germany", 0.78)
    germany_attrs = {"attack": 80, "defense": 72, "possession": 62, "build_up": 65,
                     "pressing": 82, "counterattack": 74, "width": 72, "crossing": 66,
                     "set_pieces": 75, "transition_defense": 76, "transition_attack": 84,
                     "defensive_line": 82, "tempo": 80, "creativity": 74, "physicality": 74,
                     "composure": 70}
    germany = make_team("Die Mannschaft", germany_attrs, "gegenpress", germany_players, manager="aggressive")
    return spain, germany


# ============================================================================
#  SAMPLE / DEMO ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("WORLD SOCCER - Cause-and-effect match simulator")
    print("=" * 60)

    # Demo with sample teams
    h, a = demo_teams()
    m = Match(h, a, referee_strictness=0.5)
    set_seed(42)
    state = m.simulate()
    s = summarize(state)

    print(f"\n{h.name} {s['score'][0]} - {s['score'][1]} {a.name}")
    print("-" * 60)
    print(f"xG:        {h.name} {s['xg'][0]:.2f} | {a.name} {s['xg'][1]:.2f}")
    print(f"Shots:     {s['shots'][0]} | {s['shots'][1]}")
    print(f"On target: {s['on_target'][0]} | {s['on_target'][1]}")
    print(f"Possession:{s['possession'][0]}% | {s['possession'][1]}%")
    print(f"Fouls:     {s['fouls'][0]} | {s['fouls'][1]}")
    print(f"Cards:     {s['cards'][0]} | {s['cards'][1]}")
    print(f"Corners:   {s['corners'][0]} | {s['corners'][1]}")
    print("-" * 60)

    # Show the causal chain for goals (Requirement #20)
    print("\nGOAL CAUSAL CHAINS (Requirement #20):")
    for ev in state.events:
        text = " | ".join(ev["chain"])
        if "GOAL" in text:
            print(f"  [{ev['minute']}'] {text}")

    # Quick benchmark (fewer games for a demo)
    print("\n" + "=" * 60)
    print("BENCHMARK: 800 matches (demo set)")
    print("=" * 60)
    bench = run_benchmark(h, a, n_matches=800, seed=1)
    for k, v in bench.items():
        print(f"  {k}: {v}")
