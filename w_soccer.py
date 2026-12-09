"""
Football Match Simulation Engine
A realistic football match simulator with tactical depth, player attributes,
and emergent gameplay.
"""

import random
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict
import json

# ============================================================================
# ENUMS AND CONSTANTS
# ============================================================================

class PitchZone(Enum):
    """Pitch zones for positional tracking"""
    DEFENSIVE_LEFT = "defensive_left"
    DEFENSIVE_CENTER = "defensive_center"
    DEFENSIVE_RIGHT = "defensive_right"
    MIDDLE_LEFT = "middle_left"
    MIDDLE_CENTER = "middle_center"
    MIDDLE_RIGHT = "middle_right"
    ATTACKING_LEFT = "attacking_left"
    ATTACKING_HALFSPACE_LEFT = "attacking_halfspace_left"
    ATTACKING_CENTER = "attacking_center"
    ATTACKING_HALFSPACE_RIGHT = "attacking_halfspace_right"
    ATTACKING_RIGHT = "attacking_right"
    PENALTY_AREA = "penalty_area"

class ActionType(Enum):
    PASS = "pass"
    CARRY = "carry"
    DRIBBLE = "dribble"
    SWITCH = "switch"
    THROUGH_BALL = "through_ball"
    CROSS = "cross"
    SHOT = "shot"
    FOUL = "foul"
    TURNOVER = "turnover"
    INTERCEPTION = "interception"
    CLEARANCE = "clearance"
    HEADER = "header"

class TacticalStyle(Enum):
    POSSESSION = "possession"
    HIGH_PRESS = "high_press"
    GEGENPRESS = "gegenpress"
    LOW_BLOCK = "low_block"
    MID_BLOCK = "mid_block"
    DIRECT = "direct"
    COUNTERATTACK = "counterattack"
    WING_PLAY = "wing_play"
    OVERLAPPING = "overlapping"
    CROSS_HEAVY = "cross_heavy"
    VERTICAL = "vertical"

class MatchState(Enum):
    PRE_MATCH = "pre_match"
    FIRST_HALF = "first_half"
    HALF_TIME = "half_time"
    SECOND_HALF = "second_half"
    FULL_TIME = "full_time"
    EXTRA_TIME = "extra_time"
    PENALTIES = "penalties"

class ShotResult(Enum):
    GOAL = "goal"
    SAVE = "save"
    MISS = "miss"
    BLOCK = "block"
    POST = "post"
    WIDE = "wide"
    OVER = "over"

class InjuryType(Enum):
    NONE = "none"
    MINOR_KNOCK = "minor_knock"
    MUSCLE_ISSUE = "muscle_issue"
    FATIGUE_RELATED = "fatigue_related"
    COLLISION_INJURY = "collision_injury"
    SERIOUS_INJURY = "serious_injury"

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class PlayerAttributes:
    """Comprehensive player attributes"""
    # Technical
    finishing: float = 50
    shot_power: float = 50
    positioning: float = 50
    dribbling: float = 50
    passing: float = 50
    vision: float = 50
    crossing: float = 50
    ball_control: float = 50
    heading: float = 50
    
    # Physical
    acceleration: float = 50
    sprint_speed: float = 50
    strength: float = 50
    stamina: float = 80
    agility: float = 50
    balance: float = 50
    
    # Defensive
    defensive_awareness: float = 50
    tackling: float = 50
    marking: float = 50
    interceptions: float = 50
    
    # Mental
    composure: float = 50
    aggression: float = 50
    decision_making: float = 50
    concentration: float = 50
    
    # Goalkeeper specific
    positioning_gk: float = 50
    reflexes: float = 50
    handling: float = 50
    one_on_ones: float = 50
    cross_claiming: float = 50
    distribution: float = 50
    sweeping: float = 50
    
    def get_overall(self) -> float:
        """Calculate overall rating"""
        attrs = [
            self.finishing, self.shot_power, self.positioning, self.dribbling,
            self.passing, self.vision, self.crossing, self.ball_control,
            self.heading, self.acceleration, self.sprint_speed, self.strength,
            self.stamina, self.agility, self.balance, self.defensive_awareness,
            self.tackling, self.marking, self.interceptions, self.composure,
            self.aggression, self.decision_making, self.concentration
        ]
        return sum(attrs) / len(attrs)

@dataclass
class GoalkeeperAttributes:
    """Specialized goalkeeper attributes"""
    positioning: float = 50
    reflexes: float = 50
    handling: float = 50
    one_on_ones: float = 50
    cross_claiming: float = 50
    distribution: float = 50
    sweeping: float = 50
    shot_stopping: float = 50
    
    def get_overall(self) -> float:
        attrs = [self.positioning, self.reflexes, self.handling, self.one_on_ones,
                self.cross_claiming, self.distribution, self.sweeping, self.shot_stopping]
        return sum(attrs) / len(attrs)

@dataclass
class Player:
    """Football player with attributes and state"""
    name: str
    position: str
    attributes: PlayerAttributes
    number: int = 0
    age: int = 25
    nationality: str = ""
    
    # Match state
    fatigue: float = 100.0  # 0-100
    morale: float = 70.0    # 0-100
    form: float = 70.0      # 0-100
    minutes_played: int = 0
    goals: int = 0
    assists: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    shots: int = 0
    passes: int = 0
    tackles: int = 0
    interceptions: int = 0
    dribbles: int = 0
    fouls: int = 0
    
    # Personality traits (0-100)
    composure_trait: float = 50
    risk_taking: float = 50
    consistency: float = 50
    big_game_mentality: float = 50
    aggression_trait: float = 50
    creativity: float = 50
    decision_making_trait: float = 50
    work_rate: float = 50
    leadership: float = 50
    temperament: float = 50
    injury_prone: float = 50
    
    is_injured: bool = False
    injury_type: InjuryType = InjuryType.NONE
    injury_remaining: int = 0
    is_suspended: bool = False
    
    def get_effective_attribute(self, attr_name: str, fatigue_factor: float = 1.0) -> float:
        """Get attribute value adjusted for fatigue and form"""
        base = getattr(self.attributes, attr_name, 50)
        fatigue_penalty = 1 - (100 - self.fatigue) * 0.003
        form_bonus = 1 + (self.form - 50) * 0.002
        return base * fatigue_penalty * form_bonus * fatigue_factor

@dataclass
class Team:
    """Football team with tactics and players"""
    name: str
    players: List[Player]
    tactics: Dict[str, Any]
    tactical_style: TacticalStyle
    
    # Team identity attributes
    attack: float = 50
    defense: float = 50
    possession_style: float = 50
    build_up: float = 50
    pressing: float = 50
    counterattack: float = 50
    width: float = 50
    crossing: float = 50
    set_pieces: float = 50
    transition_defense: float = 50
    transition_attack: float = 50
    defensive_line: float = 50
    tempo: float = 50
    creativity: float = 50
    physicality: float = 50
    composure: float = 50
    
    # Match state
    goals: int = 0
    shots: int = 0
    shots_on_target: int = 0
    possession: float = 0
    xG: float = 0
    corners: int = 0
    fouls: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    passes_completed: int = 0
    passes_attempted: int = 0
    tackles_won: int = 0
    interceptions_made: int = 0
    offsides: int = 0
    
    # Match state
    momentum: float = 50
    tactical_risk: float = 50
    pressing_intensity: float = 50
    
    def get_goal_keeper(self) -> Optional[Player]:
        """Get the goalkeeper"""
        for player in self.players:
            if player.position == "GK":
                return player
        return None
    
    def get_players_by_position(self, position: str) -> List[Player]:
        """Get players by position"""
        return [p for p in self.players if p.position == position]

@dataclass
class MatchContext:
    """Match context and state"""
    home_team: Team
    away_team: Team
    minute: int = 0
    state: MatchState = MatchState.PRE_MATCH
    score_home: int = 0
    score_away: int = 0
    possession_home: float = 0
    possession_away: float = 0
    
    # Match events
    events: List[Dict] = field(default_factory=list)
    chances: List[Dict] = field(default_factory=list)
    shots: List[Dict] = field(default_factory=list)
    goals: List[Dict] = field(default_factory=list)
    
    # Statistics
    stats: Dict = field(default_factory=dict)
    
    # State
    fatigue_home: float = 100
    fatigue_away: float = 100
    momentum_home: float = 50
    momentum_away: float = 50
    
    # Tactical adjustments
    home_risk: float = 50
    away_risk: float = 50
    
    # Referee
    referee_strictness: float = 50
    
    def get_team_ball(self) -> Optional[Team]:
        """Get team currently in possession (simplified)"""
        # This would be tracked in a real implementation
        return None

# ============================================================================
# MATCH ENGINE CORE
# ============================================================================

class PossessionModel:
    """Models possession as a chain of actions"""
    
    def __init__(self, match_context: MatchContext):
        self.context = match_context
        self.action_chain = []
        self.possession_length = 0
        self.current_team = None
        self.zone = PitchZone.MIDDLE_CENTER
        
    def calculate_possession_probability(self, team: Team, opponent: Team) -> float:
        """Calculate probability of maintaining possession"""
        # Team's possession ability
        possession_skill = (
            team.possession_style * 0.4 +
            team.build_up * 0.3 +
            team.composure * 0.15 +
            team.creativity * 0.15
        ) / 100
        
        # Opponent pressing
        pressing_pressure = opponent.pressing / 100
        
        # Tactical matchup
        if opponent.tactical_style == TacticalStyle.HIGH_PRESS:
            pressing_pressure *= 1.2
        elif opponent.tactical_style == TacticalStyle.GEGENPRESS:
            pressing_pressure *= 1.3
        
        # Fatigue effect
        fatigue_factor = 1 - (100 - team.fatigue) * 0.005
        
        # Momentum effect
        momentum_factor = 1 + (team.momentum - 50) * 0.003
        
        # Base probability
        base_prob = possession_skill * (1 - pressing_pressure * 0.5)
        base_prob = max(0.2, min(0.95, base_prob))
        base_prob *= fatigue_factor * momentum_factor
        
        return base_prob
    
    def generate_action_sequence(self, team: Team, opponent: Team, 
                                 max_actions: int = 20) -> List[Dict]:
        """Generate a sequence of actions for a possession"""
        actions = []
        pos_prob = self.calculate_possession_probability(team, opponent)
        
        for i in range(max_actions):
            # Determine action type based on team style and position
            action = self._determine_action(team, opponent, i, actions)
            actions.append(action)
            
            # Check if possession continues
            if random.random() > pos_prob:
                # Turnover
                actions.append({"type": ActionType.TURNOVER, "team": team})
                break
            
            # Check for shot
            if action["type"] == ActionType.SHOT:
                break
            
        return actions
    
    def _determine_action(self, team: Team, opponent: Team, 
                          action_index: int, previous_actions: List[Dict]) -> Dict:
        """Determine the next action based on context"""
        # Risk increases with possession length
        risk_factor = min(1.0, action_index / 15)
        
        # Team style influences action choice
        if team.tactical_style == TacticalStyle.POSSESSION:
            action_probs = {
                ActionType.PASS: 0.45,
                ActionType.CARRY: 0.15,
                ActionType.DRIBBLE: 0.10,
                ActionType.SWITCH: 0.10,
                ActionType.THROUGH_BALL: 0.05,
                ActionType.CROSS: 0.05,
                ActionType.SHOT: 0.05,
                ActionType.FOUL: 0.05,
            }
        elif team.tactical_style == TacticalStyle.COUNTERATTACK:
            action_probs = {
                ActionType.PASS: 0.30,
                ActionType.CARRY: 0.20,
                ActionType.DRIBBLE: 0.15,
                ActionType.THROUGH_BALL: 0.15,
                ActionType.CROSS: 0.08,
                ActionType.SHOT: 0.07,
                ActionType.FOUL: 0.05,
            }
        elif team.tactical_style == TacticalStyle.WING_PLAY:
            action_probs = {
                ActionType.PASS: 0.30,
                ActionType.CARRY: 0.15,
                ActionType.DRIBBLE: 0.15,
                ActionType.CROSS: 0.20,
                ActionType.SWITCH: 0.08,
                ActionType.SHOT: 0.07,
                ActionType.FOUL: 0.05,
            }
        else:
            # Balanced
            action_probs = {
                ActionType.PASS: 0.35,
                ActionType.CARRY: 0.15,
                ActionType.DRIBBLE: 0.12,
                ActionType.SWITCH: 0.08,
                ActionType.THROUGH_BALL: 0.08,
                ActionType.CROSS: 0.08,
                ActionType.SHOT: 0.07,
                ActionType.FOUL: 0.07,
            }
        
        # Adjust based on position in possession
        if action_index < 3:
            # Early in possession: safer actions
            action_probs[ActionType.PASS] += 0.10
            action_probs[ActionType.THROUGH_BALL] -= 0.05
            action_probs[ActionType.SHOT] -= 0.03
        elif action_index > 10:
            # Late in possession: more aggressive
            action_probs[ActionType.SHOT] += 0.10
            action_probs[ActionType.THROUGH_BALL] += 0.05
            action_probs[ActionType.PASS] -= 0.10
        
        # Normalize
        total = sum(action_probs.values())
        action_probs = {k: v/total for k, v in action_probs.items()}
        
        # Choose action
        rand = random.random()
        cumulative = 0
        for action, prob in action_probs.items():
            cumulative += prob
            if rand < cumulative:
                return {
                    "type": action,
                    "team": team,
                    "zone": self.zone,
                    "timestamp": len(previous_actions)
                }
        
        return {"type": ActionType.PASS, "team": team, "zone": self.zone, "timestamp": len(previous_actions)}

class ChanceQualityModel:
    """Models chance quality based on situation"""
    
    def __init__(self, match_context: MatchContext):
        self.context = match_context
        
    def calculate_chance_quality(self, action: Dict, team: Team, opponent: Team) -> float:
        """Calculate xG for a chance"""
        # Base xG based on distance and angle
        base_xg = self._get_base_xg(action)
        
        # Modifiers
        pressure_modifier = self._calculate_pressure_modifier(action, opponent)
        assist_modifier = self._calculate_assist_modifier(action)
        body_part_modifier = self._calculate_body_part_modifier(action)
        defensive_pressure = self._calculate_defensive_pressure(action, opponent)
        
        # Team quality modifier
        team_quality = team.attack / 100
        
        # Calculate final xG
        xg = base_xg * pressure_modifier * assist_modifier * body_part_modifier
        xg *= defensive_pressure
        xg *= (0.8 + 0.2 * team_quality)
        
        # Clamp
        return max(0.01, min(0.95, xg))
    
    def _get_base_xg(self, action: Dict) -> float:
        """Get base xG from position"""
        zone = action.get("zone", PitchZone.MIDDLE_CENTER)
        
        # Distance mapping (simplified)
        xg_map = {
            PitchZone.PENALTY_AREA: 0.30,
            PitchZone.ATTACKING_CENTER: 0.15,
            PitchZone.ATTACKING_HALFSPACE_LEFT: 0.12,
            PitchZone.ATTACKING_HALFSPACE_RIGHT: 0.12,
            PitchZone.ATTACKING_LEFT: 0.08,
            PitchZone.ATTACKING_RIGHT: 0.08,
            PitchZone.MIDDLE_CENTER: 0.04,
            PitchZone.MIDDLE_LEFT: 0.03,
            PitchZone.MIDDLE_RIGHT: 0.03,
        }
        
        return xg_map.get(zone, 0.02)
    
    def _calculate_pressure_modifier(self, action: Dict, opponent: Team) -> float:
        """Calculate pressure from defenders"""
        pressure = opponent.pressing / 100
        return 1 - pressure * 0.4
    
    def _calculate_assist_modifier(self, action: Dict) -> float:
        """Modifier based on assist type"""
        assist_type = action.get("assist_type", "normal")
        modifiers = {
            "through_ball": 1.3,
            "cross": 1.2,
            "normal": 1.0,
            "deflection": 0.7,
            "rebound": 0.8,
        }
        return modifiers.get(assist_type, 1.0)
    
    def _calculate_body_part_modifier(self, action: Dict) -> float:
        """Modifier based on body part"""
        body_part = action.get("body_part", "foot")
        modifiers = {
            "foot": 1.0,
            "head": 0.8,
            "chest": 0.6,
            "other": 0.4,
        }
        return modifiers.get(body_part, 1.0)
    
    def _calculate_defensive_pressure(self, action: Dict, opponent: Team) -> float:
        """Calculate defensive pressure"""
        base_pressure = opponent.defense / 100
        return 1 - base_pressure * 0.3

class ShotModel:
    """Models shot outcomes"""
    
    def __init__(self, match_context: MatchContext):
        self.context = match_context
        
    def simulate_shot(self, team: Team, opponent: Team, 
                     shooter: Player, chance_quality: float) -> ShotResult:
        """Simulate a shot outcome"""
        # Calculate shot quality
        shot_quality = self._calculate_shot_quality(shooter, chance_quality, team, opponent)
        
        # Get goalkeeper
        gk = opponent.get_goal_keeper()
        if gk:
            gk_quality = self._calculate_gk_quality(gk, chance_quality)
        else:
            gk_quality = 0.5
        
        # Determine outcome
        rand = random.random()
        
        # Goal probability based on shot quality and GK quality
        goal_prob = shot_quality * (1 - gk_quality * 0.6)
        goal_prob = max(0.01, min(0.8, goal_prob))
        
        if rand < goal_prob:
            return ShotResult.GOAL
        
        # Save probability
        save_prob = gk_quality * 0.5 * (1 - shot_quality * 0.3)
        save_prob = max(0.05, min(0.7, save_prob))
        
        if rand < goal_prob + save_prob:
            return ShotResult.SAVE
        
        # Block probability
        block_prob = (opponent.defense / 100) * 0.2
        if rand < goal_prob + save_prob + block_prob:
            return ShotResult.BLOCK
        
        # Post probability
        post_prob = 0.05
        if rand < goal_prob + save_prob + block_prob + post_prob:
            return ShotResult.POST
        
        # Miss/wide/over
        return random.choice([ShotResult.MISS, ShotResult.WIDE, ShotResult.OVER])
    
    def _calculate_shot_quality(self, shooter: Player, chance_quality: float,
                               team: Team, opponent: Team) -> float:
        """Calculate shot quality from shooter attributes and situation"""
        # Shooter attributes
        finishing = shooter.get_effective_attribute("finishing")
        shot_power = shooter.get_effective_attribute("shot_power")
        composure = shooter.get_effective_attribute("composure")
        
        # Fatigue effect
        fatigue_effect = 1 - (100 - shooter.fatigue) * 0.005
        
        # Form effect
        form_effect = 1 + (shooter.form - 50) * 0.002
        
        # Chance quality
        chance_effect = chance_quality
        
        # Team support
        team_effect = team.attack / 100
        
        # Calculate
        quality = (
            finishing * 0.4 +
            shot_power * 0.15 +
            composure * 0.15 +
            chance_effect * 30
        ) / 100
        
        quality *= fatigue_effect * form_effect * (0.8 + 0.2 * team_effect)
        
        return max(0.05, min(0.95, quality))
    
    def _calculate_gk_quality(self, goalkeeper: Player, chance_quality: float) -> float:
        """Calculate goalkeeper quality for the situation"""
        reflexes = goalkeeper.get_effective_attribute("reflexes")
        positioning = goalkeeper.get_effective_attribute("positioning_gk")
        handling = goalkeeper.get_effective_attribute("handling")
        one_on_ones = goalkeeper.get_effective_attribute("one_on_ones")
        
        # Different attributes matter more for different chances
        if chance_quality > 0.3:
            # Close range - reflexes matter more
            quality = reflexes * 0.4 + positioning * 0.3 + one_on_ones * 0.3
        else:
            # Long range - positioning matters more
            quality = positioning * 0.5 + reflexes * 0.3 + handling * 0.2
        
        return quality / 100

class TacticsEngine:
    """Handles tactical interactions and adjustments"""
    
    def __init__(self, match_context: MatchContext):
        self.context = match_context
        
    def calculate_tactical_matchup(self, team: Team, opponent: Team) -> Dict[str, float]:
        """Calculate tactical matchup effects"""
        effects = {
            "possession_modifier": 1.0,
            "pressing_effectiveness": 1.0,
            "defensive_stability": 1.0,
            "counterattack_threat": 1.0,
            "width_advantage": 1.0,
        }
        
        # High press vs possession
        if team.tactical_style == TacticalStyle.HIGH_PRESS:
            if opponent.tactical_style == TacticalStyle.POSSESSION:
                effects["pressing_effectiveness"] = 1.3
                effects["possession_modifier"] = 0.7
            elif opponent.tactical_style == TacticalStyle.LOW_BLOCK:
                effects["pressing_effectiveness"] = 0.6
                effects["defensive_stability"] = 1.2
        
        # Low block vs wing play
        if team.tactical_style == TacticalStyle.LOW_BLOCK:
            if opponent.tactical_style == TacticalStyle.WING_PLAY:
                effects["width_advantage"] = 0.7
                effects["defensive_stability"] = 1.2
            elif opponent.tactical_style == TacticalStyle.COUNTERATTACK:
                effects["counterattack_threat"] = 0.5
                effects["possession_modifier"] = 0.8
        
        # Counterattack vs high line
        if team.tactical_style == TacticalStyle.COUNTERATTACK:
            if opponent.tactical_style == TacticalStyle.HIGH_PRESS:
                effects["counterattack_threat"] = 1.5
                effects["pressing_effectiveness"] = 0.6
        
        # Direct vs possession
        if team.tactical_style == TacticalStyle.DIRECT:
            if opponent.tactical_style == TacticalStyle.POSSESSION:
                effects["possession_modifier"] = 0.6
                effects["counterattack_threat"] = 1.3
        
        return effects
    
    def adjust_tactics_for_match_state(self, team: Team, opponent: Team, 
                                      context: MatchContext) -> Dict[str, float]:
        """Adjust tactics based on match state"""
        adjustments = {
            "risk": 50,
            "pressing": 50,
            "defensive_line": 50,
            "tempo": 50,
        }
        
        # Score difference
        if team == context.home_team:
            goal_diff = context.score_home - context.score_away
        else:
            goal_diff = context.score_away - context.score_home
        
        # Time remaining
        time_remaining = 90 - context.minute
        
        if goal_diff < 0:
            # Losing - become more aggressive
            urgency = min(1.0, abs(goal_diff) / 2)
            adjustments["risk"] = 50 + urgency * 40
            adjustments["pressing"] = 50 + urgency * 30
            adjustments["defensive_line"] = 50 + urgency * 20
            adjustments["tempo"] = 50 + urgency * 40
            
        elif goal_diff > 0:
            # Winning - become more conservative
            comfort = min(1.0, goal_diff / 2)
            if time_remaining < 15:
                adjustments["risk"] = 50 - comfort * 30
                adjustments["pressing"] = 50 - comfort * 20
                adjustments["defensive_line"] = 50 - comfort * 20
                adjustments["tempo"] = 50 - comfort * 30
        else:
            # Drawing - slight adjustments based on time
            if time_remaining < 10:
                # Late draw - take some risk
                adjustments["risk"] = 60
                adjustments["pressing"] = 60
                adjustments["tempo"] = 60
        
        return adjustments

class MatchEngine:
    """Main match simulation engine"""
    
    def __init__(self, home_team: Team, away_team: Team, 
                 referee_strictness: float = 50):
        self.home_team = home_team
        self.away_team = away_team
        self.context = MatchContext(home_team, away_team)
        self.context.referee_strictness = referee_strictness
        
        # Models
        self.possession_model = PossessionModel(self.context)
        self.chance_model = ChanceQualityModel(self.context)
        self.shot_model = ShotModel(self.context)
        self.tactics_engine = TacticsEngine(self.context)
        
        # Match state
        self.minute = 0
        self.events = []
        self.current_phase = "build_up"
        
    def simulate_match(self) -> MatchContext:
        """Simulate a full match"""
        self.context.state = MatchState.FIRST_HALF
        
        # First half
        for minute in range(1, 46):
            self._simulate_minute(minute)
            
        self.context.state = MatchState.HALF_TIME
        
        # Half-time adjustments
        self._half_time_adjustments()
        
        # Second half
        self.context.state = MatchState.SECOND_HALF
        for minute in range(46, 91):
            self._simulate_minute(minute)
            
        self.context.state = MatchState.FULL_TIME
        
        # Add stoppage time (simplified)
        stoppage = random.randint(1, 5)
        for minute in range(91, 91 + stoppage):
            if self._simulate_minute(minute):
                break
        
        return self.context
    
    def _simulate_minute(self, minute: int) -> bool:
        """Simulate a single minute of play"""
        self.minute = minute
        
        # Check for stoppage (simplified)
        if random.random() < 0.1:
            return False
        
        # Determine possession (simplified - alternate)
        if random.random() < 0.5:
            team = self.home_team
            opponent = self.away_team
            team_name = "home"
        else:
            team = self.away_team
            opponent = self.home_team
            team_name = "away"
        
        # Update fatigue
        self._update_fatigue(team, opponent, minute)
        
        # Update momentum
        self._update_momentum(team, opponent)
        
        # Adjust tactics based on match state
        home_adjustments = self.tactics_engine.adjust_tactics_for_match_state(
            self.home_team, self.away_team, self.context
        )
        away_adjustments = self.tactics_engine.adjust_tactics_for_match_state(
            self.away_team, self.home_team, self.context
        )
        
        # Apply tactical adjustments
        self.home_team.tactical_risk = home_adjustments["risk"] / 100
        self.away_team.tactical_risk = away_adjustments["risk"] / 100
        
        # Calculate tactical matchup
        matchup = self.tactics_engine.calculate_tactical_matchup(team, opponent)
        
        # Generate possession sequence
        possession_length = random.randint(1, 15)
        actions = self.possession_model.generate_action_sequence(
            team, opponent, possession_length
        )
        
        # Process actions
        for action in actions:
            self._process_action(action, team, opponent, minute)
        
        # Update statistics
        self._update_stats(team, opponent)
        
        return True
    
    def _process_action(self, action: Dict, team: Team, opponent: Team, minute: int):
        """Process a single action"""
        action_type = action["type"]
        
        if action_type == ActionType.PASS:
            self._process_pass(team, opponent)
        elif action_type == ActionType.CARRY:
            self._process_carry(team, opponent)
        elif action_type == ActionType.DRIBBLE:
            self._process_dribble(team, opponent)
        elif action_type == ActionType.SWITCH:
            self._process_switch(team, opponent)
        elif action_type == ActionType.THROUGH_BALL:
            self._process_through_ball(team, opponent)
        elif action_type == ActionType.CROSS:
            self._process_cross(team, opponent)
        elif action_type == ActionType.SHOT:
            self._process_shot(team, opponent, minute)
        elif action_type == ActionType.FOUL:
            self._process_foul(team, opponent)
        elif action_type == ActionType.TURNOVER:
            self._process_turnover(team, opponent)
    
    def _process_pass(self, team: Team, opponent: Team):
        """Process a pass"""
        completion_prob = 0.7 + (team.build_up / 100) * 0.2
        completion_prob *= (1 - (100 - team.fatigue) * 0.002)
        
        if random.random() < completion_prob:
            team.passes_completed += 1
            team.passes_attempted += 1
        else:
            team.passes_attempted += 1
    
    def _process_carry(self, team: Team, opponent: Team):
        """Process a carry"""
        # Simple success check
        success_prob = 0.5 + (team.attack / 100) * 0.3
        success_prob *= (1 - (opponent.defense / 100) * 0.2)
        
        if random.random() < success_prob:
            # Progress the ball
            pass
    
    def _process_dribble(self, team: Team, opponent: Team):
        """Process a dribble"""
        success_prob = 0.4 + (team.attack / 100) * 0.2
        success_prob *= (1 - (opponent.defense / 100) * 0.3)
        
        if random.random() < success_prob:
            # Successful dribble
            pass
        else:
            # Lost ball
            self._process_turnover(team, opponent)
    
    def _process_switch(self, team: Team, opponent: Team):
        """Process a switch of play"""
        completion_prob = 0.5 + (team.build_up / 100) * 0.3
        completion_prob *= (1 - (opponent.pressing / 100) * 0.2)
        
        if random.random() < completion_prob:
            pass
    
    def _process_through_ball(self, team: Team, opponent: Team):
        """Process a through ball"""
        success_prob = 0.2 + (team.attack / 100) * 0.2
        success_prob *= (1 - (opponent.defense / 100) * 0.3)
        
        if random.random() < success_prob:
            # Chance created
            self._create_chance(team, opponent, "through_ball")
        else:
            self._process_turnover(team, opponent)
    
    def _process_cross(self, team: Team, opponent: Team):
        """Process a cross"""
        completion_prob = 0.2 + (team.crossing / 100) * 0.3
        completion_prob *= (1 - (opponent.defense / 100) * 0.2)
        
        if random.random() < completion_prob:
            # Chance created
            self._create_chance(team, opponent, "cross")
    
    def _process_shot(self, team: Team, opponent: Team, minute: int):
        """Process a shot"""
        # Find a shooter
        shooter = self._find_shooter(team)
        if not shooter:
            return
        
        # Calculate chance quality
        action = {"zone": PitchZone.PENALTY_AREA, "assist_type": "normal", "body_part": "foot"}
        chance_quality = self.chance_model.calculate_chance_quality(action, team, opponent)
        
        # Adjust for game state
        if minute > 75:
            # Late game pressure
            chance_quality *= (1 + (team.tactical_risk - 0.5) * 0.2)
        
        # Simulate shot
        result = self.shot_model.simulate_shot(team, opponent, shooter, chance_quality)
        
        # Process result
        if result == ShotResult.GOAL:
            self._score_goal(team, opponent, shooter, chance_quality, minute)
        elif result == ShotResult.SAVE:
            team.shots_on_target += 1
            self.context.events.append({
                "minute": minute,
                "type": "save",
                "team": team.name,
                "shooter": shooter.name,
                "xg": chance_quality
            })
        elif result == ShotResult.BLOCK:
            self.context.events.append({
                "minute": minute,
                "type": "block",
                "team": team.name,
                "shooter": shooter.name
            })
        elif result == ShotResult.MISS:
            self.context.events.append({
                "minute": minute,
                "type": "miss",
                "team": team.name,
                "shooter": shooter.name
            })
        elif result == ShotResult.WIDE:
            self.context.events.append({
                "minute": minute,
                "type": "wide",
                "team": team.name,
                "shooter": shooter.name
            })
        elif result == ShotResult.OVER:
            self.context.events.append({
                "minute": minute,
                "type": "over",
                "team": team.name,
                "shooter": shooter.name
            })
        
        team.shots += 1
        team.xG += chance_quality
        shooter.shots += 1
    
    def _create_chance(self, team: Team, opponent: Team, assist_type: str):
        """Create a chance from an action"""
        # Determine if it becomes a shot
        shot_prob = 0.3 + (team.attack / 100) * 0.2
        
        if random.random() < shot_prob:
            # It becomes a shot
            action = {
                "zone": PitchZone.PENALTY_AREA,
                "assist_type": assist_type,
                "body_part": "foot"
            }
            self._process_shot(team, opponent, self.minute)
        else:
            # Chance doesn't result in shot
            self.context.events.append({
                "minute": self.minute,
                "type": "chance_created",
                "team": team.name,
                "assist_type": assist_type
            })
    
    def _process_foul(self, team: Team, opponent: Team):
        """Process a foul"""
        team.fouls += 1
        
        # Check for card
        if random.random() < 0.1 * (self.context.referee_strictness / 100):
            team.yellow_cards += 1
            self.context.events.append({
                "minute": self.minute,
                "type": "yellow_card",
                "team": team.name
            })
            
            # Check for second yellow -> red
            if random.random() < 0.2:
                team.red_cards += 1
                self.context.events.append({
                    "minute": self.minute,
                    "type": "red_card",
                    "team": team.name
                })
    
    def _process_turnover(self, team: Team, opponent: Team):
        """Process a turnover"""
        self.context.events.append({
            "minute": self.minute,
            "type": "turnover",
            "team": team.name
        })
    
    def _score_goal(self, team: Team, opponent: Team, scorer: Player, 
                   xg: float, minute: int):
        """Score a goal"""
        if team == self.home_team:
            self.context.score_home += 1
        else:
            self.context.score_away += 1
        
        team.goals += 1
        scorer.goals += 1
        
        # Momentum boost
        team.momentum = min(100, team.momentum + 15)
        opponent.momentum = max(0, opponent.momentum - 10)
        
        self.context.events.append({
            "minute": minute,
            "type": "goal",
            "team": team.name,
            "scorer": scorer.name,
            "xg": xg,
            "score": f"{self.context.score_home}-{self.context.score_away}"
        })
    
    def _find_shooter(self, team: Team) -> Optional[Player]:
        """Find a player to take a shot"""
        # Prefer attackers
        attackers = team.get_players_by_position("FW")
        midfielders = team.get_players_by_position("MF")
        
        if attackers:
            return random.choice(attackers)
        elif midfielders:
            return random.choice(midfielders)
        else:
            return random.choice(team.players)
    
    def _update_fatigue(self, team: Team, opponent: Team, minute: int):
        """Update player fatigue"""
        for player in team.players:
            if player.position in ["FW", "MF"]:
                # Attackers and midfielders run more
                fatigue_loss = random.uniform(0.2, 0.5)
            else:
                fatigue_loss = random.uniform(0.1, 0.3)
            
            # Pressing intensity affects fatigue
            pressing_effect = team.pressing / 100
            fatigue_loss *= (1 + pressing_effect * 0.3)
            
            player.fatigue = max(0, player.fatigue - fatigue_loss)
        
        # Team fatigue
        team.fatigue = sum(p.fatigue for p in team.players) / len(team.players)
    
    def _update_momentum(self, team: Team, opponent: Team):
        """Update momentum"""
        # Gradual drift toward center
        team.momentum += (50 - team.momentum) * 0.01
        
        # Random variance
        team.momentum += random.uniform(-2, 2)
        
        # Clamp
        team.momentum = max(0, min(100, team.momentum))
    
    def _half_time_adjustments(self):
        """Make half-time adjustments"""
        # Recover some fatigue
        for player in self.home_team.players:
            player.fatigue = min(100, player.fatigue + random.uniform(5, 10))
        
        for player in self.away_team.players:
            player.fatigue = min(100, player.fatigue + random.uniform(5, 10))
        
        # Adjust tactics based on score
        if self.context.score_home > self.context.score_away:
            self.home_team.tactical_risk = 0.4
            self.away_team.tactical_risk = 0.6
        elif self.context.score_away > self.context.score_home:
            self.home_team.tactical_risk = 0.6
            self.away_team.tactical_risk = 0.4
    
    def _update_stats(self, team: Team, opponent: Team):
        """Update match statistics"""
        # Possession (simplified)
        if random.random() < 0.5:
            self.context.possession_home += 0.1
        else:
            self.context.possession_away += 0.1
    
    def get_match_report(self) -> Dict:
        """Generate a match report"""
        return {
            "score": f"{self.context.score_home} - {self.context.score_away}",
            "possession": {
                "home": self.context.possession_home,
                "away": self.context.possession_away
            },
            "shots": {
                "home": self.home_team.shots,
                "away": self.away_team.shots
            },
            "shots_on_target": {
                "home": self.home_team.shots_on_target,
                "away": self.away_team.shots_on_target
            },
            "xG": {
                "home": self.home_team.xG,
                "away": self.away_team.xG
            },
            "fouls": {
                "home": self.home_team.fouls,
                "away": self.away_team.fouls
            },
            "yellow_cards": {
                "home": self.home_team.yellow_cards,
                "away": self.away_team.yellow_cards
            },
            "red_cards": {
                "home": self.home_team.red_cards,
                "away": self.away_team.red_cards
            },
            "events": self.context.events,
            "goals": [
                e for e in self.context.events if e["type"] == "goal"
            ]
        }

# ============================================================================
# TEAM BUILDER
# ============================================================================

class TeamBuilder:
    """Helper to build teams with realistic attributes"""
    
    @staticmethod
    def create_team(name: str, style: TacticalStyle, 
                   strength: str = "medium") -> Team:
        """Create a team with specified style and strength"""
        players = TeamBuilder._create_players(strength)
        
        # Base attributes based on strength
        if strength == "strong":
            base = 80
        elif strength == "medium":
            base = 65
        else:
            base = 50
        
        # Style-specific adjustments
        style_modifiers = {
            TacticalStyle.POSSESSION: {"possession_style": 20, "build_up": 15, "tempo": -10},
            TacticalStyle.HIGH_PRESS: {"pressing": 25, "transition_defense": 15, "stamina": 15},
            TacticalStyle.GEGENPRESS: {"pressing": 30, "transition_attack": 15, "physicality": 15},
            TacticalStyle.LOW_BLOCK: {"defense": 15, "defensive_line": -15, "composure": 15},
            TacticalStyle.MID_BLOCK: {"defense": 10, "defensive_line": -5, "possession_style": -5},
            TacticalStyle.DIRECT: {"build_up": -10, "tempo": 20, "counterattack": 20},
            TacticalStyle.COUNTERATTACK: {"counterattack": 25, "transition_attack": 20, "tempo": 15},
            TacticalStyle.WING_PLAY: {"width": 20, "crossing": 20, "creativity": 10},
            TacticalStyle.CROSS_HEAVY: {"crossing": 25, "width": 15, "attack": 10},
            TacticalStyle.VERTICAL: {"tempo": 20, "creativity": -10, "attack": 15},
        }
        
        modifiers = style_modifiers.get(style, {})
        
        team = Team(
            name=name,
            players=players,
            tactics={},
            tactical_style=style,
            attack=base + modifiers.get("attack", 0),
            defense=base + modifiers.get("defense", 0),
            possession_style=base + modifiers.get("possession_style", 0),
            build_up=base + modifiers.get("build_up", 0),
            pressing=base + modifiers.get("pressing", 0),
            counterattack=base + modifiers.get("counterattack", 0),
            width=base + modifiers.get("width", 0),
            crossing=base + modifiers.get("crossing", 0),
            set_pieces=base + modifiers.get("set_pieces", 0),
            transition_defense=base + modifiers.get("transition_defense", 0),
            transition_attack=base + modifiers.get("transition_attack", 0),
            defensive_line=base + modifiers.get("defensive_line", 0) + 50,
            tempo=base + modifiers.get("tempo", 0),
            creativity=base + modifiers.get("creativity", 0),
            physicality=base + modifiers.get("physicality", 0),
            composure=base + modifiers.get("composure", 0),
        )
        
        return team
    
    @staticmethod
    def _create_players(strength: str) -> List[Player]:
        """Create a squad of players"""
        positions = ["GK", "DF", "DF", "DF", "DF", "MF", "MF", "MF", "FW", "FW", "FW"]
        names = [
            "Alisson", "Alexander-Arnold", "Van Dijk", "Dias", "Robertson",
            "Fabinho", "Henderson", "Thiago", "Salah", "Nunez", "Diaz"
        ]
        
        if strength == "strong":
            base = 80
            variance = 10
        elif strength == "medium":
            base = 65
            variance = 10
        else:
            base = 50
            variance = 10
        
        players = []
        for i, (pos, name) in enumerate(zip(positions, names)):
            attrs = PlayerAttributes(
                finishing=base + random.randint(-variance, variance),
                shot_power=base + random.randint(-variance, variance),
                positioning=base + random.randint(-variance, variance),
                dribbling=base + random.randint(-variance, variance),
                passing=base + random.randint(-variance, variance),
                vision=base + random.randint(-variance, variance),
                crossing=base + random.randint(-variance, variance),
                ball_control=base + random.randint(-variance, variance),
                heading=base + random.randint(-variance, variance),
                acceleration=base + random.randint(-variance, variance),
                sprint_speed=base + random.randint(-variance, variance),
                strength=base + random.randint(-variance, variance),
                stamina=80 + random.randint(-10, 10),
                agility=base + random.randint(-variance, variance),
                balance=base + random.randint(-variance, variance),
                defensive_awareness=base + random.randint(-variance, variance),
                tackling=base + random.randint(-variance, variance),
                marking=base + random.randint(-variance, variance),
                interceptions=base + random.randint(-variance, variance),
                composure=base + random.randint(-variance, variance),
                aggression=base + random.randint(-variance, variance),
                decision_making=base + random.randint(-variance, variance),
                concentration=base + random.randint(-variance, variance),
                positioning_gk=base + random.randint(-variance, variance),
                reflexes=base + random.randint(-variance, variance),
                handling=base + random.randint(-variance, variance),
                one_on_ones=base + random.randint(-variance, variance),
                cross_claiming=base + random.randint(-variance, variance),
                distribution=base + random.randint(-variance, variance),
                sweeping=base + random.randint(-variance, variance)
            )
            
            player = Player(
                name=name,
                position=pos,
                attributes=attrs,
                number=i + 1
            )
            players.append(player)
        
        return players

# ============================================================================
# SIMULATION AND TESTING
# ============================================================================

def run_simulation(home_style: TacticalStyle, away_style: TacticalStyle,
                  home_strength: str = "medium", away_strength: str = "medium",
                  num_matches: int = 1) -> List[Dict]:
    """Run multiple match simulations"""
    results = []
    
    for _ in range(num_matches):
        home = TeamBuilder.create_team(f"Home ({home_style.value})", home_style, home_strength)
        away = TeamBuilder.create_team(f"Away ({away_style.value})", away_style, away_strength)
        
        engine = MatchEngine(home, away)
        context = engine.simulate_match()
        report = engine.get_match_report()
        results.append(report)
    
    return results

def analyze_results(results: List[Dict]) -> Dict:
    """Analyze simulation results"""
    total_matches = len(results)
    
    home_wins = sum(1 for r in results if int(r["score"].split("-")[0]) > int(r["score"].split("-")[1]))
    away_wins = sum(1 for r in results if int(r["score"].split("-")[1]) > int(r["score"].split("-")[0]))
    draws = total_matches - home_wins - away_wins
    
    avg_home_goals = sum(int(r["score"].split("-")[0]) for r in results) / total_matches
    avg_away_goals = sum(int(r["score"].split("-")[1]) for r in results) / total_matches
    
    avg_home_xg = sum(r["xG"]["home"] for r in results) / total_matches
    avg_away_xg = sum(r["xG"]["away"] for r in results) / total_matches
    
    avg_home_possession = sum(r["possession"]["home"] for r in results) / total_matches
    
    return {
        "matches": total_matches,
        "home_wins": home_wins,
        "away_wins": away_wins,
        "draws": draws,
        "win_rate_home": home_wins / total_matches,
        "win_rate_away": away_wins / total_matches,
        "draw_rate": draws / total_matches,
        "avg_goals_home": avg_home_goals,
        "avg_goals_away": avg_away_goals,
        "avg_xg_home": avg_home_xg,
        "avg_xg_away": avg_away_xg,
        "avg_possession_home": avg_home_possession,
    }

# ============================================================================
# MAIN - RUN SIMULATIONS
# ============================================================================

if __name__ == "__main__":
    print("⚽ FOOTBALL MATCH SIMULATION ENGINE ⚽")
    print("=" * 50)
    
    # Test 1: Possession team vs Counterattack team
    print("\n📊 TEST 1: Possession vs Counterattack")
    print("-" * 30)
    results = run_simulation(
        TacticalStyle.POSSESSION, 
        TacticalStyle.COUNTERATTACK,
        "strong", "strong",
        100
    )
    analysis = analyze_results(results)
    print(f"Home (Possession) wins: {analysis['home_wins']}")
    print(f"Away (Counterattack) wins: {analysis['away_wins']}")
    print(f"Draws: {analysis['draws']}")
    print(f"Avg goals: Home {analysis['avg_goals_home']:.2f} - Away {analysis['avg_goals_away']:.2f}")
    print(f"Avg xG: Home {analysis['avg_xg_home']:.2f} - Away {analysis['avg_xg_away']:.2f}")
    print(f"Avg possession: Home {analysis['avg_possession_home']:.1f}%")
    
    # Test 2: High Press vs Low Block
    print("\n📊 TEST 2: High Press vs Low Block")
    print("-" * 30)
    results = run_simulation(
        TacticalStyle.HIGH_PRESS, 
        TacticalStyle.LOW_BLOCK,
        "strong", "strong",
        100
    )
    analysis = analyze_results(results)
    print(f"Home (High Press) wins: {analysis['home_wins']}")
    print(f"Away (Low Block) wins: {analysis['away_wins']}")
    print(f"Draws: {analysis['draws']}")
    print(f"Avg goals: Home {analysis['avg_goals_home']:.2f} - Away {analysis['avg_goals_away']:.2f}")
    print(f"Avg xG: Home {analysis['avg_xg_home']:.2f} - Away {analysis['avg_xg_away']:.2f}")
    print(f"Avg possession: Home {analysis['avg_possession_home']:.1f}%")
    
    # Test 3: Strong vs Weak
    print("\n📊 TEST 3: Strong vs Weak (Both Possession)")
    print("-" * 30)
    results = run_simulation(
        TacticalStyle.POSSESSION, 
        TacticalStyle.POSSESSION,
        "strong", "weak",
        100
    )
    analysis = analyze_results(results)
    print(f"Home (Strong) wins: {analysis['home_wins']}")
    print(f"Away (Weak) wins: {analysis['away_wins']}")
    print(f"Draws: {analysis['draws']}")
    print(f"Avg goals: Home {analysis['avg_goals_home']:.2f} - Away {analysis['avg_goals_away']:.2f}")
    print(f"Avg xG: Home {analysis['avg_xg_home']:.2f} - Away {analysis['avg_xg_away']:.2f}")
    print(f"Avg possession: Home {analysis['avg_possession_home']:.1f}%")
    
    # Test 4: Wing Play vs Direct
    print("\n📊 TEST 4: Wing Play vs Direct")
    print("-" * 30)
    results = run_simulation(
        TacticalStyle.WING_PLAY, 
        TacticalStyle.DIRECT,
        "medium", "medium",
        100
    )
    analysis = analyze_results(results)
    print(f"Home (Wing Play) wins: {analysis['home_wins']}")
    print(f"Away (Direct) wins: {analysis['away_wins']}")
    print(f"Draws: {analysis['draws']}")
    print(f"Avg goals: Home {analysis['avg_goals_home']:.2f} - Away {analysis['avg_goals_away']:.2f}")
    print(f"Avg xG: Home {analysis['avg_xg_home']:.2f} - Away {analysis['avg_xg_away']:.2f}")
    print(f"Avg possession: Home {analysis['avg_possession_home']:.1f}%")
    
    # Single match detailed report
    print("\n📋 DETAILED MATCH REPORT")
    print("=" * 50)
    home = TeamBuilder.create_team("Brazil", TacticalStyle.POSSESSION, "strong")
    away = TeamBuilder.create_team("Germany", TacticalStyle.COUNTERATTACK, "strong")
    
    engine = MatchEngine(home, away)
    context = engine.simulate_match()
    report = engine.get_match_report()
    
    print(f"\n🏆 FINAL SCORE: {report['score']}")
    print(f"\n📊 STATISTICS:")
    print(f"  Possession: Home {report['possession']['home']:.1f}% - Away {report['possession']['away']:.1f}%")
    print(f"  Shots: Home {report['shots']['home']} - Away {report['shots']['away']}")
    print(f"  Shots on target: Home {report['shots_on_target']['home']} - Away {report['shots_on_target']['away']}")
    print(f"  xG: Home {report['xG']['home']:.2f} - Away {report['xG']['away']:.2f}")
    print(f"  Fouls: Home {report['fouls']['home']} - Away {report['fouls']['away']}")
    print(f"  Yellow cards: Home {report['yellow_cards']['home']} - Away {report['yellow_cards']['away']}")
    print(f"  Red cards: Home {report['red_cards']['home']} - Away {report['red_cards']['away']}")
    
    print(f"\n⚽ GOALS:")
    goals = [e for e in report['events'] if e['type'] == 'goal']
    for goal in goals:
        print(f"  {goal['minute']}' - {goal['scorer']} ({goal['team']}) - xG: {goal['xg']:.2f}")
    
    if not goals:
        print("  No goals scored")
    
    print("\n📈 KEY EVENTS:")
    # Show last 10 events
    for event in report['events'][-10:]:
        if event['type'] != 'goal':
            print(f"  {event['minute']}' - {event['type']} - {event['team']}")
