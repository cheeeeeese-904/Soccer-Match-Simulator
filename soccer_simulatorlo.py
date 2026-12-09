#!/usr/bin/env python3
"""
Detailed Event-Based Soccer Match Simulator
===========================================
Simulates every meaningful action: short/long passes, carries, crosses,
shots, turnovers, fouls, corners, free kicks.

- 8 teams with Attack / Midfield / Defense ratings + playing style
- Possession + zone state machine
- Stochastic outcomes weighted by rating differentials
- Full event log + match statistics
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections import defaultdict
from enum import Enum
import random

class Zone(Enum):
    DEFENSIVE = 0
    MIDFIELD  = 1
    ATTACKING = 2

class Action(Enum):
    SHORT_PASS = "short_pass"
    LONG_PASS  = "long_pass"
    CARRY      = "carry"
    CROSS      = "cross"
    SHOT       = "shot"
    HOLD       = "hold"

@dataclass
class Team:
    name: str
    attack: float
    midfield: float
    defense: float
    style: str = "balanced"          # possession | direct | balanced
    home_adv: float = 1.07

    @property
    def overall(self) -> float:
        return self.attack * 0.34 + self.midfield * 0.33 + self.defense * 0.33

@dataclass
class Event:
    minute: float
    team: str
    action: str
    zone: str
    success: bool
    detail: str
    score: Tuple[int, int]

class MatchSimulator:
    def __init__(self, home: Team, away: Team, seed: Optional[int] = None, verbose: bool = True):
        self.home = home
        self.away = away
        self.verbose = verbose
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.minute = 0.0
        self.score = [0, 0]
        self.possession = home
        self.zone = Zone.MIDFIELD
        self.events: List[Event] = []
        self.stats = {
            home.name: defaultdict(int),
            away.name: defaultdict(int)
        }
        self.pass_chain = 0

    def other(self, team: Team) -> Team:
        return self.away if team is self.home else self.home

    def is_home(self, team: Team) -> bool:
        return team is self.home

    def log(self, action: str, success: bool, detail: str, force_print: bool = False):
        zone_name = self.zone.name.lower()
        e = Event(
            minute=round(self.minute, 1),
            team=self.possession.name,
            action=action,
            zone=zone_name,
            success=success,
            detail=detail,
            score=(self.score[0], self.score[1])
        )
        self.events.append(e)
        self.stats[self.possession.name][action] += 1
        if success:
            self.stats[self.possession.name][f"{action}_success"] += 1

        if self.verbose:
            interesting = action in {
                "shot", "goal", "turnover", "foul", "corner",
                "free_kick", "long_pass", "cross", "carry", "kickoff"
            }
            show_pass = action == "short_pass" and (self.pass_chain % 3 == 0 or force_print)
            if interesting or show_pass or force_print:
                sc = f"{self.score[0]}-{self.score[1]}"
                print(f"{self.minute:5.1f}'  [{sc}]  {self.possession.name:18s}  {detail}")

    def advance_time(self, base: float = 0.30):
        self.minute += base + np.random.uniform(0.0, 0.25)

    def choose_action(self) -> Action:
        team = self.possession
        z = self.zone

        weights = {
            Action.SHORT_PASS: 0.50,
            Action.LONG_PASS:  0.10,
            Action.CARRY:      0.17,
            Action.CROSS:      0.06,
            Action.SHOT:       0.025,
            Action.HOLD:       0.145,
        }

        if z == Zone.DEFENSIVE:
            weights[Action.SHORT_PASS] += 0.15
            weights[Action.LONG_PASS]  += 0.08
            weights[Action.SHOT]        = 0.004
            weights[Action.CROSS]       = 0.01
            weights[Action.HOLD]       += 0.06
        elif z == Zone.ATTACKING:
            weights[Action.SHOT]       += 0.10
            weights[Action.CROSS]      += 0.11
            weights[Action.SHORT_PASS] -= 0.08
            weights[Action.HOLD]       -= 0.04

        if team.style == "possession":
            weights[Action.SHORT_PASS] += 0.11
            weights[Action.LONG_PASS]  -= 0.05
            weights[Action.CARRY]      += 0.03
        elif team.style == "direct":
            weights[Action.LONG_PASS]  += 0.11
            weights[Action.CROSS]      += 0.05
            weights[Action.SHORT_PASS] -= 0.09
            weights[Action.SHOT]       += 0.03

        total = sum(weights.values())
        probs = [w / total for w in weights.values()]
        return np.random.choice(list(Action), p=probs)

    def success_prob(self, action: Action) -> float:
        att = self.possession
        opp = self.other(att)

        if action in (Action.SHORT_PASS, Action.CARRY, Action.HOLD):
            skill  = att.midfield
            resist = opp.midfield * 0.65 + opp.defense * 0.35
        elif action == Action.LONG_PASS:
            skill  = (att.midfield + att.attack) / 2
            resist = opp.midfield * 0.45 + opp.defense * 0.55
        elif action == Action.CROSS:
            skill  = att.attack * 0.65 + att.midfield * 0.35
            resist = opp.defense
        elif action == Action.SHOT:
            skill  = att.attack
            resist = opp.defense
        else:
            skill  = att.overall
            resist = opp.overall

        diff = (skill - resist) / 14.0
        base = 1.0 / (1.0 + np.exp(-diff))

        if action == Action.SHORT_PASS:
            base = 0.82 + (base - 0.5) * 0.28
        elif action == Action.LONG_PASS:
            base = 0.58 + (base - 0.5) * 0.38
        elif action == Action.CARRY:
            base = 0.68 + (base - 0.5) * 0.32
        elif action == Action.CROSS:
            base = 0.44 + (base - 0.5) * 0.38
        elif action == Action.SHOT:
            base = 0.085 + (base - 0.5) * 0.16
            if self.zone == Zone.ATTACKING:
                base += 0.045
            elif self.zone == Zone.MIDFIELD:
                base *= 0.35
            else:
                base *= 0.12
        elif action == Action.HOLD:
            base = 0.87 + (base - 0.5) * 0.18

        if self.is_home(att):
            base *= att.home_adv

        base += np.random.normal(0, 0.025)
        return float(np.clip(base, 0.04, 0.94))

    def resolve_shot(self) -> bool:
        return np.random.random() < self.success_prob(Action.SHOT)

    def advance_zone(self, amount: int = 1):
        self.zone = Zone(min(2, max(0, self.zone.value + amount)))

    def retreat_zone(self, amount: int = 1):
        self.advance_zone(-amount)

    def turnover(self, reason: str = "turnover"):
        self.log("turnover", False, f"LOSES POSSESSION ({reason})")
        self.possession = self.other(self.possession)
        self.pass_chain = 0
        if np.random.random() < 0.42:
            self.retreat_zone(1)

    def simulate_action(self):
        action = self.choose_action()
        p = self.success_prob(action)
        success = np.random.random() < p

        if action == Action.SHORT_PASS:
            if success:
                self.pass_chain += 1
                self.log("short_pass", True, f"completes short pass (chain {self.pass_chain})")
                if self.zone != Zone.ATTACKING and np.random.random() < 0.32:
                    self.advance_zone(1)
            else:
                self.turnover("failed short pass / interception")

        elif action == Action.LONG_PASS:
            if success:
                self.pass_chain += 1
                self.log("long_pass", True, "completes long pass forward")
                self.advance_zone(1)
                if np.random.random() < 0.28:
                    self.advance_zone(1)
            else:
                self.turnover("failed long pass")

        elif action == Action.CARRY:
            if success:
                self.log("carry", True, "carries / dribbles forward")
                if np.random.random() < 0.52:
                    self.advance_zone(1)
            else:
                self.turnover("dispossessed while carrying")

        elif action == Action.CROSS:
            if success:
                self.log("cross", True, "delivers cross into the box")
                if np.random.random() < 0.30:
                    self.zone = Zone.ATTACKING
                    if self.resolve_shot():
                        idx = 0 if self.is_home(self.possession) else 1
                        self.score[idx] += 1
                        self.log("goal", True, "GOAL! Header / volley from the cross", force_print=True)
                        self.possession = self.other(self.possession)
                        self.zone = Zone.MIDFIELD
                        self.pass_chain = 0
                    else:
                        self.log("shot", False, "shot from cross is saved / blocked / wide")
                        if np.random.random() < 0.62:
                            self.turnover("shot outcome (save/block)")
            else:
                self.turnover("cross cleared / intercepted")

        elif action == Action.SHOT:
            if self.resolve_shot():
                idx = 0 if self.is_home(self.possession) else 1
                self.score[idx] += 1
                self.log("goal", True, "GOAL!!! Clinical finish", force_print=True)
                self.possession = self.other(self.possession)
                self.zone = Zone.MIDFIELD
                self.pass_chain = 0
            else:
                self.log("shot", False, "shot saved / blocked / off target")
                if np.random.random() < 0.58:
                    self.turnover("shot outcome")
                else:
                    self.zone = Zone.ATTACKING

        elif action == Action.HOLD:
            if success:
                self.log("hold", True, "recycles / keeps possession")
            else:
                self.turnover("pressured into error")

        if np.random.random() < 0.035:
            self.log("foul", True, "foul committed")
            self.stats[self.other(self.possession).name]["fouls_won"] += 1
            r = np.random.random()
            if r < 0.18:
                self.log("free_kick", True, "free kick awarded in dangerous area")
                self.zone = Zone.ATTACKING
            elif r < 0.40:
                self.log("corner", True, "corner kick")
                self.zone = Zone.ATTACKING

        self.advance_time()

    def simulate_half(self, start: float, end: float):
        self.minute = start
        while self.minute < end:
            self.simulate_action()
            if len(self.events) > 600:
                break

    def simulate_match(self):
        print("=" * 68)
        print(f"  {self.home.name}  vs  {self.away.name}")
        print(f"  Att/Mid/Def  {self.home.attack:.0f}/{self.home.midfield:.0f}/{self.home.defense:.0f}"
              f"   vs   {self.away.attack:.0f}/{self.away.midfield:.0f}/{self.away.defense:.0f}")
        print("=" * 68)

        print("\n--- FIRST HALF ---\n")
        self.possession = self.home
        self.zone = Zone.MIDFIELD
        self.pass_chain = 0
        self.log("kickoff", True, "KICK-OFF", force_print=True)
        self.simulate_half(0.0, 45.0)

        print(f"\n*** HALF-TIME   {self.score[0]}-{self.score[1]} ***\n")
        print("--- SECOND HALF ---\n")

        self.possession = self.away
        self.zone = Zone.MIDFIELD
        self.pass_chain = 0
        self.log("kickoff", True, "SECOND-HALF KICK-OFF", force_print=True)
        self.simulate_half(45.0, 90.0)

        extra = np.random.randint(2, 5)
        print(f"\n--- INJURY TIME (+{extra}) ---\n")
        self.simulate_half(90.0, 90.0 + extra)

        print("\n" + "=" * 68)
        print(f"  FULL TIME:  {self.home.name} {self.score[0]} – {self.score[1]} {self.away.name}")
        print("=" * 68)
        self.print_stats()

    def print_stats(self):
        print("\nMATCH STATISTICS")
        print("-" * 48)
        for team in (self.home, self.away):
            s = self.stats[team.name]
            shots = s.get("shot", 0) + s.get("goal", 0)
            goals = s.get("goal", 0)
            passes = s.get("short_pass", 0) + s.get("long_pass", 0)
            succ_p = s.get("short_pass_success", 0) + s.get("long_pass_success", 0)
            print(f"\n{team.name}")
            print(f"  Goals       : {goals}")
            print(f"  Shots       : {shots}")
            print(f"  Passes      : {passes}  (successful {succ_p})")
            print(f"  Carries     : {s.get('carry', 0)}")
            print(f"  Crosses     : {s.get('cross', 0)}")
            print(f"  Turnovers   : {s.get('turnover', 0)}")
            print(f"  Fouls won   : {s.get('fouls_won', 0)}")
            print(f"  Corners     : {s.get('corner', 0)}")

TEAMS = {
    "Manchester City": Team("Manchester City", 92, 90, 88, "possession"),
    "Real Madrid":     Team("Real Madrid",     91, 88, 86, "balanced"),
    "Bayern Munich":   Team("Bayern Munich",   90, 87, 85, "direct"),
    "Liverpool":       Team("Liverpool",       89, 86, 84, "direct"),
    "Arsenal":         Team("Arsenal",         87, 88, 83, "possession"),
    "Inter Milan":     Team("Inter Milan",     85, 86, 89, "balanced"),
    "Barcelona":       Team("Barcelona",       88, 89, 82, "possession"),
    "PSG":             Team("PSG",             90, 85, 81, "balanced"),
}

def list_teams():
    print("\nAvailable teams:")
    for i, (name, t) in enumerate(TEAMS.items(), 1):
        print(f"  {i}. {name:18s}  Att {t.attack}  Mid {t.midfield}  Def {t.defense}  [{t.style}]")

if __name__ == "__main__":
    list_teams()
    print()

    home = TEAMS["Manchester City"]
    away = TEAMS["Liverpool"]

    sim = MatchSimulator(home, away, seed=7, verbose=True)
    sim.simulate_match()

    print(f"\nTotal events generated: {len(sim.events)}")
