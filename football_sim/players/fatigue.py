"""Fatigue system."""

from __future__ import annotations

from football_sim.players.player import Player


def fatigue_loss_per_minute(player: Player, intensity: float = 1.0) -> float:
    """Calculate fatigue point loss per minute based on player attributes and intensity."""
    stamina = player.effective_attr("stamina")
    work_rate = player.effective_attr("work_rate")
    
    # Base loss rate, reduced by stamina and increased by work rate & intensity
    base_loss = 0.65
    stamina_factor = 1.0 - (stamina - 50.0) / 100.0 * 0.4
    work_rate_factor = 0.85 + (work_rate / 100.0) * 0.3
    
    return base_loss * stamina_factor * work_rate_factor * intensity


def recovery(player: Player, minutes_rest: float = 15.0) -> float:
    """Calculate fatigue recovery over a period of rest (e.g., halftime or match breaks)."""
    stamina = player.effective_attr("stamina")
    age = max(16, player.age)
    
    # Base recovery rate per minute of rest
    base_rate = 1.2
    stamina_mod = 0.8 + (stamina / 100.0) * 0.4
    age_mod = 1.0 - max(0, age - 28) * 0.015
    
    recovered = base_rate * stamina_mod * age_mod * minutes_rest
    return round(recovered, 2)
