"""Calibration & realism benchmark harness.

Usage (from the project root, where ``world_cup.py`` lives)::

    python -m football_sim.benchmark --matches 1000
    python -m football_sim.benchmark impacts --matches 400
    python -m football_sim.benchmark save-baseline baseline.json
    python -m football_sim.benchmark check-baseline baseline.json
"""