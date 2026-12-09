"""Run all test suites."""

from __future__ import annotations

import time

from football_sim.testing.regression import regression
from football_sim.testing.calibration import calibration
from football_sim.testing.stress import stress
from football_sim.testing.monte_carlo import monte_carlo
from football_sim.testing.calendar import calendar_checks
from football_sim.testing.world_pyramid import world_pyramid

SUITES = [("regression", regression), ("calibration", calibration),
          ("stress", stress), ("monte_carlo", monte_carlo),
          ("world_pyramid", world_pyramid),
          ("calendar", calendar_checks)]


def run() -> int:
    total = 0
    for name, fn in SUITES:
        t0 = time.time()
        fails = fn()
        dt = time.time() - t0
        print(f"== {name}: {'PASS' if fails == 0 else str(fails) + ' FAILS'} ({dt:.1f}s)")
        print()
        total += fails
    return total


if __name__ == "__main__":
    fail = run()
    print("ALL SUITES", "PASS" if fail == 0 else f"FAIL ({fail})")
    raise SystemExit(1 if fail else 0)