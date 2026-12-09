"""Calibration gate: long-run averages must sit inside the target band.

Targets (per match, evenly matched 0.70-reputation teams, importance 0.6):
  goals ~2.5  |  shots ~22  |  xG ~2.4  |  corners ~8
  fouls ~16   |  offsides ~3.5 |  pens ~0.5 |  saves ~6.5
"""

from __future__ import annotations

from football_sim.testing.common import make_pair, play, summary, check


def calibration() -> int:
    # canonical tuning setup: gegenpress (home) vs possession (away), 0.70 stars
    matches = []
    for i in range(40):
        h, a = make_pair(seed=3000 + i, home_star=0.70, away_star=0.70,
                         home_style="gegenpress", away_style="possession")
        matches.append(play(3000 + i, h, a))
    s = summary(matches)
    fails = 0
    table = [
        ("goals",    s["goals"],    2.5, 0.30),
        ("shots",    s["shots"],    22.0, 0.30),
        ("xg",       s["xg"],       2.4, 0.30),
        ("corners",  s["corners"],  8.2, 0.30),
        ("fouls",    s["fouls"],    16.0, 0.30),
        ("offsides", s["offsides"], 3.5, 0.40),
        ("pens",     s["pens"],     0.35, 0.45),
        ("saves",    s["saves"],    6.5, 0.35),
    ]
    for name, got, center, slack in table:
        inside = (1 - slack) * got <= center <= (1 + slack) * got
        fails += check(f"{name:9s} {got:6.2f}  target {center:4.1f}",
                       inside, "+-{:.0f}%".format(slack * 100))
    # sanity: some drama must exist (60%+ of matches decisive)
    fails += check("60+% of matches are decisive",
                   s["draws"] / len(matches) < 0.40, f"{s['draws']} draws")
    return fails


if __name__ == "__main__":
    fail = calibration()
    print("CALIBRATION", "PASS" if fail == 0 else f"FAIL ({fail})")
    raise SystemExit(1 if fail else 0)