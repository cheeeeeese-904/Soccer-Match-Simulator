"""Zonal occupancy & passing lanes (section 8 "shape" / 10 "passing").

The passing engine picks zones by tactic alone (directness, width,
risk).  This module adds *who is actually standing where* as a
deterministic lane bias: a pass into an unoccupied channel is more
likely to be attempted than one slammed into a packed lane.

Everything is computed from one :class:`SpatialSnapshot` (no extra
randomness), and the bias is **parity-neutral** — when two candidate
lanes are equally congested the thresholds are unchanged, so balanced
games stay byte-identical to the pre-feature cut.

The hook lives in :func:`passing.choose_target_zone`: the caller hands
over ``sim`` and ``holder``, we score the candidate zones, and the
rng threshold shifts by ``(defenders_target - defenders_deceleration)``
rather than adding any new rolls to the stream.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from football_sim.simulation.spatial import build_snapshot, _distance
from football_sim.simulation import pitch

# Per-defender swing on the pass-zone threshold.  Each defender standing
# in a lane lowers that lane's appeal by this much of the roll range.
LANE_BIAS = 0.12

# Cap on the bias swing so the tactical baseline always dominates: even
# a punitively packed lane never fully deletes the option.
BIAS_CAP = 0.25


def lane_counts(sim, attacker_idx: int, zone: int, holder=None,
                ) -> Dict[int, Tuple[int, int]]:
    """Deterministic (defenders, attackers) occupancy for every zone.

    One snapshot at the current ball zone locates both teams; the zone
    occupancies are then counted from those fixed positions, so calling
    this during a possession is cheap and never touches the RNG.
    """
    snap = build_snapshot(sim, attacker_idx, zone, holder)
    out = {}
    for z in range(9):
        out[z] = (snap.defenders_in_zone(z), snap.attackers_in_zone(z))
    return out


def lane_shift(target_defenders: int, ref_defenders: int) -> float:
    """Threshold swing: positive when the target lane is *less* congested
    than the reference lane (more likely picked), negative when packed."""
    shift = LANE_BIAS * (ref_defenders - target_defenders)
    return max(-BIAS_CAP, min(BIAS_CAP, shift))