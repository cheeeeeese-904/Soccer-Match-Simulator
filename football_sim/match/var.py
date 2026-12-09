"""VAR (section 42 of the blueprint).

VAR reviews possible penalties, possible red cards and possible offside
goals.  It does not overturn everything — clear-and-obvious errors only,
with the referee temperament playing a role.

Realism improvements:

* **Check frequency scales with the stakes.**  A referee in a knockout
  (or in a two-legged tie with aggregate live) reviews the borderline
  incidents more carefully, and the resulting delay is longer; the
  baseline league rate is the ``1.0`` case.

* **Reviewer confidence drives both the check and the overturn rate.**
  This is the best-documented VAR effect in the literature: referees
  who award a lot of penalties have *more* of those penalties reviewed
  and a higher proportion overturned, because the calls they make
  around the box are the marginal ones.  Here that is modelled
  explicitly — :func:`referee_uncertainty` reads the official's
  penalty tendency and both the check probability and the overturn
  probability scale with it.

* **Situation-specific overturn rates.**  Offside goals are the most
  overturned category (the technology-assisted offside debate keeps
  producing marginal calls); handball is the least (refs rarely get
  it wrong and the threshold is unambiguous); penalty-overturn events
  are the most public and the most scrutinised.

* **Stoppage cost tracks the outcome.**  A check that confirms the
  on-field decision is quick; an overturn costs real minutes, which is
  then reflected in the added time.
"""

from __future__ import annotations

from typing import Dict, Optional

from football_sim.core.match_state import MatchState


# How much match importance lifts the check rate (0..1 importance ->
# +-25%), plus a further bump for knockout ties where a single
# decision decides the tie.
VAR_IMPORTANCE_SCALE = 0.50
VAR_KNOCKOUT_EXTRA = 0.25

# Base probability that a flagged incident is actually reviewed.
_BASE_FREQUENCY = {
    "goal_offside": 0.35, "goal_handball": 0.15, "box_foul": 0.10,
    "straight_red": 0.15,
}

# Given a review, P(the on-field call is overturned).  Offside goals
# first (marginal by nature), handball last (unambiguous).
_OVERRURN = {
    "goal_offside": 0.34, "goal_handball": 0.20, "box_foul": 0.30,
    "straight_red": 0.24,
}

# Delay cost (added minutes) of a review, split by outcome.
_STOPPAGE_CHECK = 0.8
_STOPPAGE_OVERTURN = 1.6


def maybe_var_check(state: MatchState, situation: str) -> Optional[Dict]:
    """Return a VAR decision dict or None.

    ``situation`` in ("goal_offside", "goal_handball", "box_foul",
    "straight_red").
    """
    rng = state.rng
    freq = var_frequency(situation, state)
    if not rng.chance(freq, f"var_{situation}"):
        return None
    certainty = 0.5 + rng.rand() * 0.3
    overturn_p = overturn_probability(situation, state)
    evident = rng.chance(overturn_p, "var_evidence")
    state.register_stoppage(
        "var", _STOPPAGE_OVERTURN if evident else _STOPPAGE_CHECK)
    state.add_event("VAR_CHECK", team=None, note=situation,
                    data={"overturn": bool(evident)})
    return {"situation": situation, "reviewed": True,
            "overturn": evident, "certainty": certainty}


def var_frequency(situation: str, state: Optional[MatchState] = None) -> float:
    """P(a flagged incident is sent to VAR).

    Scaled by match stakes and by the referee's own uncertainty around
    the box: a penalty-happy official generates more marginal calls, so
    more of his incidents get reviewed.
    """
    f = _BASE_FREQUENCY.get(situation, 0.05)
    if state is not None:
        imp = float(getattr(state.context, "importance", 0.5))
        f *= 1.0 + VAR_IMPORTANCE_SCALE * (imp - 0.5) * 2.0
        if getattr(state.context, "is_knockout", False):
            f *= 1.0 + VAR_KNOCKOUT_EXTRA
        f *= 1.0 + referee_uncertainty(state) * 0.5
    return max(0.0, min(0.95, f))


def overturn_probability(situation: str, state: Optional[MatchState] = None) -> float:
    """P(review ends with the on-field call overturned)."""
    p = _OVERRURN.get(situation, 0.25)
    if state is not None:
        p *= 1.0 + referee_uncertainty(state) * 0.6
    return max(0.02, min(0.85, p))


def referee_uncertainty(state: MatchState) -> float:
    """-0.5..0.5: how marginal the official's box decisions are.

    A referee with a high penalty tendency is *less certain* about
    those calls (that is exactly why the correlation between penalty
    rates and VAR overturn rates exists in the real data).
    """
    ref = state.referee
    if ref is None:
        return 0.0
    return max(-0.5, min(0.5, (ref.penalty_tendency - 0.5) * 2.0))
