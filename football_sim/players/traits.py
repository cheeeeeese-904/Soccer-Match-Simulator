"""Player signature traits (section 2 "identikit" of the blueprint).

A trait is a deterministic binary label derived from the attribute
vector in :func:`infer` — never rolled, never stored separately from
attributes, so the same attribute vector always yields the same
signature and replays are bit-identical.

Traits do two jobs in the engine:

* **Hooks** admirably mirror real "identikit" scouting: a long-shot
  specialist takes more and better attempts from range, an aerial
  threat turns crosses into headers that convert, a set-piece taker
  owns the dead-ball, a draw-foul artist wins cheap free kicks and
  penalties, and a big-game player raises his level in knockout / high
  importance matches.

* **Parity** is preserved by construction: inference is a pure function
  of the 0..100 attribute vector, so an evenly-matched fixture has the
  same signature frequency on both sides and the calibration gates
  (balanced opponents) stay put.

GK-less: outfield signature traits are never inferred for a goalkeeper.
"""

from __future__ import annotations

from typing import Dict

# The five signature traits, in the order the event log / analytics
# expect them.
INFERRED_TRAITS = (
    "long_shot_specialist",
    "aerial_threat",
    "set_piece_taker",
    "draws_fouls",
    "big_game_player",
)

# ---------------------------------------------------------------------------
#  Inference gates  (pure function of the attribute vector)
# ---------------------------------------------------------------------------

# threshold: (AND of attribute gates)
_TRAIT_GATES = {
    "long_shot_specialist": {"long_shots": 76.0, "shot_power": 66.0},
    "aerial_threat": {"jumping": 80.0, "heading": 70.0},
    "set_piece_taker": {"crossing": 82.0},
    "draws_fouls": {"dribbling": 78.0, "balance": 72.0, "agility": 68.0},
    "big_game_player": {"composure": 76.0, "concentration": 70.0,
                        "decisions": 65.0},
}

# One-skill escapes for traits that are fundamentally about a single
# elite weapon (a brilliant crosser is a set-piece taker even if his
# long passing is ordinary) — the escape is encoded as an OR on the
# primary gate above.
_OR_ESCAPES = {
    "set_piece_taker": {"long_passing": 82.0, "shot_power": 82.0},
}


def infer(attributes: Dict[str, float], position: str) -> Dict[str, bool]:
    """Return the signature-trait map for an attribute vector.

    Deterministic and RNG-free: the same vector always yields the same
    signature.  Nothing is drawn from the match RNG here, so trait
    inference never perturbs replay streams.
    """
    out: Dict[str, bool] = {}
    if position == "GK":
        return out
    for trait in INFERRED_TRAITS:
        gates = _TRAIT_GATES[trait]
        ok = all(float(attributes.get(k, 0.0)) >= v for k, v in gates.items())
        escape = _OR_ESCAPES.get(trait)
        if escape is not None and not ok:
            ok = any(float(attributes.get(k, 0.0)) >= v
                     for k, v in escape.items())
        out[trait] = ok
    return out


def has(player, trait: str) -> bool:
    """True when ``player`` carries the inferred trait."""
    return bool(getattr(player, "traits", {}).get(trait))


# ---------------------------------------------------------------------------
#  Hook strengths  (calibrated; see testing/calibration.py)
# ---------------------------------------------------------------------------

# xG multiplier for a long-shot specialist's attempts from range.
LONG_SHOT_XG_MULT = 1.12

# xG multiplier for an aerial threat's headers (crosses, corners).
AERIAL_XG_MULT = 1.06

# Attribute points added to the dead-ball delivery quality when the
# chosen set-piece taker is on the ball (corners / wide free kicks).
SET_PIECE_QUALITY_BONUS = 9.0

# Additive on the referee's foul_call for a draw-foul artist being
# fouled (dribble duels).
DRAWS_FOULS_BONUS = 0.08

# Additive on the in-box penalty roll for a draw-foul artist being
# bundled over in the area.
DRAWS_FOULS_BOX_BONUS = 0.008

# Additive on chance_goes_to_shot's ``p`` for a big-game player in a
# high-importance match (>= 0.75).
BIG_GAME_DECISION_BONUS = 0.05

# Additive shoot weight for a long-shot specialist holding the ball
# in the final third (mid-third appetite scales with the shoot weight
# there).  Kept modest: range attempts are a signature taste, not a
# volume flood — too big a weight reshoots the whole shot economy.
LONG_SHOT_SHOOT_WEIGHT = 0.8