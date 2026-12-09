"""Deterministic, seeded random number streams.

Every match gets its own ``RandomStream`` derived from a match seed.
Each subsystem in the engine uses the *same* stream so that reproducing a
seed reproduces the entire match byte-for-byte.  When debug mode is enabled
the stream also records every roll so a match can be inspected afterwards.

The core principle (Rule 5 / step 55): randomness creates uncertainty, never
nonsense.  All uncertainty is produced here and used everywhere else.
"""

from __future__ import annotations

import math
import random as _random
from typing import List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
#  Global default stream (used for world generation, match seeds, etc.)
# ---------------------------------------------------------------------------

_global = _random.Random()


def set_seed(seed):
    _global.seed(seed)


def seed(seed):
    set_seed(seed)


def random() -> float:
    return _global.random()


class RandomStream:
    """A self-contained seeded stream with a roll log for debug mode.

    All distributions used by the match engine go through this class.  The
    optional ``rolls`` list lets DebugMode show exactly what was rolled and
    where (see core.debug).
    """

    __slots__ = ("_rng", "seed", "rolls", "debug")

    def __init__(self, seed: Optional[int] = None, debug: bool = False):
        self._rng = _random.Random(seed)
        self.seed = seed
        self.debug = debug
        self.rolls: List[dict] = []

    # ------------------------------------------------------------------
    #  Core primitives
    # ------------------------------------------------------------------
    def rand(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._rng.gauss(mu, sigma)

    def expovariate(self, lambd: float = 1.0) -> float:
        return self._rng.expovariate(lambd)

    # ------------------------------------------------------------------
    #  Football-specific helpers
    # ------------------------------------------------------------------
    def chance(self, probability: float, context: str = "") -> bool:
        """True with probability (clamped to [0,1]). Logged for debugging."""
        p = max(0.0, min(1.0, probability))
        r = self._rng.random()
        if self.debug:
            self.rolls.append({"type": "chance", "p": p, "r": r, "ctx": context})
        return r < p

    def poisson(self, lam: float) -> int:
        """Poisson sample (Knuth)."""
        lam = max(0.0, lam)
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while True:
            p *= self._rng.random()
            if p <= L:
                return k
            k += 1

    def beta(self, alpha: float, beta: float) -> float:
        return self._rng.betavariate(alpha, beta)

    def logistic(self, mu: float = 0.0, s: float = 1.0) -> float:
        """Logistic-distributed value (used for duel resolution)."""
        u = self._rng.random()
        if u <= 0.0:
            return -1e9
        if u >= 1.0:
            return 1e9
        return mu + s * math.log(u / (1.0 - u))

    def choice(self, seq: Sequence):
        return self._rng.choice(seq)

    def choices(self, population, weights, k: int = 1):
        return self._rng.choices(population, weights=weights, k=k)

    def weighted(self, options, weights, context: str = ""):
        """Return one index from ``options`` chosen by ``weights``."""
        w = [max(0.0, x) for x in weights]
        total = sum(w)
        if total <= 0:
            idx = self.randint(0, len(options) - 1)
        else:
            r = self._rng.random() * total
            acc = 0.0
            idx = len(options) - 1
            for i, wi in enumerate(w):
                acc += wi
                if r < acc:
                    idx = i
                    break
        if self.debug:
            self.rolls.append({"type": "weighted", "weights": w, "idx": idx, "ctx": context})
        return idx

    def shuffle(self, items: list) -> None:
        self._rng.shuffle(items)

    def sample(self, population, k: int):
        return self._rng.sample(population, k)