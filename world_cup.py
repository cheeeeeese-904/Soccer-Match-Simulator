import random
import collections
import time
import math
import unicodedata
from datetime import datetime
from functools import lru_cache
import itertools
import re
import statistics as _statistics
import copy as _copy

# ====================================================================
# NUMERIC/SHIM LAYER
# Real numpy / scipy / pandas are used when available (faster).
# Minimal pure-Python shims provide a fallback on minimal runtimes.
# ====================================================================

def _gauss(mu=0.0, sigma=1.0):
    u1 = random.random()
    if u1 < 1e-9:
        u1 = 1e-9
    u2 = random.random()
    return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

def _gammavariate(alpha, beta):
    if alpha <= 0.0 or beta <= 0.0:
        return 0.0
    if alpha > 1.0:
        ainv = math.sqrt(2.0 * alpha - 1.0)
        bbb = alpha - math.log(4.0)
        ccc = alpha + ainv
        while True:
            u1 = random.random()
            if not 1e-7 < u1 < 0.9999999:
                continue
            u2 = 1.0 - random.random()
            v = math.log(u1 / (1.0 - u1)) / ainv
            x = alpha * math.exp(v)
            z = u1 * u1 * u2
            r = bbb + ccc * v - x
            if r + 2.5040773967762742 - 4.5 * z >= 0.0 or r >= math.log(z):
                return x * beta
    elif alpha == 1.0:
        return -math.log(1.0 - random.random()) * beta
    else:
        e_const = 2.718281828459045
        while True:
            u = random.random()
            b = (e_const + alpha) / e_const
            p = b * u
            if p <= 1.0:
                x = p ** (1.0 / alpha)
            else:
                x = -math.log((b - p) / alpha)
            u1 = random.random()
            if p > 1.0:
                if u1 <= x ** (alpha - 1.0):
                    break
            elif u1 <= math.exp(-x):
                break
        return x * beta

def _betavariate(a, b):
    y = _gammavariate(a, 1.0)
    if y == 0.0:
        return 0.0
    return y / (y + _gammavariate(b, 1.0))

def _poisson(lam):
    if lam <= 0.0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= random.random()
        if p <= L:
            return k - 1

def _weighted_index(n, weights):
    total = 0.0
    for w in weights:
        total += w
    r = random.random() * total
    acc = 0.0
    for i in range(n):
        acc += weights[i]
        if r <= acc:
            return i
    return n - 1

def _clip(x, lo, hi):
    # numpy allows None to mean "no bound on that side" (np.clip(v, 0.0, None)
    # is used for the ball-carrier weights); the shim must accept it too.
    if lo is not None and x < lo:
        return lo
    if hi is not None and x > hi:
        return hi
    return x


def _shot_channel(shot_type, phase, route, style=None):
    """Deterministic coarse pitch-x (0..10) for a shot, derived from the shot
    type / phase / route - used ONLY by the visual replay + static recap.
    No RNG is drawn here, so the calibrated match stream is untouched.

    v12.3: style separates the places a tactic shoots from.  A direct side
    shoots earlier and from wider, longer places; possession works into the
    box; a press wins the ball close to goal.
    """
    if shot_type == "penalty":
        return 5
    cornerish = route in ("corner", "free_kick") or "header" in shot_type
    if shot_type in ("close_range", "tap_in", "header_close", "volley"):
        return 8 if cornerish else 6
    if shot_type == "one_on_one":
        return 8 if style == "gegenpress" else 6
    if shot_type == "open_play_close":
        return 6
    if shot_type in ("header_mid", "header_far", "long_range",
                     "long_shot", "open_play_far"):
        return 7 if cornerish else 4
    if shot_type == "open_play_mid":
        if style == "direct":
            return 4
        if style == "possession":
            return 6
    return 5

class _Arr(object):
    def __init__(self, items):
        self._items = list(items)
    def __setitem__(self, i, value):
        # The engine mutates weight vectors in place (weights[i] *= 0.35 in
        # _get_fouling_player), which the old shim could not do.
        self._items[i] = value
    def __len__(self):
        return len(self._items)
    def __iter__(self):
        return iter(self._items)
    def __getitem__(self, i):
        return self._items[i]
    def __repr__(self):
        return repr(self._items)
    def sum(self):
        return sum(self._items)
    def mean(self):
        if _statistics is not None and self._items:
            try:
                return _statistics.mean(self._items)
            except Exception:
                pass
        return sum(self._items) / len(self._items) if self._items else 0.0
    def __truediv__(self, other):
        return _Arr([x / other for x in self._items])
    def __itruediv__(self, other):
        self._items = [x / other for x in self._items]
        return self
    def __mul__(self, other):
        return _Arr([x * other for x in self._items])
    def __imul__(self, other):
        self._items = [x * other for x in self._items]
        return self
    def __pow__(self, p):
        return _Arr([x ** p for x in self._items])

class _NpRandom(object):
    def default_rng(self, seed=None):
        return _NpRandom()
    def choice(self, n, p=None):
        if p is None:
            return random.randint(0, n - 1)
        return _weighted_index(n, p)
    def normal(self, loc=0.0, scale=1.0):
        return _gauss(loc, scale)
    def poisson(self, lam=1.0):
        return _poisson(lam)
    def negative_binomial(self, n=1.0, p=0.5):
        cnt = 0
        successes = 0
        while successes < n:
            if random.random() < p:
                successes += 1
            else:
                cnt += 1
        return cnt
    def uniform(self, low=0.0, high=1.0):
        return random.uniform(low, high)

class _Np(object):
    random = _NpRandom()
    def clip(self, x, lo, hi):
        # Vectorised form: np.clip(np.array(v), lo, hi) is used all over the
        # engine (ball-carrier weights, momentum traces).  The old shim only
        # handled scalars, so a match crashed on the first possession on a
        # runtime without numpy.
        if isinstance(x, _Arr) or isinstance(x, (list, tuple)):
            items = list(x)
            return _Arr([_clip(v, lo, hi) for v in items])
        return _clip(x, lo, hi)
    def mean(self, x):
        if _statistics is not None:
            x = list(x)
            if x:
                try:
                    return _statistics.mean(x)
                except Exception:
                    pass
        return sum(x) / len(x) if x else 0.0
    def exp(self, x):
        return math.exp(x)
    def sign(self, x):
        return 1 if x > 0 else (-1 if x < 0 else 0)
    def abs(self, x):
        if isinstance(x, _Arr) or isinstance(x, (list, tuple)):
            return _Arr([abs(v) for v in x])
        return abs(x)
    def array(self, x, dtype=None):
        return _Arr(x)

try:
    import numpy as np
except ImportError:
    np = _Np()

class _StatNorm(object):
    def rvs(self, loc=0.0, scale=1.0):
        return _gauss(loc, scale)

class _StatUniform(object):
    def rvs(self, loc=0.0, scale=1.0):
        return random.uniform(loc, loc + scale)

class _StatBernoulli(object):
    def rvs(self, p=0.5):
        return 1 if random.random() < p else 0

class _StatPoisson(object):
    def rvs(self, lam=1.0):
        return _poisson(lam)

class _StatBeta(object):
    def rvs(self, a=1.0, b=1.0):
        return _betavariate(a, b)

class _StatNBinom(object):
    def rvs(self, n=1.0, p=0.5):
        # Negative binomial: number of failures before n successes
        # Using gamma-Poisson mixture
        from math import lgamma
        import random
        if n <= 0 or p <= 0 or p >= 1:
            return 0
        # Use rejection sampling for non-integer n
        if n == int(n):
            # Integer n: sum of n geometric random variables
            count = 0
            for _ in range(int(n)):
                count += int(random.random() < p) == 0  # simplified
            return int(_poisson(n * (1.0 - p) / p))
        else:
            # Gamma-Poisson mixture for real n
            gamma_val = _gammavariate(n, (1.0 - p) / p)
            return int(_poisson(gamma_val))

class _StatBinom(object):
    def rvs(self, n=1, p=0.5):
        # Binomial distribution: sum of n Bernoulli trials
        if n <= 0 or p <= 0:
            return 0
        if p >= 1:
            return n
        count = 0
        for _ in range(int(n)):
            if random.random() < p:
                count += 1
        return count

class _Stats(object):
    norm = _StatNorm()
    uniform = _StatUniform()
    bernoulli = _StatBernoulli()
    poisson = _StatPoisson()
    beta = _StatBeta()
    nbinom = _StatNBinom()
    binom = _StatBinom()

try:
    from scipy import stats
except ImportError:
    stats = _Stats()

class _DataFrame(object):
    def __init__(self, rows):
        self.rows = rows
    def head(self, n=5):
        return _DataFrame(self.rows[:n])

class _Pandas(object):
    def DataFrame(self, rows):
        return _DataFrame(rows)

try:
    import pandas as pd
except ImportError:
    pd = _Pandas()

# ====================================================================
# DATA & ML STACK (v9.3)
# numpy / scipy / pandas are brought in above (real when installed,
# lightweight shims otherwise). The modelling stack below is strictly
# optional - each library is imported when present and set to None on a
# minimal runtime, so the game never hard-fails on a missing package.
# ====================================================================

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

try:
    import sklearn
except ImportError:
    sklearn = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import catboost as cb
except ImportError:
    cb = None

# ====================================================================
# CONFIGURATION
# ====================================================================

VERSION = "v12.4"
SHOW_COMMENTARY = True

# ====================================================================
# COMMENTARY SYSTEM
# ====================================================================
#
# Hundreds of templated commentary lines so every match sounds fresh.
# Placeholders: {p}=player  {t}=team  {o}=opponent  {gk}=keeper
#               {a}=assister  {d}=shot description  {desc}=shot desc
#
# ====================================================================

SHOT_DESC = {
    "penalty": "from the penalty spot",
    "header_close": "with his head",
    "header_mid": "with his head",
    "header_far": "with his head",
    "one_on_one": "one-on-one",
    "tap_in": "from close range",
    "long_shot": "from distance",
    "volley": "with a sublime volley",
    "open_play_close": "from close range",
    "open_play_mid": "from the edge of the box",
    "open_play_far": "from distance",
    "free_kick": "from the free-kick",
}

_COMMENTARY = {

    "GOAL": [
        "GOAL! {p} finds the back of the net! {t} celebrate!",
        "GOAL! {p} with a clinical finish!",
        "GOAL! It's a brilliant goal from {p}!",
        "GOAL! {p} makes no mistake!",
        "GOAL! Unstoppable! {p} scores for {t}!",
        "GOAL! {p} buries it! The net ripples for {t}!",
        "GOAL! A cool, calm finish from {p}!",
        "GOAL! {p} with a thunderous strike!",
        "GOAL! {p} picks out the corner brilliantly!",
        "GOAL! The ball ends up in the back of the net! {p} the scorer!",
        "GOAL! {p} tucks it away for {t}!",
        "GOAL! Absolutely wonderful from {p}!",
        "GOAL! {p} with the finish his performance deserved!",
        "GOAL! {t} score! {p} is the man on target!",
        "GOAL! {p} lets fly and finds the net!",
        "GOAL! A stunning effort from {p} makes it count!",
        "GOAL! {p} beats the keeper all ends up!",
        "GOAL! {p} converts the chance! {t} are in dreamland!",
        "GOAL! {p} - what a goal that is!",
        "GOAL! {p} smashes it home for {t}!",
        "GOAL! A great team move finished by {p}!",
        "GOAL! {p} rises to the occasion!",
        "GOAL! {p} with ice in his veins!",
        "GOAL! {p} gets his reward with a goal!",
        "GOAL! {p} rattles the net for {t}!",
        "GOAL! {p} makes it look easy!",
        "GOAL! {p} slots home for {t}!",
        "GOAL! {p} strikes gold for {t}!",
        "GOAL! {p} puts it away with aplomb!",
        "GOAL! {p} - and that's a goal of real quality!",
        "GOAL! {p} rifles it into the top corner!",
        "GOAL! {p} with a poacher's finish!",
        "GOAL! {p} with a moment of magic!",
        "GOAL! {p} produces a superb finish!",
        "GOAL! {p} scores at the near post!",
        "GOAL! {p} finds the far corner!",
        "GOAL! {p} bends it in!",
        "GOAL! {p} taps it in from close range!",
        "GOAL! {p} with the volley - what a hit!",
        "GOAL! {p} curls one past the keeper!",
        "GOAL! {p} shoots and scores! What a moment for {t}!",
        "GOAL! {p} shows great composure to score!",
        "GOAL! {p} fires in from the edge of the box!",
        "GOAL! {p} with a scorcher!",
        "GOAL! {p} scores a cracker!",
        "GOAL! {p} is mobbed by his teammates after scoring!",
        "GOAL! {p} scores! {t} fans erupt!",
        "GOAL! {p} delivers when it matters!",
        "GOAL! {p} finishes off a brilliant move!",
        "GOAL! {p} scores with a delightful chip!",
        "GOAL! {p} lashes it into the roof of the net!",
        "GOAL! {p} with a composed side-foot finish!",
        "GOAL! {p} slams it past the keeper!",
        "GOAL! {p} finishes from a tight angle!",
        "GOAL! {p} takes it brilliantly and scores!",
        "GOAL! {p} outruns the defence and scores!",
        "GOAL! {p} with a sweeping finish!",
        "GOAL! {p} scores against the run of play!",
        "GOAL! {p} finishes after great build-up!",
        "GOAL! {p} is at the back post to score!",
        "GOAL! {p} - sensational from the striker!",
        "GOAL! {p} picks the ball out of the air and scores!",
        "GOAL! {p} - the keeper had no chance!",
        "GOAL! {p} makes it count with a cool finish!",
    ],

    # v10.6: header-specific goal narration. A header can never pick a
    # foot-technique phrase ("with the volley", "chips it", ...).
    "GOAL_HDR": [
        "GOAL! {p} heads it in with power!",
        "GOAL! {p} with a powerful header!",
        "GOAL! {p} rises highest and heads home!",
        "GOAL! {p} climbs highest and powers the header in!",
        "GOAL! {p} glances a header into the corner!",
        "GOAL! {p} - impeccable timing to plant a header home!",
        "GOAL! {p} wins the aerial battle and buries it!",
        "GOAL! {p} meets it cleanly and heads in!",
        "GOAL! {p} with a towering header!",
        "GOAL! {p} heads it down into the net!",
    ],

    "GOAL_FIRST": [
        "GOAL! {p} gets the crucial breakthrough!",
        "GOAL! {p} breaks the deadlock for {t}!",
        "GOAL! {p} makes the breakthrough!",
        "GOAL! {p} nets the opener!",
    ],

    "GOAL_LEAD": [
        "GOAL! {p} puts {t} ahead!",
        "GOAL! What a strike from {p}! {t} are in front!",
        "GOAL! {p} fires {t} into the lead!",
        "GOAL! {p} has done it! {t} hit the front!",
        "GOAL! {p} gives {t} the lead!",
        "GOAL! {p} is there to score! {t} lead!",
    ],

    "GOAL_EXT": [
        "GOAL! {p} doubles the advantage for {t}!",
        "GOAL! {p} extends {t}'s lead!",
        "GOAL! {p} seals it for {t}!",
    ],

    "GOAL_EQUALIZER": [
        "GOAL! {p} draws {t} level!",
        "GOAL! {p} completes the comeback!",
        "GOAL! {p} pulls one back for {t}!",
        "GOAL! {p} fires {t} back into the game!",
    ],

    "GOAL_ARREARS": [
        "GOAL! {p} pulls one back for {t}!",
        "GOAL! {p} fires {t} back into the game!",
    ],

    "SAVE": [
        "SAVE! {gk} denies {p}!",
        "SAVE! What a stop from {gk}!",
        "SAVE! {gk} gets a fingertip to it!",
        "SAVE! {gk} parries it away!",
        "SAVE! Brilliant reflex save by {gk}!",
        "SAVE! {gk} keeps it out!",
        "SAVE! {gk} gets down well to save!",
        "SAVE! {gk} makes a comfortable save!",
        "SAVE! {gk} pushes it wide!",
        "SAVE! {gk} with a fine save to deny {p}!",
        "SAVE! {gk} claws it off the line!",
        "SAVE! {gk} stands tall and saves!",
        "SAVE! {gk} smothers the effort!",
        "SAVE! {gk} beats it away with both fists!",
        "SAVE! {gk} is equal to it!",
        "SAVE! {gk} gets a strong hand to it!",
        "SAVE! {gk} turns it away at full stretch!",
        "SAVE! {gk} does well to save!",
        "SAVE! {gk} saves with his legs!",
        "SAVE! {gk} denies {p} from close range!",
        "SAVE! {gk} is down quickly and saves!",
        "SAVE! {gk} makes a world-class save!",
        "SAVE! {gk} blocks it with his feet!",
        "SAVE! {gk} acrobatically keeps it out!",
        "SAVE! {gk} with a flying save!",
        "SAVE! {gk} reacts superbly to keep it out!",
        "SAVE! {gk} makes the save - {p} can't believe it!",
        "SAVE! {gk} palms it to safety!",
        "SAVE! {gk} gathers the ball cleanly!",
        "SAVE! {gk} dives to his left and saves!",
        "SAVE! {gk} dives to his right and saves!",
        "SAVE! {gk} somehow keeps it out!",
        "SAVE! {gk} gets a glove on it!",
        "SAVE! {gk} makes himself big and saves!",
        "SAVE! {gk} denies {p} with a superb stop!",
        "SAVE! {gk} reacts brilliantly!",
        "SAVE! {gk} pulls off a save!",
        "SAVE! {gk} springs to his right and saves!",
        "SAVE! {gk} and the defence breathe a sigh of relief!",
        "SAVE! {gk} collects it at the second attempt!",
        "SAVE! {gk} beats the ball away!",
        "SAVE! {gk} thumps it clear!",
        "SAVE! {gk} makes the stop look simple!",
        "SAVE! {gk} is in the right place at the right time!",
        "SAVE! {gk} reads it well and saves!",
        "SAVE! {gk} stands firm and saves!",
        "SAVE! {gk} blocks the effort with his body!",
        "SAVE! {gk} makes a double save!",
        "SAVE! {gk} denies {p} - huge moment!",
        "SAVE! {gk} keeps {o} in the game!",
        "SAVE! {gk} produces a stunning stop!",
        "SAVE! {gk} is unbeatable there!",
        "SAVE! {gk} does enough to keep it out!",
        "SAVE! {gk} with an incredible reaction!",
        "SAVE! {gk} saves and the danger is cleared!",
        "SAVE! {gk} drops down and holds it!",
        "SAVE! {gk} makes a routine save look difficult!",
        "SAVE! {gk} gets a strong hand to it - close call for {o}!",
        "SAVE! {gk} - point-blank, and he's kept it out!",
        "SAVE! {gk} throws himself at it - what a save!",
        "SAVE! {gk} is there again to deny {p}!",
    ],

    "PENALTY_SAVE": [
        "SAVE! {gk} guesses the right way and keeps out {p}'s spot kick!",
        "SAVE! {gk} dives low to beat away {p}'s penalty!",
        "SAVE! {gk} reads {p} and pulls off a brilliant penalty save!",
        "{gk} stands tall and saves {p}'s effort from the spot!",
        "SAVE! {gk} gets a strong hand to {p}'s penalty!",
    ],

    "PENALTY_MISS": [
        "PENALTY MISSED! {p} drags the spot kick wide of the post!",
        "PENALTY MISSED! {p} blazes the penalty over the bar!",
        "The spot kick is scuffed - {p} can't keep it down!",
        "{p} steps up and misses the penalty - agonising!",
        "PENALTY MISSED! {p} fires it high and wide from 12 yards!",
    ],

    "SHOT_MISS": [
        "SHOT! {p} fires wide of the far post!",
        "SHOT! {p} drags his effort wide!",
        "SHOT! {p} blasts over the crossbar!",
        "SHOT! {p} curls it just wide!",
        "SHOT! {p} with a wayward effort!",
        "SHOT! {p} skies it into the stands!",
        "SHOT! {p} hits it over!",
        "SHOT! {p} sends it wide!",
        "SHOT! {p} with a mis-hit effort!",
        "SHOT! {p} slices it wide!",
        "SHOT! {p} pulls his shot wide!",
        "SHOT! {p} shoots wide when he should have scored!",
        "SHOT! {p} hammers it over the bar!",
        "SHOT! {p} launches it into row Z!",
        "SHOT! {p} gets it all wrong and fires over!",
        "SHOT! {p} with a scuffed effort that goes wide!",
        "SHOT! {p} curls one over the top!",
        "SHOT! {p} just can't keep it down!",
        "SHOT! {p} leans back and sends it over!",
        "SHOT! {p} lifts it high and wide!",
        "SHOT! {p} flashes it across goal and wide!",
        "SHOT! {p} drags the shot well wide!",
        "SHOT! {p} sees his shot drift wide!",
        "SHOT! {p} shoots and it whistles past the post!",
        "SHOT! {p} fires into the side netting!",
        "SHOT! {p} balloons it over!",
        "SHOT! {p} puts it over from a great position!",
        "SHOT! {p} - the ball flies over!",
        "SHOT! {p} hits the stands behind the goal!",
        "SHOT! {p} snatches at it and sends it wide!",
        "SHOT! {p} with a snapshot that goes over!",
        "SHOT! {p} - oh, he's put it over!",
        "SHOT! {p} scuffs his shot wide!",
        "SHOT! {p} with an errant shot!",
        "SHOT! {p} blazes it over from distance!",
        "SHOT! {p} shanks it wide!",
        "SHOT! {p} rifled it just past the post!",
        "SHOT! {p} - not far away, but it's wide!",
        "SHOT! {p} misses the target with his effort!",
        "SHOT! {p} skies a volley!",
        "SHOT! {p} fires over after cutting inside!",
        "SHOT! {p} sees his header drift wide!",
        "SHOT! {p} heads over the bar!",
        "SHOT! {p} plants his header wide!",
        "SHOT! {p} with a tame effort that bobbles wide!",
        "SHOT! {p} mishits it completely!",
        "SHOT! {p} - the shot is off target!",
        "SHOT! {p} lets it fly and it sails over!",
        "SHOT! {p} drives it wide of the upright!",
        "SHOT! {p} opens up and shoots, but it's wide!",
        "SHOT! {p} gets under it and sends it over!",
        "SHOT! {p} with a shot that lacks direction!",
        "SHOT! {p} can't keep his effort down!",
        "SHOT! {p} curls it inches wide!",
        "SHOT! {p} - so close! It rattles the side netting!",
        "SHOT! {p} thumps it high into the crowd!",
        "SHOT! {p} tries his luck from range and misses!",
        "SHOT! {p} lets rip but drags it wide!",
        "SHOT! {p} sees his effort sail past the post!",
        "SHOT! {p} is off target with a snapshot!",
        "SHOT! {p} has a go but it's over!",
        "SHOT! {p} shoots from distance - it's over!",
        "SHOT! {p} with the outside of the boot, but it drifts wide!",
        "SHOT! {p} makes contact and it goes over!",
        "SHOT! {p} - his shot lacks power and curls away!",
        "SHOT! {p} sends a low shot skidding wide!",
        "SHOT! {p} strikes it and watches it sail over!",
        "SHOT! {p} with a first-time effort that flies over!",
        "SHOT! {p} hits the ball first time - wide!",
        "SHOT! {p} catches it well but it's just wide!",
        "SHOT! {p} drives narrowly wide!",
        "SHOT! {p} puts too much on it and it sails over!",
        "SHOT! {p} fires an effort well over!",
        "SHOT! {p} tries to pick the corner but misses!",
        "SHOT! {p} - that one's ballooned over!",
        "SHOT! {p} with his weaker foot, and it's over!",
        "SHOT! {p} - tremendous effort, but off target!",
        "SHOT! {p} has a pop from range - wide!",
        "SHOT! {p} curls his shot past the post!",
        "SHOT! {p} sends his effort flying over!",
        "SHOT! {p} - straight down the keeper's throat... no, wide!",
        "SHOT! {p} overhits it and the chance is gone!",
    ],

    "NEAR_MISS": [
        "SO CLOSE! {p} is inches from the top corner!",
        "INCREDIBLE! {p} should have scored - how did that stay out?!",
        "WHAT A MISS! {p} has to hit the target there!",
        "{p} almost writes himself into the match - agonisingly wide!",
        "UNBELIEVABLE! {p} sees his effort flash just wide of the upright!",
        "{p} - an absolute sitter, and it's gone begging!",
        "SO UNLUCKY! {p} rattles the post and it spins away!",
    ],

    "POST": [
        "OFF THE POST! {p} is denied by the woodwork!",
        "POST! {p} rattles the frame of the goal!",
        "SO CLOSE! {p} hits the post!",
        "WOODWORK! {p} hits the crossbar!",
        "OFF THE CROSSBAR! {p} can't believe it!",
        "POST AND OUT! {p} denied by the frame!",
        "POST! {p} thumps it against the upright!",
        "OFF THE WOODWORK! {p} so unlucky!",
        "THE BAR! {p} is denied by the crossbar!",
        "RATTLED THE FRAME! {p} can't believe his luck!",
    ],

    "YELLOW": [
        "YELLOW CARD! {p} is booked for a late challenge.",
        "YELLOW CARD! {p} goes into the referee's book.",
        "YELLOW CARD! {p} shown a card for a cynical foul.",
        "YELLOW CARD! {p} - the ref has had enough.",
        "YELLOW CARD! {p} is cautioned.",
        "YELLOW CARD! A reckless tackle from {p}.",
        "YELLOW CARD! {p} brings down his man and is booked.",
        "YELLOW CARD! {p} is shown the yellow.",
        "YELLOW CARD! {p} picks up a booking.",
        "YELLOW CARD! {p} goes in the book for that foul.",
        "YELLOW CARD! {p} is booked, and he does not like it.",
        "YELLOW CARD! {p} - that's a yellow.",
        "YELLOW CARD! {p} gets a yellow for that tackle.",
        "YELLOW CARD! {p} booked after stopping the counter.",
        "YELLOW CARD! {p} sees yellow for that challenge.",
        "YELLOW CARD! {p} is punished for the foul.",
        "YELLOW CARD! {p} - a booking follows the foul.",
        "YELLOW CARD! {p} goes into the notebook.",
        "YELLOW CARD! {p} - the referee produces the card.",
        "YELLOW CARD! {p} is lucky it's only a yellow!",
        "YELLOW CARD! {p} - a deserved caution.",
        "YELLOW CARD! {p} fouls and is booked.",
        "YELLOW CARD! {p} is carded for the challenge.",
        "YELLOW CARD! {p} pays the price with a booking.",
        "YELLOW CARD! {p} - the ref brandishes a card.",
        "YELLOW CARD! {p} gets a yellow for a professional foul.",
        "YELLOW CARD! {p} - that's a harsh one, but it's a card.",
        "YELLOW CARD! {p} is sanctioned.",
        "YELLOW CARD! {p} is cautioned for the tackle.",
        "YELLOW CARD! {p} - a yellow card, and he knows it.",
        "YELLOW CARD! {p} - the challenge earns a booking.",
        "YELLOW CARD! {p} - he'll have to be careful now.",
        "YELLOW CARD! {p} is booked - a fair decision.",
        "YELLOW CARD! {p} - one to forget for him.",
        "YELLOW CARD! {p} is carded - {t} will be cautious now.",
    ],

    "RED_CARD": [
        "RED CARD! {p} is sent off!",
        "RED CARD! {p} is off! That's a dismissal!",
        "RED CARD! {p} sees red!",
        "RED CARD! {p} receives his marching orders!",
        "RED CARD! {p} is shown the red!",
        "RED CARD! {p} - straight red for that!",
        "RED CARD! {p} - what a blow for {t}!",
        "RED CARD! {p} walks! {t} are down to ten!",
        "RED CARD! {p} is given his marching orders!",
        "RED CARD! {p} - a shocking decision!",
        "RED CARD! {p} is dismissed for a terrible tackle!",
        "RED CARD! {p} - the ref wastes no time!",
        "RED CARD! {p} - {t} now face an uphill battle!",
        "RED CARD! {p} - it's a red card for the player!",
        "RED CARD! {p} is sent for an early shower!",
        "RED CARD! {p} - his match is over!",
        "RED CARD! {p} - he's got to go!",
        "RED CARD! {p} - the game changes for {t}!",
        "RED CARD! {p} - that's a huge decision!",
        "RED CARD! {p} - he'll feel that in the dressing room!",
    ],

    "SECOND_YELLOW": [
        "RED CARD! {p} receives a second yellow - he's off!",
        "RED CARD! {p} - second yellow! He's dismissed!",
        "RED CARD! {p} sees a second yellow and walks!",
        "RED CARD! {p} - that's two yellows. Off he goes!",
        "RED CARD! {p} is sent off for a second bookable offence!",
        "RED CARD! {p} - a second yellow card ends his game!",
        "RED CARD! {p} picks up a second yellow and is sent off!",
        "RED CARD! {p} - the ref reaches for red after a second yellow!",
        "RED CARD! {p} - two yellows, and he's gone!",
        "RED CARD! {p} is off after collecting a second booking!",
        "RED CARD! {p} - a second yellow, and he is off.",
        "RED CARD! {p} - second booking, and {t} are down to ten!",
    ],

    "PENALTY_AWARD": [
        "PENALTY! The referee points to the spot - {t} have a chance from 12 yards!",
        "PENALTY! {t} are awarded a spot kick!",
        "PENALTY! The ref has no doubt - it's a penalty to {t}!",
        "PENALTY! {p} is brought down and the referee points to the spot!",
        "PENALTY! A clear foul - {t} will take it from the spot!",
        "PENALTY! The appeals are loud - and the referee points to the spot, penalty to {t}!",
        "PENALTY! {o} protest, but the decision stands - a spot kick for {t}!",
    ],

    "FOUL": [
        "FOUL! {p} is penalised for a late tackle.",
        "FOUL! {p} trips up his opponent.",
        "FOUL! {p} brings him down.",
        "FOUL! {p} - that's a foul.",
        "FOUL! {p} stops the attack with a foul.",
        "FOUL! {p} lunges in and it's a foul.",
        "FOUL! {p} catches him late.",
        "FOUL! {p} - needless challenge there.",
        "FOUL! {p} shoves his man over.",
        "FOUL! {p} - a mistimed challenge.",
        "FOUL! {p} clips his heels.",
        "FOUL! {p} - the ref blows for a foul.",
        "FOUL! {p} - a bit of needle there.",
        "FOUL! {p} takes the man out.",
        "FOUL! {p} - a sloppy challenge.",
        "FOUL! {p} - the whistle goes against him.",
        "FOUL! {p} - no complaints about that one.",
        "FOUL! {p} wrestles him to the ground.",
        "FOUL! {p} - a cheap foul to give away.",
        "FOUL! {p} arrives late and catches him.",
        "FOUL! {p} - the whistle goes.",
        "FOUL! {p} - a clear foul.",
        "FOUL! {p} - high boot, and it's a foul.",
        "FOUL! {p} - bodies everywhere, foul given.",
        "FOUL! {p} - tugging at the shirt.",
        "FOUL! {p} - handball, and the ref gives the foul.",
        "FOUL! {p} - a crunching challenge, but it's a foul.",
        "FOUL! {p} - he's cleaned him out.",
        "FOUL! {p} - a needless foul.",
        "FOUL! {p} - the referee intervenes.",
        "FOUL! {p} - a foul in the middle of the park.",
        "FOUL! {p} - reckless from the player.",
        "FOUL! {p} - a real bruiser of a challenge.",
        "FOUL! {p} - play is halted.",
        "FOUL! {p} - the attacker was going nowhere.",
        "FOUL! {p} - late, late challenge.",
        "FOUL! {p} is beaten and pulls him down.",
        "FOUL! {p} - frustrated, and it shows.",
        "FOUL! {p} clips him from behind.",
    ],

    "CORNER": [
        "CORNER! {t} win a corner.",
        "CORNER! It's a corner to {t}.",
        "CORNER! {p} wins a corner for {t}.",
        "CORNER! Deflected behind - corner to {t}.",
        "CORNER! {t} keep the pressure on and win a corner.",
        "CORNER! The ball is deflected out - corner {t}.",
        "CORNER! {t} will have a chance from the corner.",
        "CORNER! Another corner for {t}.",
        "CORNER! {p} sees his cross deflected out.",
        "CORNER! {t} are piling on the pressure - corner.",
        "CORNER! It's a corner kick to {t}.",
        "CORNER! {t} win another set-piece.",
        "CORNER! The keeper pushes it behind - corner.",
        "CORNER! Deflected wide for a corner to {t}.",
        "CORNER! {t} win a corner from the right.",
        "CORNER! {t} win a corner from the left.",
        "CORNER! A late deflection earns {t} a corner.",
        "CORNER! {t} will take it from the corner flag.",
        "CORNER! Chance for {t} from the corner.",
        "CORNER! {t} get a corner out of nothing.",
        "CORNER! {p}'s shot deflects out - corner.",
        "CORNER! The cross is blocked - corner to {t}.",
        "CORNER! {t} press forward and win a corner.",
        "CORNER! Another chance for {t} from the set piece.",
        "CORNER! {t} - that's a corner.",
        "CORNER! The ball trickles behind - corner {t}.",
        "CORNER! {t} earn a corner through persistence.",
        "CORNER! It's all happening - corner to {t}.",
        "CORNER! {t} win a corner, a good chance here.",
        "CORNER! Over the top and behind - corner to {t}.",
        "CORNER! {t} force the issue and win a corner.",
        "CORNER! {p} wins the corner under pressure.",
    ],

    "SUB_OFF": [
        "SUBSTITUTION: {p} comes off for {t}.",
        "SUBSTITUTION: {t} make a change - {p} replaced.",
        "SUBSTITUTION: {p} is replaced - {t} freshen things up.",
        "SUBSTITUTION: {p}'s game is done - change for {t}.",
        "SUBSTITUTION: {t} bring on fresh legs for {p}.",
        "SUBSTITUTION: {p} makes way for {t}.",
        "SUBSTITUTION: A change for {t} - {p} off.",
        "SUBSTITUTION: {t} swap things around, {p} withdrawn.",
        "SUBSTITUTION: {p} is taken off to a warm reception.",
        "SUBSTITUTION: {t} - {p} makes way for a teammate.",
        "SUBSTITUTION: {p} comes off - his work is done.",
        "SUBSTITUTION: {t} shake it up with a substitution.",
        "SUBSTITUTION: {p} departs the action for {t}.",
        "SUBSTITUTION: {t} signal a change - {p} off.",
        "SUBSTITUTION: {p} is subbed off by {t}.",
        "SUBSTITUTION: {t} look to freshen up - {p} replaced.",
        "SUBSTITUTION: {p} makes his way off the pitch.",
        "SUBSTITUTION: A tactical change for {t} - {p} off.",
        "SUBSTITUTION: {t} - a straight swap, {p} coming off.",
        "SUBSTITUTION: {p} walks off - {t} adjust.",
        "SUBSTITUTION: {t} introduce some fresh energy.",
        "SUBSTITUTION: {p} is replaced - the manager reacts.",
        "SUBSTITUTION: {t} make their move - {p} off.",
        "SUBSTITUTION: {p} heads to the bench for {t}.",
        "SUBSTITUTION: {t} - {p} is withdrawn from play.",
        "SUBSTITUTION: {p} gives way for {t}.",
        "SUBSTITUTION: A rotation for {t} - {p} off.",
        "SUBSTITUTION: {t} freshen the midfield, {p} off.",
        "SUBSTITUTION: {p} is replaced after a quiet spell.",
        "SUBSTITUTION: {t} - change coming up, {p} off.",
    ],

    # v12.4: an injury change names both men in one sentence. The old code
    # glued "  {rep} on - injury change." onto a SUB_OFF line, so it read
    # "Saliba makes way for a teammate.  Maxence Lacroix on - injury change."
    "SUB_INJURY": [
        "SUBSTITUTION: {p} cannot continue - {n} comes on for {t}.",
        "SUBSTITUTION: Injury for {t} - {p} off, {n} on.",
        "SUBSTITUTION: {p} limps off; {n} replaces him for {t}.",
        "SUBSTITUTION: {t} forced into a change - {n} on for the injured {p}.",
    ],

    "KICKOFF": [
        "KICK-OFF! We're underway!",
        "KICK-OFF! {t} get us started!",
        "KICK-OFF! The match begins!",
        "KICK-OFF! Here we go!",
        "KICK-OFF! Away we go!",
        "KICK-OFF! {t} restart the game!",
        "KICK-OFF! And the game is live!",
        "KICK-OFF! Time to get this started!",
        "KICK-OFF! The ball is rolling!",
        "KICK-OFF! We are off and running!",
        "KICK-OFF! {t} get the first half going!",
        "KICK-OFF! The first half begins!",
    ],

    "KICKOFF2": [
        "KICK-OFF! {t} kick off the second half!",
        "KICK-OFF! Play resumes!",
        "KICK-OFF! The second half is underway!",
        "KICK-OFF! The action is back!",
        "KICK-OFF! {t} restart the game!",
        "KICK-OFF! We're back for the second half!",
        "KICK-OFF! Here we go again!",
        "KICK-OFF! The teams return!",
        "KICK-OFF! Second half, and we're underway!",
        "KICK-OFF! {t} get the second half started!",
    ],

    "TEAM_TALK_DESPERATE": [
        "{t}'s manager is furious in the dressing room.",
        "{t} come out for the second half with fire in their eyes.",
        "{t}'s boss has ripped into his side. This will be a different 45 minutes.",
        "A desperate {t} side emerge for the second half.",
        "{t} managers rejig the shape - this is all or nothing now.",
    ],

    "TEAM_TALK_CHASING": [
        "{t} look a different team after the manager's half-time talk.",
        "{t} have been told to push up and be braver.",
        "{t}'s reshuffle signals an attack-first approach.",
        "{t} come out swinging - the manager demands more.",
    ],

    "TEAM_TALK_AHEAD": [
        "{t} were told to keep it tight and not get carried away.",
        "{t} start the second half steady, protecting the lead.",
        "{t}'s manager reinforces the game plan: ride out the storm.",
        "{t} are refusing to get giddy. Professional stuff.",
    ],

    "TEAM_TALK_LEVEL": [
        "{t} told to keep the same intensity in the second half.",
        "{t} emerge unfazed - par for the course.",
        "{t}'s manager wants more of the same.",
        "{t} need a spark - the manager has asked for calm heads.",
    ],

    "TEAM_TALK_SMASHING": [
        "{t} stroll out with a commanding half-time lead.",
        "{t} boss keeps his foot on the pedal - no easing off.",
        "{t} have one eye on the clock in the second half.",
    ],

    "SKILL_NUTMEG": [
        "NUTMEG! {p} plays it through {d}'s legs!",
        "{p} slides it between {d}'s legs - ooh, the crowd loved that!",
        "{p} sells {d} a dummy and pops it through his legs!",
    ],

    "SKILL_ROULETTE": [
        "ROULETTE! {p} spins away from {d}!",
        "{p} sends {d} the wrong way with a lovely turn!",
        "{p} dummies {d} and glides away!",
    ],

    "SKILL_STEPOVER": [
        "STEPOVER! {p} skips past {d} with a burst of pace!",
        "{p} feints inside and beats {d} on the outside!",
        "{p} bamboozles {d} with quick feet!",
    ],

    "SKILL_BACKHEEL": [
        "BACKHEEL! {p} flicks it through to a runner!",
        "{p} opens his body and flicks it on - class!",
        "{p} releases it first time with the outside of his boot!",
    ],

    "KEEPER_SWEEP": [
        "{gk} reads it early and sweeps up behind the defence!",
        "{gk} charges off his line and clears - brave goalkeeping!",
        "{gk} denies the striker one-on-one with a big save!",
        "{gk} comes out to smother the danger!",
    ],

    "FLAIR_MOVE": [
        "{p} is simply too quick for {d} there!",
        "{p} is enjoying himself - another moment of flair!",
        "{p} finds a yard nobody else saw!",
    ],

    "HALF_TIME": [
        "HALF TIME: {t} {g1} - {g2} {o}",
        "HALF-TIME! The whistle goes for the break.",
        "HALF-TIME! A chance for the managers to regroup.",
        "HALF-TIME! That's the end of the first period.",
        "HALF-TIME! The players head for the tunnel.",
        "HALF-TIME! A pause in proceedings.",
        "HALF-TIME! We break for half-time.",
        "HALF-TIME! The dressing rooms await.",
    ],

    "FLAVOR": [
        "{p} keeps the ball moving with a sharp pass.",
        "{p} shields the ball well under pressure.",
        "{p} looks up and sprays a pass to the wing.",
        "{t} are keeping possession patiently.",
        "{o} pressing high, looking to win it back.",
        "{p} with a neat backheel to keep the move alive.",
        "{p} drives forward with intent.",
        "{t} are knocking the ball around confidently.",
        "{p} holds the ball up and waits for support.",
        "{p} cuts inside onto his stronger foot.",
        "{p} finds space in the middle of the park.",
        "{p} with a clever run in behind.",
        "{t} are stroking it around at the back.",
        "{p} does well to ride a challenge.",
        "{p} launches a long ball forward.",
        "{o} are forcing the issue now.",
        "{p} tries to find a teammate with a through ball.",
        "{p} shows great touch to bring it down.",
        "{t} are building from the back.",
        "{p} turns his man and looks to drive forward.",
        "{p} clips a cross into the box.",
        "{p} - the crowd oohs as the ball flashes across.",
        "{t} controlling the tempo right now.",
        "{p} breaks forward, space opening up.",
        "{p} - brave play in the middle.",
        "{o} sitting deep, happy to defend.",
        "{p} spreads it wide to switch the play.",
        "{t} are camped in the opposition half.",
        "{p} with an audacious flick.",
        "{p} shields and turns - neat.",
        "{p} releases an early ball to the runner.",
        "{p} picks out the full-back in space.",
        "{t} looking dangerous every time they attack.",
        "{p} - the game is opening up.",
        "{p} brings it forward, linking the play.",
        "{p} - strong in the air, clears the danger.",
        "{p} intercepts and starts a counter!",
        "{p} wins the header at the back post.",
        "{o} throw-in - play resumes.",
        "{p} - patience from {t} as they probe.",
        "{p} makes a darting run into the channel.",
        "{p} - quick feet, but the move breaks down.",
        "{t} are moving the ball quickly now.",
        "{p} steps in and wins the ball back.",
        "{p} - a lovely piece of skill.",
        "{p} - he's not going to lose that easily.",
        "{p} sends a dangerous ball in.",
        "{o} clear it - the pressure is relieved.",
        "{p} - nice interplay with his teammate.",
        "{t} - a quieter spell at the moment.",
        "{p} - that's a peach of a pass.",
        "{p} - the referee has a word.",
        "{p} - direct running causes problems.",
        "{t} are growing into the game.",
        "{o} - a rare venture forward.",
        "{p} - lovely weight on that pass.",
        "{p} - strong hold-up play.",
        "{p} - the ball ricochets around the box!",
        "{t} - a real passage of pressure.",
        "{p} - a slick exchange on the edge of the box.",
        "{p} shifts it onto his right foot and looks dangerous.",
        "{p} - great feet in a tight space.",
        "{t} - the crowd are loving this.",
        "{p} - a crunching but fair tackle.",
        "{p} wins a throw-in deep in the {o} half.",
        "{p} - energy and desire from the wing-back.",
    ],

    "SETPIECE_GOAL": [
        "GOAL! {p} rises highest and heads it home for {t}!",
        "GOAL! {p} loses his marker and powers it in!",
        "GOAL! {p} gets on the end of the delivery and finishes!",
        "GOAL! A perfectly executed set piece as {p} scores for {t}!",
        "GOAL! {p} nods it in from close range!",
        "GOAL! {p} meets the {rt} and makes it count!",
        "GOAL! {p} wins the aerial duel and beats the keeper!",
        "GOAL! The delivery is superb and {p} finishes for {t}!",
        "GOAL! {p} - a classic set-piece goal!",
        "GOAL! {p} converts the chance from the {rt}!",
    ],

    # ---- own goals (v7.3) ----
    "OWN_GOAL": [
        "GOAL! {p} bundles the delivery into his own goal - {t} benefit!",
        "GOAL! Oh no - {p} deflects it past his own keeper. Own goal for {t}!",
        "GOAL! An own goal! {p} under pressure - {t} take it!",
        "GOAL! {p} can only help it in - it's an own goal for {t}!",
        "GOAL! {p} gets the final touch - against his own team. {t} score!",
    ],

    "PENALTY_GOAL": [
        "GOAL! {p} sends the keeper the wrong way!",
        "GOAL! {p} coolly slots home the penalty for {t}!",
        "GOAL! {p} makes no mistake from the spot!",
        "GOAL! {p} converts - the keeper had no chance!",
        "GOAL! {p} tucks the penalty into the corner!",
    ],

    "FK_GOAL": [
        "GOAL! {p} bends it over the wall and in!",
        "GOAL! A stunning free kick from {p}!",
        "GOAL! {p} curls it perfectly into the top corner!",
        "GOAL! {p} rifles the free kick past the wall!",
        "GOAL! {p} with a world-class free kick for {t}!",
    ],

    "HEADER_SAVE": [
        "Brilliant save! The keeper claws away {p}'s header!",
        "Save! {gk} reacts to keep out {p}'s powerful header!",
        "What a stop! {gk} denies {p} from point-blank range!",
        "Save! {p}'s header is beaten away by {gk}!",
    ],

    "HEADER_MISS": [
        "{p} heads wide!",
        "{p} can't keep the header down - it sails over!",
        "{p} gets his head to it but sends it off target.",
        "{p} - the header is straight into the side netting.",
        "{p} glances it wide of the far post.",
    ],

    "CORNER_SWING": [
        "The corner is whipped towards the near post.",
        "The delivery is sent to the far post.",
        "A flat cross swings in towards the penalty spot.",
        "The corner is drilled low into the danger zone.",
        "The ball is floated to the back post.",
        "The corner is swung in with real pace.",
        "Inswinging corner - the keeper is crowded.",
        "The corner drops into the six-yard box.",
    ],

    "FREE_KICK_SWING": [
        "The free kick is clipped into the box.",
        "The delivery hangs in the air towards the penalty area.",
        "A dangerous ball is lofted into the box.",
        "The free kick is swung towards the back post.",
        "It is curled into the mixer.",
        "The ball is dropped onto the penalty spot.",
    ],

    "FK_POTENTIAL": [
        "{p} stands over the free kick, a clear sight of goal.",
        "{p} lines up the free kick from a dangerous angle.",
        "{p} with the free kick - {gk} sets the wall.",
        "The wall lines up as {p} prepares to strike.",
    ],

    "FK_WALL": [
        "The wall blocks {p}'s effort!",
        "{p}'s free kick deflects off the wall for a corner.",
        "The ball clips the wall and loops out of play.",
        "{p} fires over the wall but off target.",
    ],

    "LOOSE_BALL": [
        "The ball breaks loose in midfield - {t} win the scramble!",
        "It's a fifty-fifty in the middle, and {t} come out on top!",
        "A loose ball there, and {t} react quickest!",
        "The second ball falls to {t}.",
        "{t} get a foot in and come away with it.",
        "It drops kindly for {t} in the middle.",
    ],

    "REBOUND": [
        "A save! But the rebound drops kindly for {t}!",
        "The keeper spills it - the rebound is there for {t}!",
        "Parried! The loose rebound falls to {t}!",
        "Beaten away, and {t} are first to the loose ball!",
        "The save rebounds out to {t}!",
        "{t} pounce on the rebound!",
    ],

    "KEEPER_HOLD": [
        "{gk} gathers it safely - {t} can breathe.",
        "A comfortable take by {gk}, who smothers the danger.",
        "{gk} holds on to it - no rebound for the attackers.",
        "{gk} is down quickly and claims the ball.",
    ],

    "SECOND_BALL": [
        "The clearance lands... {t} claim the second ball!",
        "Headed clear, but {t} are first to the second ball!",
        "The ball bounces back out - {t} pick it up!",
    ],

    "BALL_STATE_DEFLECTION": [
        "The shot takes a deflection and skids behind!",
        "Deflected behind! The keeper can only watch it go.",
        "It flicks off a defender and runs behind!",
    ],

    "MARKER_LOCKDOWN": [
        "{p} has been outstanding - {o} simply cannot escape him!",
        "{p} has {o} in his pocket - what a defensive display!",
        "{o} has barely had a sniff, such is the pressure from {p}!",
    ],

    "PROFESSIONAL_FOUL": [
        "A cynical foul by {p}! He stops the counter dead - smart, ugly defending.",
        "{p} takes one for the team, dragging back {o} before he can spring.",
        "Nothing subtle about that one! {p} breaks it up cynically.",
    ],

    "PROFESSIONAL_FOUL_BOOKING": [
        "A tactical foul from {p} - he ends the danger and knows what is coming.",
        "A cynical foul by {p} - smart, ugly defending, and the referee has seen it.",
    ],

    "TIME_WASTING": [
        "{t} are happy to keep it in the corner and run the clock down.",
        "{t} slow things right down - classic game management.",
        "{t} take their time over the restart - they want this game killed.",
        "{t} are ticking it down, moving the ball sideways and back.",
    ],

    "RUSHING": [
        "{t} are pouring forward now, chasing the game!",
        "There is a real urgency to {t}'s play now - they need this!",
        "{t} throw bodies forward - it is all or nothing now!",
    ],

    "SPRING_TRAP": [
        "{t} spring the press trap! {p} pounces on the pass!",
        "It's a trap! {p} steps in and reads it perfectly for {t}!",
        "They've been lured in - {p} snaps it up for {t}!",
    ],

    "PRESSURE_MOMENT": [
        "A big moment here - you can feel the pressure in the stadium!",
        "The tension is rising - this could be decisive!",
        "Nerves are fraying on both sides - this is a huge moment!",
    ],

    "BUS_PARKED": [
        "{t} park the bus - everyone behind the ball now.",
        "{t} drop deep and shut up shop, protecting their lead.",
        "{t} have every outfield player behind the ball - siege mode!",
    ],

    "GAMBLE": [
        "{t} throw caution to the wind - everyone forward!",
        "{t} are gambling now, leaving gaps at the back!",
        "It's all-out attack from {t} - they have nothing to lose!",
    ],

    "SETTLE": [
        "{t} are happy to settle for a point here - no need to chase it.",
        "{t} slow it right down - a draw weighs on neither side.",
        "{t} keep it tight and calm - no need to force anything now.",
    ],

    # ---- momentum waves (v6.8) ----
    "MOMENTUM_SHIFT": [
        "{t} are growing into the game.",
        "You can sense it - {t} are on top now.",
        "The momentum is shifting - {t} suddenly look dangerous.",
        "{t} are starting to dictate proceedings.",
        "There's a growing confidence about {t} now.",
        "{t} are getting a foothold in this game.",
    ],

    "MOMENTUM_WAVE_START": [
        "{t} are in full flow now - wave after wave of attack!",
        "Momentum has swung decisively - {t} are all over {o}!",
        "Here they come again! {t} smell blood!",
        "{t} are piling on the pressure - {o} are hanging on!",
        "{t} are rampant! {o} can't get the ball back!",
        "A wave of pressure from {t} - {o} are pinned back!",
        "{t} have their tails up - this could get ugly for {o}!",
    ],

    "MOMENTUM_WAVE_ACTIVE": [
        "Still {t}! They won't let {o} breathe!",
        "{t} keep coming forward - this is relentless!",
        "{o} are struggling to get out of their own half.",
        "{t} are swarming - the pressure is suffocating!",
        "{t} are throwing bodies forward again.",
        "{o} just need to get to half-time at this rate.",
    ],

    "MOMENTUM_WAVE_END": [
        "{t}'s wave of pressure finally breaks.",
        "The storm passes - {o} can take a breath.",
        "That spell of pressure from {t} fades away.",
        "{t} lose a little of their edge there.",
        "The onslaught ends - {o} regain a foothold.",
    ],

    "SUSTAINED": [
        "{t} are camped in {o}'s half!",
        "{t} are enjoying a real spell of pressure.",
        "{o} can't get a foothold - {t} are on top.",
        "It's one-way traffic at the moment - all {t}.",
        "{t} are knocking on the door again and again.",
    ],

    # ---- game-state drama (v7.1) ----
    "COMEBACK": [
        "HUGE moment! {t} refuse to lie down - they are right back in this!",
        "{t} have pulled themselves back into it - the game has turned!",
        "{t} dig deep - you can see the belief flooding back!",
        "What a response from {t}! {o} suddenly look rattled!",
        "The comeback is on! {t} suddenly have their tails up!",
    ],

    "AGAINST_RUN": [
        "Against the run of play! {t} have struck on the counter - {o} are stunned!",
        "Unbelievable! {t} were under the cosh but they've scored out of nothing!",
        "{t} snatch a goal completely against the run of the play!",
        "The sucker punch! {t} punish {o} for not taking their chances!",
        "Momentum means nothing now - {t} have struck against the tide!",
    ],

    "DESPERATION": [
        "{t} are throwing everything forward now - nothing to lose!",
        "{t} have gone for broke - bodies piling forward!",
        "{t} are chasing this game with everything they've got!",
        "There's real desperation about {t}'s play - and danger too!",
        "{t} gamble on numbers ahead - it's all or nothing!",
    ],

    "GAME_MANAGEMENT": [
        "{t} are managing this game expertly now, killing the tempo.",
        "{t} slow it right down - every second counts for the leaders.",
        "Game management from {t} - they're taking the sting out of this.",
        "{t} keep it tight, shielding their lead with real maturity.",
        "{t} aren't forcing anything - the lead is all that matters now.",
    ],

    "GREAT_SAVE": [
        "WHAT A SAVE by {gk}! That is world-class!",
        "{gk} somehow keeps it out - unbelievable reflexes!",
        "An absolutely stunning stop from {gk}!",
        "{gk} with a magnificent save to keep {t} in this!",
        "Sensational goalkeeping from {gk} - point blank!",
    ],

    # ---- full-play narration (v6.8) ----
    "PLAY_START": [
        "{t} build from the back, probing for a way through.",
        "{t} keep possession and work it patiently.",
        "{t} recycle the ball, waiting for the gap to open.",
        "{t} are knocking the ball around with real purpose.",
        "There's an urgency about {t}'s play now.",
        "{t} look to stretch {o} from deep.",
        "{t} settle into a passing rhythm.",
    ],

    "PLAY_START_FINAL": [
        "{t} work the ball into the final third - a chance is brewing.",
        "{t} are circling the box now, {o} camped deep.",
        "The ball is worked to the edge of the box as {t} turn the screw.",
        "{t} have {o} pinned inside their own area.",
        "{t} pick away at the edges of {o}'s box.",
    ],

    "PLAY_COUNTER": [
        "A lightning break from {t}!",
        "{t} pour forward on the counter!",
        "{t} are away - {o} scrambling back!",
        "The counter is on! {t} have numbers ahead!",
        "{t} break at speed, catching {o} out of position!",
    ],

    "PLAY_TRANSITION": [
        "{t} spring forward immediately - {o} are out of shape.",
        "Transition! {t} attack before {o} can reset.",
        "{t} win it and go again instantly.",
        "{t} pounce on the loose ball and break.",
    ],

    "BUILDUP": [
        "{p} slides it into {q} - {t} knocking it around nicely.",
        "{p} threads a pass out to {q}.",
        "{p} and {q} combine well to work it upfield.",
        "Neat interplay - {p} to {q} - {t} building.",
        "{p} clips it forward, {q} making the run.",
        "{p} holds it up and finds {q}.",
        "{p} works it short to {q}, keeping the move alive.",
    ],

    "PLAY_END": [
        "{t} work it upfield but {o} snuff out the danger.",
        "The move breaks down - {o} win it back.",
        "{t} keep pushing but the final ball eludes them.",
        "{o} hold firm and clear the danger.",
        "Promising move from {t}, but it comes to nothing.",
        "{t} overhit it and the attack fizzles out.",
        "{o} read it well and cut out the danger.",
    ],

    # ---- injuries (v7.0) ----
    "INJURY_SERIOUS": [
        "{p} goes down - that looks bad for {t}.",
        "It's a serious injury for {p}. The physio is straight on.",
        "{p} is in real pain - {t} will be worried.",
        "That's a nasty one - {p} may not continue.",
        "{p} is stretchered-adjacent... the medical team are with him.",
    ],

    "INJURY_MINOR": [
        "{p} is down after that challenge...",
        "{p} took a heavy knock there.",
        "{p} is struggling but signals to continue.",
        "A real crunch on {p} - he's shaken but staying on.",
        "{p} limps on - brave, but clearly feeling it.",
    ],

    "INJURY_RECOVER": [
        "{p} seems to have shaken off that knock.",
        "{p} is moving freely again.",
        "Good news for {t} - {p} is running it off.",
    ],

    "INJURY_PLAY_ON": [
        "{p} can't continue and there are no subs left - {t} play on with him clearly hampered!",
        "{p} stays on but he's laboring badly.",
    ],
    # v11.5: the bench can be empty of an outfield replacement while changes
    # remain.  Do not tell the reader that every sub has been used.
    "INJURY_NO_COVER": [
        "{p} needs to come off, but {t} have no fit replacement - he battles on.",
        "{p} is limping; {t} have no like-for-like option, so he stays on.",
        "No cover for {t} - {p} has to grit his teeth and carry on.",
    ],

    # ---- stoppage time (v7.0) ----
    "STOPPAGE": [
        "The fourth official signals {x} minutes of added time.",
        "+{x} minutes to be played.",
        "The board goes up: {x} minutes of stoppage time.",
        "{x} added minutes - the drama isn't done yet.",
    ],

    # ---- VAR / offside (v7.0) ----
    "VAR_CHECK": [
        "VAR check - looking for a possible offside...",
        "The referee is checking with VAR...",
        "VAR reviewing that - it may not count...",
        "A check for offside in the build-up...",
    ],

    "VAR_GOAL": [
        "VAR confirms - the goal stands!",
        "After the review... it's a goal! The referee points to the centre circle.",
        "No clear error - the goal is given!",
    ],

    "GOAL_DISALLOWED": [
        "GOAL DISALLOWED! The flag is up - offside!",
        "It won't count! VAR says no goal!",
        "The goal is chalked off - offside in the build-up!",
        "Harsh - but it's offside. No goal.",
    ],

    # v10.4: a goal disallowed by VAR was still SCORED on the pitch - the
    # broadcast announces it first, then the review cuts it down. Previously
    # the overturn branch returned before the goal line, so a phantom goal read
    # "VAR reviewing that... no goal" with nothing to review.
    # v12.4: this pool is used for a goal that is then chalked off, and it can
    # happen at any scoreline.  Two lines said the side took the lead ("puts
    # {t} ahead", "fires {t} into the lead"), which is false when the scorer's
    # side already led - Argentina 4-1 France, 18': 1-0 up, "fires Argentina
    # into the lead".  Keep the lines score-neutral, and give every one the
    # GOAL! tag like the other goal pools.
    "GOAL_PHANTOM": [
        "GOAL! {p} scores for {t}! ... wait - the flag is up!",
        "GOAL! {p} finds the net for {t}! ... but it may not count!",
        "GOAL! {p}! ... hold on, the linesman is flagging!",
        "GOAL! {p} scores for {t}! But VAR is checking...",
    ],

    # ---- offside in open play (v7.3) ----
    "OFFSIDE": [
        "Offside! {p} was caught in behind the defensive line.",
        "The flag goes up - {p} judged offside.",
        "Offside! The assistant raises the flag against {p}.",
        "Play is pulled back - {p} had strayed offside.",
        "Offside! {p} timed his run too early.",
        "The linesman flags - {p} was beyond the last defender.",
        "Offside! A good idea from {t}, but {p} was off when the pass came.",
    ],

    # ---- weather & venue (v7.0) ----
    "WEATHER_CLEAR": [
        "A beautiful clear evening - perfect conditions for football.",
        "Clear skies overhead - ideal playing conditions.",
    ],

    "WEATHER_RAIN": [
        "Rain is lashing down - this is going to be scrappy.",
        "Heavy rain has made the surface greasy and treacherous.",
        "It's pouring - expect slips, spills and scrappy football.",
    ],

    "WEATHER_WIND": [
        "The wind is howling - long balls will be a lottery.",
        "Strong gusts are swirling around the stadium.",
    ],

    "WEATHER_HEAT": [
        "The heat is intense - legs will tire fast in this.",
        "Scorching temperatures - the players are already struggling.",
    ],

    "WEATHER_SNOW": [
        "Snow is falling - this will be a battle in the conditions.",
        "Freezing temperatures and snow - a real winter's afternoon.",
    ],

    "WEATHER_NOTE": [
        "The conditions are making this a real leveller.",
        "The pitch is cutting up badly in these conditions.",
        "Players are really labouring in this weather now.",
    ],

    "NEUTRAL_VENUE": [
        "A neutral venue - neither set of fans dominate.",
        "This one is played on foreign soil - no home advantage for either side.",
    ],

    "DERBY": [
        "This is a derby! The atmosphere is electric - and dangerous.",
        "Local pride on the line - this one will be ferocious.",
        "The tackles are flying in - you can feel the derby intensity.",
    ],

    # ---- occasions load the stage (v8.1) ----
    "OCCASION_FINAL": [
        "This is the final! Ninety minutes from immortality - the pressure is immense.",
        "A showpiece final with the world watching - no room for error.",
    ],
    "OCCASION_SHOWPIECE": [
        "A showpiece occasion - the big-name crowd expects a performance.",
        "Rarely have the stakes been this visible - a true showpiece tie.",
    ],
    "OCCASION_HIGH_STAKES": [
        "High stakes! Every pass carries weight in this one.",
        "The tension is bubbling - high-stakes football in front of a full house.",
    ],
    "OCCASION_GRUDGE": [
        "There's history here - a real grudge match between these two.",
        "Bad blood simmering on the pitch - a grudge match in every sense.",
    ],
    "OCCASION_MISMATCH": [
        "On paper this is a mismatch - but football doesn't read the script.",
        "The scale of the task is clear - a David vs Goliath encounter on paper.",
    ],
    "OCCASION_DEAD_RUBBER": [
        "A dead rubber - pride and reputations are the only prizes now.",
        "Nothing riding on this one - both sides can play with freedom.",
    ],

    # ---- counter-press / gegenpress (v7.0) ----
    "GEGENPRESS": [
        "{t} swarm the ball immediately - they want it back NOW!",
        "{t} press high to recover - gegenpressing!",
        "{t} hunt in packs the instant they lose it!",
        "{t} press furiously to win it back in the final third!",
        "{t} are all over the ball in the blink of an eye!",
    ],

    "PRESS_BROKEN": [
        "{t} play through the press with composure - the trap is sprung!",
        "{t} beat the first wave of pressure and break into space!",
        "{t} keep their heads and pass it out of trouble!",
        "{t} escape the press! The tackled side is now through.",
    ],
}


# --------------------------------------------------------------------
# v11.0: commentary extension pack.
#
# Merged into the pools above at import time. Kept in one block so the new
# lines are easy to audit and easy to extend again. Every line uses only the
# placeholders its pool already receives, so no line can ever print a raw
# "{o}" or "{gk}" in a match.
# --------------------------------------------------------------------
_COMMENTARY_EXTRA = {
    "GOAL": [
        "GOAL! {p} buries it - {t} lead the celebrations!",
        "GOAL! It's in - {p} finds the corner and the net bulges!",
        "GOAL! {p} makes no mistake from there!",
        "GOAL! {p} smashes it home for {t}!",
        "GOAL! Clinical from {p} - {t} have their reward!",
        "GOAL! {p} keeps his cool and slots it away!",
        "GOAL! That is a striker's finish from {p}!",
        "GOAL! {p} arrives at the perfect moment and finishes!",
        "GOAL! Bedlam in the stands - {p} has scored for {t}!",
        "GOAL! {p} side-foots it past the keeper - {t} have the lead!",
        "GOAL! No doubt about that one - {p} buries it for {t}!",
        "GOAL! {p} takes one touch, then rifles it in!",
    ],
    "GOAL_HDR": [
        "GOAL! {p} rises highest and powers the header home!",
        "GOAL! Towering header from {p} - the keeper had no chance!",
        "GOAL! {p} gets above his marker and nods it in!",
        "GOAL! What a leap from {p} - header, goal!",
        "GOAL! {p} glances it into the far corner with his head!",
        "GOAL! Back-post header, and {p} makes it count!",
    ],
    "GOAL_ARREARS": [
        "GOAL! {p} pulls one back for {t} - game on!",
        "GOAL! {t} have a lifeline - {p} finishes calmly!",
        "GOAL! {p} halves the deficit for {t}!",
        "GOAL! That is exactly what {t} needed - {p} scores!",
        "GOAL! {p} refuses to give up and {t} are back in it!",
        "GOAL! Out of nothing, {p} drags {t} back into the contest!",
    ],
    "GOAL_EQUALIZER": [
        "GOAL! {p} levels it for {t} - what a moment!",
        "GOAL! Back on terms - {p} makes it all square for {t}!",
        "GOAL! {p} equalises - the whole ground feels it!",
        "GOAL! {t} are level, and it is {p} who finds the answer!",
    ],
    "SAVE": [
        "SAVE! {gk} gets a strong hand to it!",
        "{gk} is equal to it - fine stop!",
        "Denied! {gk} blocks {p}'s effort!",
        "{gk} spreads himself and keeps it out!",
        "Brilliant reflexes from {gk} to deny {p}!",
        "{gk} pushes it away - the flag stays down, no goal!",
        "{gk} reads {p}'s shot all the way and holds it!",
        "{p} is denied by a wall called {gk}!",
        "Point-blank stop from {gk}! How did he keep that out?",
        "{gk} throws himself across goal and turns it behind!",
        "{gk} claims it at the second attempt - brave keeping!",
        "{p} thinks he has scored - {gk} says no!",
        "A strong wrist from {gk} keeps {p}'s shot out!",
        "{gk} stands strong, and the chance is gone!",
        "{p} tries to place it - {gk} is there again!",
    ],
    "SHOT_MISS": [
        "{p} drags it wide of the far post!",
        "{p} leans back and sends it over the bar!",
        "That is a wild effort from {p} - well off target!",
        "{p} snatches at it and the ball flies wide!",
        "{p} has a go from range - no trouble for the keeper!",
        "Wasteful from {p} - the ball sails high and wide!",
        "{p} shoots early and drags it into the side netting!",
        "The angle was always against {p} - wide!",
        "{p} tries the spectacular and gets it all wrong!",
        "{p} can only scuff it wide from a good position!",
        "It skips off the turf and {p} sends it past the post!",
        "{p} hits it first time - but not the target!",
        "{p} goes for power and loses all accuracy!",
        "That one is heading for the car park - {p} overhits it!",
        "{p} is crowded out and the shot dribbles wide!",
        "A half chance at best, and {p} puts it wide!",
        "{p} slices it horribly - the keeper just watches it go!",
        "No composure from {p}, and the ball is off target!",
    ],
    "NEAR_MISS": [
        "{p} is inches away! The ball skims past the post!",
        "So close from {p} - the keeper was beaten!",
        "{p} turns and shoots - fractionally wide!",
        "That deserved a goal! {p} cannot believe it!",
        "{p} curls one for the far corner and misses by a whisker!",
        "A coat of paint away from a goal for {p}!",
        "{p} has the keeper stranded - but not the target!",
    ],
    "POST": [
        "Off the upright! {p} is a fraction away!",
        "The post saves the keeper - {p} cannot believe it!",
        "Rattles the frame! {p} was millimetres from a goal!",
        "{p} hits the post! The sound tells the story!",
        "Off the frame of the goal! {p} is cursed today!",
        "It strikes the woodwork and bounces clear - agonising for {p}!",
    ],
    "HEADER_MISS": [
        "{p} heads it over the bar!",
        "Good delivery, but {p} cannot keep the header down!",
        "{p} gets there first - and heads it wide!",
        "{p} climbs well but the header flies off target!",
    ],
    "HEADER_SAVE": [
        "{p} heads it goalwards - {gk} reacts superbly!",
        "Great header from {p}, even better save from {gk}!",
        "{gk} claws {p}'s header away!",
        "{p} meets it well, but {gk} is equal to it!",
    ],
    "FOUL": [
        "{p} catches his man late - the whistle goes!",
        "{p} is the offender - the whistle goes!",
        "{p} brings him down with a clumsy challenge!",
        "That is a foul by {p}, no arguments!",
        "{p} goes through the back of him - the referee has seen it!",
        "{p} mistimes the tackle - the whistle goes!",
        "The referee spots a shirt pull from {p}!",
        "{p} leaves a leg in, and the whistle blows!",
        "Cheap foul from {p} in a dangerous area!",
        "{p} blocks the run illegally - the whistle goes!",
        "{p} is late again - the whistle goes!",
        "A trip by {p} stops the move dead!",
    ],
    # v12.4: a foul in the box is a penalty, not a free kick. The generic FOUL
    # pool holds free-kick lines, so 8 of 101 penalties in 300 matches came
    # straight after "...concedes the free kick!". Box fouls draw from this
    # pool instead: one draw either way, so the match stream cannot move.
    "BOX_FOUL": [
        "That is a foul by {p} inside the area!",
        "{p} clatters into his man in the box!",
        "{p} brings him down inside the area!",
        "A clumsy challenge from {p} in the box!",
        "{p} is late in the area - the whistle goes!",
        "{p} catches his man in the penalty area!",
        "The referee spots a push from {p} in the box!",
        "{p} trips his man inside the area!",
        "{p} goes through the back of him in the box!",
        "{p} blocks the run inside the area!",
        "{p} mistimes the tackle in the box!",
        "{p} pulls him back inside the area!",
        "{p} leaves a leg in inside the box!",
        "{p} shoves his man over in the area!",
    ],
    "YELLOW": [
        "YELLOW CARD! {p} goes into the book for that challenge!",
        "{p} is cautioned - he will have to be careful now!",
        "Into the book goes {p}! Taking one for the team is costly!",
        "The referee shows {p} the yellow card!",
        "{p} goes into the book for that one!",
        "Booked! {p} cannot argue with that one!",
        "That is a clear yellow for {p} - he knows it too!",
        "Caution for {p}, and the crowd lets the referee know!",
        "{p} picks up a card and a warning from the captain!",
        "Yellow for {p} - the referee had his card out early!",
    ],
    "CORNER": [
        "Corner kick for {t} - a chance to load the box!",
        "{t} win a corner, and the big men come forward!",
        "Another corner for {t}, worked short this time!",
        "Here comes the delivery - everyone is watching the near post!",
        "The ball goes behind for a corner off {p}!",
        "{t} have a corner - the keeper is coming for it!",
        "Corner to {t}. This is where set-piece drills pay off!",
        "The crowd rises as {t} win another corner!",
    ],
    "OFFSIDE": [
        "The flag is up - {p} strayed offside!",
        "Offside against {p}, and {t} lose the moment!",
        "{p} went too early - the assistant referee spotted it!",
        "Offside! {p} was half a yard ahead of the line!",
        "The flag goes up on {p} - {t} will have to wait!",
    ],
    "GREAT_SAVE": [
        "What a save by {gk}! That is a match-defining stop!",
        "{gk} produces a wonder save to keep {t} out!",
        "Incredible from {gk} - that was heading for the top corner!",
        "{gk} flies across and somehow gets a glove to it!",
        "A huge save from {gk} at a huge moment!",
    ],
    "CORNER_SWING": [
        "The corner is swung in with pace!",
        "It is whipped towards the back post!",
        "The delivery is deep and dangerous!",
        "In it comes, right under the crossbar!",
    ],
    "SUB": [
        "Fresh legs for {t} - {p} comes on!",
        "{t} make their change, and {p} is the man!",
        "{p} is stripped and ready - here comes the substitution!",
        "A tactical switch from {t}, with {p} entering the fray!",
        "The bench is used - {p} gets the call!",
        "{p} jogs on to a warm ovation from the {t} fans!",
    ],
    "HATTRICK": [
        "HAT-TRICK for {p}! A match ball and a day to remember for {t}!",
        "That is three for {p} - a hat-trick for {t}!",
        "{p} completes his hat-trick! What a performance!",
        "Three goals, one man - {p} has torn this game apart for {t}!",
        "{p} goes home with the match ball - a hat-trick for {t}!",
    ],
    "FLAVOR": [
        "The noise inside the ground is rising again.",
        "Both benches are on their feet now.",
        "You can feel the tension in every challenge.",
        "The tempo has dropped a notch - both sides are pacing this.",
        "{t} are squeezing the space in midfield now.",
        "{o} look a little rattled by the last few minutes.",
        "The ball is spending a lot of time in the air.",
        "A scrappy spell - neither side can keep the ball.",
        "The crowd senses something is about to happen.",
        "{t} are working the ball from side to side, probing.",
        "It is a proper contest now - no quarter given.",
        "The referee is letting a few challenges go.",
        "{p} is dropping deeper to get on the ball.",
        "Fatigue is starting to show in the pressing.",
    ],
}

for _cat_name, _extra_lines in _COMMENTARY_EXTRA.items():
    _COMMENTARY.setdefault(_cat_name, []).extend(_extra_lines)

# v11.2: the short pools were the ones that echoed. Weather, occasion, skill
# moves and second-ball lines had two or three options each, so the same
# sentence came back every match. Add breadth where the repeat was worst.
# Every line uses only the placeholders its own pool already receives.
_COMMENTARY_EXTRA_V112 = {
    "WEATHER_CLEAR": [
        "Not a cloud in the sky - a night made for football.",
        "Perfect conditions: dry surface, no wind, great visibility.",
        "A calm, clear evening - nothing for either side to blame.",
        "The pitch looks immaculate under the lights.",
    ],
    "WEATHER_RAIN": [
        "The ball is skidding off the wet turf - tough for the defenders.",
        "Rain is coming down steadily and the surface is holding water.",
        "A wet ball, a slick pitch - the keeper will not enjoy this.",
        "The groundstaff did their best, but the rain has won.",
    ],
    "WEATHER_WIND": [
        "That wind is playing havoc with the high balls.",
        "Corners are a real problem in this gusty weather.",
        "The flags are snapping - the wind is across the pitch.",
        "Keeper and defenders are misjudging the flight in this wind.",
    ],
    "WEATHER_HEAT": [
        "It is baking out there - both benches are calling for water.",
        "The heat is draining the tempo out of this game.",
        "Players are taking every chance to stop and catch a breath.",
        "Humid and hot - cramp is going to be a factor.",
    ],
    "WEATHER_SNOW": [
        "Snow is settling on the lines - the ball is hard to see.",
        "The orange ball is out - proper winter football.",
        "Frozen pitch, falling snow - this is a test of character.",
    ],
    "WEATHER_NOTE": [
        "The conditions are doing half the defending out there.",
        "Neither side has come to terms with this weather yet.",
        "Every touch is a gamble in these conditions.",
        "The weather is the great equaliser tonight.",
    ],
    "OCCASION_FINAL": [
        "A final. Ninety minutes from a place in history.",
        "The biggest game these players will ever play.",
        "Nerves, noise and one trophy - this is what it is all for.",
    ],
    "OCCASION_SHOWPIECE": [
        "A glamour tie - the neutrals have turned up for this one.",
        "Two big names, one big stage, a real showpiece.",
        "This is the tie the whole tournament wanted.",
    ],
    "OCCASION_HIGH_STAKES": [
        "Everything is on the line here.",
        "One mistake could decide a whole campaign.",
        "You can feel the weight of the occasion in every challenge.",
    ],
    "OCCASION_GRUDGE": [
        "Old scores to settle - neither side is hiding it.",
        "The handshakes were short and the tackles will be long.",
        "There is needle in this one, right from the whistle.",
    ],
    "OCCASION_MISMATCH": [
        "The bookmakers have this one-sided - the pitch may disagree.",
        "One side is expected to win comfortably. Football rarely obliges.",
        "A big gap on paper - a small one once the game starts.",
    ],
    "OCCASION_DEAD_RUBBER": [
        "Nothing but pride at stake - and pride is enough for some.",
        "A free hit for both sides tonight.",
        "No qualification at stake, but plenty of reputations.",
    ],
    "NEUTRAL_VENUE": [
        "A neutral ground, split down the middle in the stands.",
        "No home crowd to lean on here.",
        "A neutral setting - this one is decided purely on the pitch.",
    ],
    "SKILL_NUTMEG": [
        "NUTMEG! {p} puts it straight through {d}!",
        "Through the legs! {d} will not want to see that again.",
        "{p} nutmegs {d} and the crowd roars its approval!",
        "Cheeky from {p} - {d} is left standing!",
    ],
    "SKILL_ROULETTE": [
        "A full roulette turn from {p} - {d} had no answer!",
        "{p} spins on the spot and leaves {d} behind!",
        "Beautiful footwork - {p} turns out of trouble!",
        "{p} rolls his foot over the ball and glides past {d}!",
    ],
    "SKILL_STEPOVER": [
        "Quick feet from {p} - {d} buys the stepover!",
        "Two stepovers and {p} is gone!",
        "{p} shifts it and burns {d} for pace!",
        "A shimmy, a burst, and {p} has the yard he wanted!",
    ],
    "SKILL_BACKHEEL": [
        "A backheel from {p} - the crowd loved that!",
        "{p} flicks it behind his standing leg - outrageous!",
        "No look, no problem - {p} backheels it into space!",
        "{p} with the audacious flick, and it comes off!",
    ],
    "FLAIR_MOVE": [
        "{p} is playing with real confidence now.",
        "Another clever touch from {p} - {d} is chasing shadows.",
        "{p} finds space where there should be none.",
        "The crowd rises every time {p} gets the ball.",
    ],
    "SECOND_BALL": [
        "Cleared only as far as the edge of the box - {t} recycle it!",
        "The header drops and {t} are first to it again.",
        "It comes back off the defender and {t} keep the pressure on.",
        "Second ball won by {t} - the attack continues.",
    ],
    "BALL_STATE_DEFLECTION": [
        "Big deflection - the ball loops up and behind!",
        "It takes a touch off a defender and goes behind!",
        "That came off a shin and spun behind!",
        "A wicked deflection takes it past the keeper and behind!",
    ],
    "MARKER_LOCKDOWN": [
        "{o} has had no change out of {p} all game.",
        "{p} is glued to {o} - not a yard of space.",
        "Man-marking at its most stubborn from {p}.",
    ],
    "PROFESSIONAL_FOUL": [
        "{p} hauls {o} down - a free kick and a talking-to.",
        "Textbook tactical foul from {p} - the referee has seen it.",
        "{p} stops the break with his hands, not his feet.",
        "Ugly, necessary, and {p} knows exactly what he is doing.",
    ],
    "RUSHING": [
        "{t} have thrown the shape out of the window now.",
        "Bodies forward for {t} - the full-backs are playing as wingers.",
        "{t} are going direct and going early - no time to build.",
        "{t} pile into the box - it is kitchen-sink stuff.",
    ],
    "SUSTAINED": [
        "Wave after wave from {t} - {o} are hanging on.",
        "{o} cannot get out of their own half.",
        "{t} have complete control of this passage of play.",
        "The ball has barely left {o}'s defensive third.",
    ],
    "COMEBACK": [
        "{t} have dragged themselves back into this - game on!",
        "From nowhere, {t} are level and {o} look shaken.",
        "The momentum has swung completely - {t} believe again.",
        "{o} were cruising. They are not cruising now.",
    ],
    "GAME_MANAGEMENT": [
        "{t} keep the ball in the corners and take the sting out of it.",
        "Every {t} throw-in is taking twenty seconds now.",
        "{t} are in no rush - and why would they be?",
        "The leaders have shut this game down completely.",
    ],
    "DESPERATION": [
        "{t} have everyone in the box except the keeper.",
        "It is frantic from {t} now - quality has given way to urgency.",
        "{t} are launching it long and hoping.",
        "The shape has gone - {t} are chasing the game on instinct.",
    ],
    "GEGENPRESS": [
        "{t} counter-press instantly - {o} have no time on the ball.",
        "Three {t} players converge on the ball the moment it is lost.",
        "{t} win it back inside two seconds - relentless.",
        "The press is suffocating {o} now.",
    ],
    "GOAL_FIRST": [
        "GOAL! {p} with the opening goal!",
        "GOAL! The deadlock is broken by {p}!",
        "GOAL! {p} strikes first for {t}!",
        "GOAL! {p} gets the goal his side needed!",
    ],
    "GOAL_EXT": [
        "GOAL! {p} makes it two for {t}!",
        "GOAL! {p} adds another - {t} are pulling away!",
        "GOAL! {p} puts real daylight between the sides!",
    ],
    "STOPPAGE": [
        "The board is up - {x} minutes more.",
        "We will have {x} minutes of added time.",
        "{x} minutes added - there is still time for drama.",
    ],
    "PRESS_BROKEN": [
        "{t} pass their way out of the trap beautifully.",
        "One touch, two touches - {t} are through the press.",
        "The press is beaten and {t} have space ahead.",
    ],
    "SPRING_TRAP": [
        "{p} reads it and steps in for {t} - the trap worked!",
        "Intercepted by {p}! {t} set that up perfectly.",
        "{p} was waiting for that pass all along.",
    ],
    "PRESSURE_MOMENT": [
        "You can hear the nerves in the crowd now.",
        "This is the part of the game where heroes are made.",
        "Both benches are up. Both sets of players look tight.",
    ],
    "INJURY_PLAY_ON": [
        "{p} is limping but {t} have used every change.",
        "No substitution left - {p} has to grit his teeth and carry on.",
        "{p} waves the physio away. He knows his side needs him.",
    ],
    "KEEPER_HOLD": [
        "{gk} reads it early and collects with ease.",
        "Safe hands from {gk} - no second chance there.",
        "{gk} smothers it at the second attempt.",
    ],
    "PLAY_TRANSITION": [
        "{t} turn defence into attack in two passes.",
        "Quick switch! {o} have not recovered their shape.",
        "{t} break at speed while {o} are still turning.",
        "Space opens up for {t} in transition.",
    ],
    "BUILDUP": [
        "{p} switches the play to {q} - patient stuff from {t}.",
        "{p} drops deep and takes it off the centre-backs.",
        "{t} work it patiently, waiting for a gap.",
        "{p} carries it forward and finds {q} wide.",
        "Good weight on that pass from {p} - {q} does not break stride.",
    ],
    "OFFSIDE": [
        "Offside! {p} was a fraction early and the flag is up.",
        "The assistant's flag catches {p} - the move dies.",
        "Offside against {p}, and {t} have to come again.",
        "{p} mistimed the run and the flag punishes him.",
        "Whistle and flag - {p} was beyond the line.",
        "Offside! A tight one, but the assistant was certain.",
    ],
    "POST": [
        "THE POST! {p} is denied by inches!",
        "Off the inside of the post and away - how has that stayed out?",
        "{p} beats the keeper and the woodwork saves him.",
        "Crossbar! The whole stadium heard that one.",
        "{p} strikes the base of the post - agony!",
        "The frame comes to the rescue again - {p} cannot believe it.",
    ],
    "NEAR_MISS": [
        "Just wide! {p} had the keeper beaten.",
        "{p} takes it early and it flashes past the far post.",
        "A whisker away from the top corner from {p}!",
        "{p} will be thinking about that one tonight.",
        "The ball skims off the turf and inches wide of the post.",
        "So nearly the opener - {p} drags it just past the upright.",
    ],
    "GREAT_SAVE": [
        "{gk} throws up a hand and keeps it out - what reflexes!",
        "Fingertips from {gk}! That was going in.",
        "{gk} stands tall and blocks it with his chest!",
        "A full-stretch dive from {gk} and the ball is turned away!",
        "{gk} gets a strong hand to it - brilliant goalkeeping.",
        "Denied by {gk}! He had no right to reach that.",
        "{gk} beats it away and {t} survive.",
        "That is as good a save as you will see this season from {gk}.",
    ],
    "FK_WALL": [
        "The wall holds firm - {p} is frustrated.",
        "Straight into the wall from {p}.",
        "The wall does its job and the danger is cleared.",
    ],
    "HATTRICK": [
        "Three for {p}! Match ball secured!",
        "{p} has his hat-trick, and the ground is on its feet.",
        "A treble for {p} - a night he will never forget.",
    ],
    "PENALTY_SAVE": [
        "SAVED! {gk} guesses right and keeps the penalty out!",
        "{gk} stands up and beats the spot kick away!",
        "A huge penalty save from {gk}!",
    ],
    "PENALTY_MISS": [
        "Wide! {p} sends the penalty past the post!",
        "Over the bar! {p} will not want to see that again.",
        "{p} misses from twelve yards - the chance is gone!",
    ],
    "PENALTY_GOAL": [
        "GOAL! Buried - {p} sends the keeper the wrong way.",
        "GOAL! {p} keeps his nerve from the spot!",
        "GOAL! No mistake from {p} - low and hard into the corner.",
    ],
    "TEAM_TALK_SMASHING": [
        "{t} come out for the second half with the game in hand.",
        "{t} have the cushion - now they want the statement.",
    ],
    "TEAM_TALK_CHASING": [
        "{t} have to find something in the next forty-five.",
        "{t} need a response, and they need it now.",
    ],
    "TEAM_TALK_AHEAD": [
        "{t} lead at the break - the plan is working.",
        "{t} go in ahead and will look to protect it.",
    ],
    "TEAM_TALK_LEVEL": [
        "All square at the break - this one is wide open.",
        "Level at half-time, and everything still to play for.",
    ],
    "TEAM_TALK_DESPERATE": [
        "{t} need a miracle now, and they know it.",
        "{t} have nothing to lose - and that can be dangerous.",
    ],
}

for _cat_name, _extra_lines in _COMMENTARY_EXTRA_V112.items():
    _COMMENTARY.setdefault(_cat_name, []).extend(_extra_lines)

# v12.4: a shot that is deflected wide and goes behind for a corner must not
# read as a clean miss wide or over. The line is chosen from this list without
# an RNG draw, so the match stream stays identical.
_DEFLECTED_MISS = (
    "SHOT! {p} takes a deflection and the ball skips wide!",
    "SHOT! A deflection off the defender sends {p}'s effort wide!",
    "SHOT! {p}'s strike clips a defender and loops wide!",
    "SHOT! {p} sees his shot deflected - the ball skips wide!",
    "SHOT! Deflected! {p}'s effort flashes wide off a defender!",
    "SHOT! {p} strikes it and a deflection sends it wide!",
    "SHOT! A touch off the defender takes {p}'s shot wide!",
    "SHOT! {p} tries his luck - deflected wide!",
)


class _SafeFormat(dict):
    """Format helper that never raises on a missing key."""
    def __missing__(self, key):
        return "{" + key + "}"


# v10.7: narration anti-repetition.  The old guard only remembered the
# previous line of the *same* category, so a fixture could read "Argentina
# build from the back..." at 19', 35' and twice at 45' - the line came back
# as soon as one other category spoke in between, and two categories that
# share a sentence could echo each other.  We now keep the last N template
# strings used in *any* category and draw only from the ones outside that
# window.  The draw count is untouched (exactly one random() for a
# multi-line pool, none for a one-line pool, as before), so the match RNG
# stream - and therefore every scoreline, shot and xG - is identical.
_COMMENTARY_WINDOW = 30


def _pick(cat, **kw):
    """Pick and format a random commentary line from a pool.

    ``cat`` may be a category name or a tuple/list of category names that are
    merged into one pool (used by the context-aware goal narration).
    """
    if isinstance(cat, (list, tuple)):
        pool = [l for c in cat for l in (_COMMENTARY.get(c) or [])]
        key = tuple(cat)
    else:
        pool = _COMMENTARY.get(cat)
        key = cat
    if not pool:
        return ""
    if len(pool) > 1:
        # The draw itself is unchanged from the old code (same call shape,
        # same number of RNG steps) so the match stream cannot move.
        last = getattr(_pick, "_last", {})
        prev = last.get(key)
        choice = random.choice([l for l in pool if l != prev]) if prev in pool else random.choice(pool)
        last[key] = choice
        _pick._last = last
        line = choice
    else:
        line = pool[0]
    # v10.7: if that line already spoke recently, step to the next template in
    # the pool that has not.  Deterministic - no extra RNG draw - so results
    # stay exactly as they were.
    recent = _pick._recent
    if len(pool) > 1 and line in recent:
        start = pool.index(line)
        for k in range(1, len(pool)):
            cand = pool[(start + k) % len(pool)]
            if cand not in recent:
                line = cand
                break
        else:
            # v10.7: a short pool can be all-recent. Take the line seen
            # longest ago instead of replaying the one just drawn.
            line = max(pool, key=lambda c: recent[::-1].index(c) if c in recent else 10 ** 6)
    recent.append(line)
    if len(recent) > _COMMENTARY_WINDOW:
        del recent[:-_COMMENTARY_WINDOW]
    return _POOL_TEXT_PATCH.get(line, line).format_map(_SafeFormat(**kw))


# v12.4: corrected wording is applied here, after the draw. The pools keep the
# old strings so _pick draws from the same lists and the match stream stays
# byte-identical.
_POOL_TEXT_PATCH = {
    'GOAL! {p} taps it in from close range!': 'GOAL! {p} finishes it off from close range!',
    'GOAL! {p} with the volley - what a hit!': 'GOAL! {p} with a brilliant hit!',
    'GOAL! {p} scores against the run of play!': 'GOAL! {p} finishes with real conviction!',
    'GOAL! {p} - sensational from the striker!': 'GOAL! {p} - what a sensational strike!',
    'GOAL! {p} pulls one back for {t}!': 'GOAL! {p} hits back for {t}!',
    'SHOT! {p} skies a volley!': 'SHOT! {p} skies his effort!',
    'SHOT! {p} sees his header drift wide!': 'SHOT! {p} sees his effort drift wide!',
    'SHOT! {p} heads over the bar!': 'SHOT! {p} puts it over the bar!',
    'SHOT! {p} plants his header wide!': 'SHOT! {p} glances it wide!',
    '{t} managers rejig the shape - this is all or nothing now.': "{t}'s manager rejigs the shape - this is all or nothing now.",
    '{t} boss keeps his foot on the pedal - no easing off.': "{t}'s boss keeps his foot on the pedal - no easing off.",
    '{gk} denies the striker one-on-one with a big save!': '{gk} denies {p} one-on-one with a big save!',
    '{p} - energy and desire from the wing-back.': '{p} - energy and desire in every stride.',
    '{o} just need to get to half-time at this rate.': '{o} just need a breather at this rate.',
    '{gk} with a magnificent save to keep {t} in this!': '{gk} with a magnificent save to keep {o} in this!',
    "That's a nasty one - {p} may not continue.": "That's a nasty one - {p} is down in pain.",
    '{p} is stretchered-adjacent... the medical team are with him.': "That's a painful one - {p} is down and the medical team are with him.",
    "GOAL! That is a striker's finish from {p}!": 'GOAL! That is a clinical finish from {p}!',
    'GOAL! {p} side-foots it past the keeper - {t} have the lead!': 'GOAL! {p} side-foots it past the keeper!',
    '{gk} throws himself across goal and turns it behind!': '{gk} throws himself across goal and keeps it out!',
    'It strikes the woodwork and bounces clear - agonising for {p}!': 'It strikes the woodwork and stays out - agonising for {p}!',
    'Yellow for {p} - the referee had his card out early!': 'Yellow for {p} - the referee makes no mistake!',
    'So nearly the opener - {p} drags it just past the upright.': 'So nearly - {p} drags it just past the upright.',
    '{gk} beats it away and {t} survive.': '{gk} beats it away and {o} survive.',
    'A treble for {p} - a night he will never forget.': 'A treble for {p} - a day he will never forget.',
}

_pick._recent = []

# ====================================================================
# REALISTIC MATCH ENGINE
# ====================================================================

# ---------------------------------------------------------------------------
# v12.0 SPATIAL LAYER
# ---------------------------------------------------------------------------
# Every player now has a real place on the pitch.
#   x: 0 = own goal line, 1 = opponent goal line (each team's own direction)
#   y: 0 = left touchline, 1 = right touchline
# The ball has a place too, so passes travel through lanes and defenders can
# stand in them. Shot range, pressing and pass choice all read this geometry.
_SLOT_BASE = {
    "GK": (0.05, 0.50),
    "CB": (0.22, 0.50),
    "LB": (0.25, 0.13),
    "RB": (0.25, 0.87),
    "CM": (0.45, 0.50),
    "LW": (0.68, 0.15),
    "RW": (0.68, 0.85),
    "ST": (0.75, 0.50),
}


class PitchSpace:
    """Ball position and the live shape of both teams (v12.0)."""

    __slots__ = ("ball", "def_line", "carrier")

    def __init__(self):
        self.ball = (0.5, 0.5)
        self.def_line = [0.5, 0.5]
        self.carrier = None


class RealisticMatchEngine:
    """
    Possession-level match engine.
    Simulates ~240 possessions per match, each with action chains.
    xG, shots, SoT, possession, fouls, cards all emerge naturally.
    """

    STAGE_MODS = {
        "Group Stage":     1.00,
        # v8.1: knockout rounds used to be over-defensive (0.92-0.98), which
        # pinned the score at 1-0 far too often. A gentler step-down keeps the
        # knockout tension without starving games of goals.
        "Round of 16":     1.00,
        "Quarter-final":   0.995,
        "Semi-final":      0.988,
        "Final":           0.975,
    }

    # v7.3: managers roll through these checkpoints to freshen the side
    SUB_CHECKPOINTS = [46, 55, 63, 71, 79, 87]

    SHOT_BASE_XG = {
        # v11.0: header values trimmed. Headers were 37% of all goals against a
        # real ~18%; a free close header is a ~0.45 chance, not a penalty-grade
        # 0.62. The open-play and long-range values take the freed weight so the
        # total goals per game does not move.
        "header_close": 0.36, "header_mid": 0.25, "header_far": 0.13,
        "one_on_one": 0.42, "open_play_close": 0.38, "open_play_mid": 0.23,
        "open_play_far": 0.105, "long_shot": 0.058, "volley": 0.15,
        "tap_in": 0.54, "penalty": 0.78, "free_kick": 0.10,
    }

    # v9.4: global open-play xG calibration. Real top-level football runs at
    # ~2.6-2.8 total xG per game; the compounding context stack (finisher
    # quality, nerves, momentum, game state, shape) was landing at ~3.45, which
    # inflated scorelines and turned any upset into a cartoon 1-4/5-1. This is
    # applied AFTER the close-chance floor so gilt-edged chances keep their
    # identity, and EXCLUDES penalties (a spot-kick stays ~72-88%).
    XG_CAL = 0.316

    # v10.6: the score calibration that actually lands.  XG_CAL above is
    # applied BEFORE the gilt-edged and low-shot floors, and those floors
    # (base_xg * 0.56, base_xg * 0.18-0.28) bind on nearly every shot, so
    # sweeping XG_CAL from 0.16 to 0.32 moved the benchmark by less than
    # 0.06 goals.  This factor is applied AFTER the floors instead, so it
    # scales xG per shot and conversion together - the quantity real
    # football pins at ~0.11 xG/shot and ~10.5% conversion (the engine was
    # at 0.13 and 12.6%, giving 3.1 goals a game against a real ~2.7).
    # v11.0: 0.85. The header and shot-mix fixes lowered the goal rate to ~1.16
    # a team; this puts the xG label and the scoreline back at ~1.3 each.
    # v12.4: 0.88. The v11.0 value 0.78 put the engine at 2.43 goals a
    # match, below the real World Cup 2.64-2.69. This raises xG and goals
    # together by ~13% of open play, to 2.68 goals and 2.75 xG.
    SCORE_CAL = 0.88

    # v12.4: one lever for the offside flag. 1.25 was the v10.7 value that
    # gave 5.99 flags a match; the real rate is 2.6-3.9, so the flag now
    # fires at half of that.
    OFFSIDE_CAL = 0.62

    # v10.6: match-level scoring-spread factor (see _match_tempo in
    # simulate_match) and the crowd's shot-quality edge.  All three are
    # class attributes so the calibration sweep can move them in one place.
    # v11.2: shared match tempo at sd 0.15 made both teams score on the same
    # afternoons (goal correlation 0.20, too many draws). Trimmed, because the
    # per-team finishing form now carries the scoreline spread.
    TEMPO_SD = 0.11
    CROWD_HOME = 1.16
    CROWD_AWAY = 0.94
    # v10.6: how much of the strength gap the shot floors keep (see the
    # floors in _process_shot).  1.0 / 1.0 means "no strength information".
    FLOOR_GAP_LO = 0.55
    FLOOR_GAP_HI = 1.60

    def __init__(self):
        self.rng = np.random.default_rng()
        self.events = []
        self.key_events = []
        self.red_card_log = []
        self.possession_log = []
        self.all_shots = []
        self._last_goal_min = -99.0
        self._last_goal_team = -1  # which team scored last
        self._last_pen_min = -99.0
        self._last_yellow_min = [-99.0, -99.0]  # per-team last yellow minute
        self.corners = [0, 0]
        self.fouls = [0, 0]
        self.cards = [0, 0]
        self.extra_reds = [0, 0]  # second-yellow red cards
        self.goal_times = [[], []]
        self.xg = [0.0, 0.0]
        self.goals = [0, 0]
        self.ht_goals = [0, 0]
        self.total_shots = [0, 0]
        self.sot = [0, 0]
        self.goal_details = []
        self.tactical_mismatch = 0.0
        self.set_piece_events = []          # (minute, team_name, type)
        self.corner_shots = [0, 0]
        self.fk_shots = [0, 0]
        self.penalties = [0, 0]
        self.penalty_goals = [0, 0]
        self.goal_routes = collections.Counter()
        self.xg_by_phase = collections.Counter()
        self.xg_by_shot_type = collections.Counter()
        self.possession_lengths = []
        # v7.3: own goals, woodwork, offsides, emergent possession, fresh legs
        self.own_goals = [0, 0]
        self.own_goal_details = []
        self.woodwork = [0, 0]
        self.offsides = [0, 0]
        self._offside_names = [None, None]  # v10.7: last man flagged, per side
        self.poss_wins = [0, 0]
        self._poss_tilt = 0.0
        self.shot_log = []
        self._sub_boost = [0.0, 0.0]
        self._sub_check_idx = 0
        self.substitutions = []

        # ---- big-game & game-state context (v6.8) ----
        self.teams = None
        self.match_end = 90
        self.current_minute = 1
        self.is_knockout = False
        self.importance = 0.5
        self.pressure = [0.4, 0.4]
        self.referee_strictness = 0.22
        self.time_mgmt = [1.0, 1.0]
        self.tactical_fouls = [0, 0]
        self.marker_map = {}
        self.ball_states = collections.Counter()
        self.pending_ball_state = None
        self._poss_hint = {}
        self._last_attacker = 0
        self._shot_outcome = None
        self._last_save_is_closer = False

        # ---- v12.0 spatial state ----
        self.space = None                  # PitchSpace, filled at kick-off
        self._spatial_ready = False
        self._pidx = {}                    # id(player) -> team index
        self._recovery = None              # (team_idx, player) who has the ball
        self.continuity_starts = [0, 0]    # spells that began with a real recovery
        self.continuity_roles = collections.Counter()
        self.pass_kinds = collections.Counter()
        self.forced_passes = 0

        # ---- momentum waves & play narration (v6.8) ----
        self.momentum_wave = None          # dict {team, start, until} or None
        self.wave_cooldown_until = 0.0
        self.wave_count = 0
        self.momentum_waves_log = []       # (start_min, end_min, team_idx)
        self._wave_note_done = -1
        # v8.3: recency-weighted momentum engine (real-graph inspired)
        #   _mom_threat[i]  - unfiltered recent "danger energy" per team
        #   momentum_trace  - (minute, home, away) samples for graph output
        self._mom_threat = [0.0, 0.0]
        self.momentum_trace = []           # (minute, home_tilt, away_tilt)
        self._poss_streak = [0, 0]
        self._last_phase = None
        self._regain_transition = False   # this spell is a break after a regain
        self._press_regain = None         # team that won the ball with a press
        self._press_break = False         # that press win turned into a break
        self._narration_budget = 70

        # ---- visuals (v10.5): lightweight positional/shot traces consumed by
        # the static recap and pygame replay. Purely observational - no RNG,
        # so they cannot perturb the calibrated match stream. ----
        self.pos_events = []               # (minute, team_idx, side) per spell
        self.shots_detail = []             # (minute, team_idx, xg, sot, goal,
                                           #  woodwork, side_channel)

        # ---- injuries / stoppage / VAR / matchups / gegenpress / weather (v7.0) ----
        self.injuries = []                 # (minute, team_name, player_name, severity)
        self.stoppage = [0, 0]             # [first half, second half] added time
        self._stoppage_computed = False
        self.var_checks = []               # (minute, team_idx, upheld)
        self.matchup = {}                  # {(att,def): {...style matchup mods}}
        self._gegenpress_override = None   # team_idx that presses the ball back
        self._gegenpress_cooldown = 0.0    # min-minute until next press win
        self.weather = "Clear"
        self.weather_mods = None
        self.neutral_venue = False
        self.derby = False

        # ---- context & atmosphere layers (v8.0) ----
        self.attendance = 0
        self.occasion = None          # e.g. "top-of-the-table clash"
        self._ht_talk_log = []
        self._skill_events = []       # (minute, player, phase, kind)
        # v9.3: skill highlights are precious - a player flashes one, then goes
        # quiet. Per-player cooldown (8 min) stops the "five nutmegs in a single
        # minute" bursts; the match cap keeps a game to a realistic handful.
        self._skill_cooldown = {}     # player name -> minute of last highlight
        self._skill_count = 0
        # v8.1: the stage bites - occasion/crowd roll into real match forces
        self.crowd_fill = 0.8         # attendance / capacity
        self.stage_factors = {"foul": 1.0, "nerves": 1.0,
                              "home_press": 1.0, "away_press": 1.0}

    def _record_skill(self, minute, player, phase, kind):
        """v9.3: log a skill highlight subject to a per-player cooldown and a
        whole-match cap. Returns True if the moment was logged."""
        if self._skill_count >= 5:
            return False
        last = self._skill_cooldown.get(player, -99)
        if minute - last < 8:
            return False
        self._skill_cooldown[player] = minute
        self._skill_count += 1
        self._skill_events.append((int(round(minute)), player, phase, kind))
        return True

    def simulate_match(self, team1, team2, stage="Group Stage", pressure_override=None):
        self.__init__()
        # v10.7: each match starts with a clean narration memory (no RNG draw).
        _pick._recent = []
        # v12.4: `_last` (the no-immediate-repeat memory) was never cleared, so
        # the line a foul drew depended on the matches played before it in the
        # process. A handball foul takes no injury roll, so the match stream
        # moved with the text: the same seed gave a different match at the start
        # of a run and in the middle of one (8 of 60 seeds, see report ah).
        # Clearing it here makes every fixed seed independent of run order.
        _pick._last = {}
        stage_mod = self.STAGE_MODS.get(stage, 1.0)
        # Link engine's goal_summary to team goal_summary lists
        self.goal_summary = [team1.goal_summary, team2.goal_summary]

        # v8.9: manual pressure slider - a picked match can pin both sides'
        # baseline pressure anywhere from 0.01 to 0.99 instead of deriving it
        # from importance/elo/time. The in-match scoreboard adjustments (chasing
        # team +0.12, etc.) still apply on top so the gauge stays alive.
        self._pressure_override = pressure_override

        # ---- big-game context (v6.8) ----
        self.teams = [team1, team2]
        self.is_knockout = stage != "Group Stage"
        self.importance = self._match_importance(stage, team1, team2)
        self.referee_strictness = float(np.clip(
            _gauss(0.22, 0.08) + self.importance * 0.03, 0.08, 0.45))
        self._update_pressure(1, 0, 91)
        self.marker_map = {}
        self._assign_markers(team1, team2)
        self._assign_markers(team2, team1)
        self._init_spatial(team1, team2)

        # ---- weather, venue, derby (v7.0) ----
        self._setup_conditions(stage, team1, team2)
        self.matchup = {
            (0, 1): self._style_matchup(team1, team2),
            (1, 0): self._style_matchup(team2, team1),
        }

        elo_diff = team1.elo - team2.elo
        form1 = np.clip(stats.norm.rvs(1.0, 0.10), 0.82, 1.18)
        form2 = np.clip(stats.norm.rvs(1.0, 0.10), 0.82, 1.18)
        motiv1 = float(stats.uniform.rvs(0.96, 0.08))
        motiv2 = float(stats.uniform.rvs(0.96, 0.08))

        # v8.8: per-match possession tilt - even matchups should not pin at
        # ~50/50 every game; real games lean one way. Draw once and feed it into
        # base_poss_prob so the LIVE poss_wins shift too (shots couple to those),
        # keeping possession and shot volume consistent.
        # v11.0: possession spread was ~11 sd against a real ~8-9.
        # v11.2: 0.035 flattened every match to a ~50/50 share (sd 5.9 against a
        # real ~8.5). Real games lean; 0.046 restores that lean.
        self._poss_tilt = float(stats.norm.rvs(0.0, 0.085))
        # v11.2: each side has its own finishing day. The shared tempo factor
        # made both teams score on the same afternoons, which pushed drawn
        # games to 37% (real ~25%). One independent factor per team adds the
        # scoring spread real scorelines have without moving the average.
        self._finish_form = [float(np.clip(np.random.lognormal(0.0, 0.72), 0.55, 1.75)),
                             float(np.clip(np.random.lognormal(0.0, 0.72), 0.55, 1.75))]
        # v11.2: one side is usually the better team on the day. A small shared
        # edge (attack for one, defence for the other) breaks the stalemate
        # pattern that made 1-1 the most common score in the engine.
        self._match_edge = float(np.clip(stats.norm.rvs(0.0, 0.26), -0.45, 0.45))
        # v11.3: a side having a good day also creates more. Sharing one edge
        # between chance volume and finishing widens the scoreline spread real
        # games have, without making a single shot bigger than it should be.
        _fe = [float(np.clip(self._finish_form[0] * (1.0 + self._match_edge), 0.55, 1.90)),
               float(np.clip(self._finish_form[1] * (1.0 - self._match_edge), 0.55, 1.90))]
        self._attack_edge = _fe

        # v10.6: match-level "how open is this game" factor.  Real scorelines
        # are over-dispersed - some afternoons are frantic, some are flat - and
        # the engine had the opposite problem: 0-0 finished at 5.5% against a
        # real ~8% and the goals variance (2.40) sat below the goals mean (2.69),
        # because every match ran at the same scoring rate.  One shared factor
        # per game, mean 1.0, lifts 0-0 and the variance without moving the
        # average scoreline.  Penalties and scripted set pieces are excluded.
        self._match_tempo = float(np.clip(stats.norm.rvs(1.0, self.TEMPO_SD), 0.70, 1.40))

        # v8.0: running form feeds the intensity & morale with which sides start
        streak1 = np.clip(team1.form_streak * 0.02 + team1.win_streak * 0.03 -
                          team1.loss_streak * 0.02, -0.25, 0.25)
        streak2 = np.clip(team2.form_streak * 0.02 + team2.win_streak * 0.03 -
                          team2.loss_streak * 0.02, -0.25, 0.25)
        form1 = float(np.clip(form1 + streak1 * 0.5, 0.72, 1.25))
        form2 = float(np.clip(form2 + streak2 * 0.5, 0.72, 1.25))

        quality1 = team1.get_technical_avg() + team1.get_mental_avg() + team1.get_physical_avg()
        quality2 = team2.get_technical_avg() + team2.get_mental_avg() + team2.get_physical_avg()
        quality_diff = (quality1 - quality2) / 30.0

        # v11.0: scripted straight reds ran at ~0.12 per team per match (a red
        # every four games). Real top-level football is ~0.05, most of them
        # second yellows, so the scripted share is cut hard.
        red1 = 1 if stats.bernoulli.rvs(0.008 + team1.aggression * 0.003) else 0
        red2 = 1 if stats.bernoulli.rvs(0.008 + team2.aggression * 0.003) else 0
        # v9.6: early reds (first 15') are rare in real football - bias away from first 15'
        red1_min = random.randint(15, 85) if red1 else 0
        red2_min = random.randint(15, 85) if red2 else 0

        team1.morale = 0.58  # home advantage (v8.5: modest, ~5% edge not a fortress)
        team2.morale = 0.50  # away disadvantage (v8.5: small drag, not a wall)
        if self.neutral_venue:
            team1.morale = 0.54
            team2.morale = 0.54
        # v8.0: a side on a hot streak starts with real belief; a run of defeats
        # saps the dressing rooma before a ball is kicked
        team1.morale = float(np.clip(team1.morale + streak1, 0.15, 0.92))
        team2.morale = float(np.clip(team2.morale + streak2, 0.15, 0.92))

        minute = 1
        first_half_events = self._stoppage_from_events()
        # v11.0: first-half added time sat at exactly 1 minute all game. Real
        # first halves get ~2.5 minutes even with few stoppages.
        stoppage1 = int(round(1.6 + first_half_events * 0.4 + random.uniform(0, 1.2)))
        stoppage1 = max(2, min(4, stoppage1))
        stoppage2 = random.randint(2, 4)
        # v11.4: the clock must agree with the announced added time.  The old
        # match_end added the first-half stoppage on top of the second-half
        # stoppage, so play ran 2-3 minutes past "90+5" in a third of matches.
        match_end = 90 + stoppage2
        self.match_end = match_end
        self.stoppage[0] = stoppage1
        self._shot_outcome = None

        team1.momentum = 0.0
        team2.momentum = 0.0
        self._mom_threat = [0.0, 0.0]
        self.momentum_wave = None
        self.wave_cooldown_until = 0.0
        self.wave_count = 0
        self.momentum_waves_log = []
        self._poss_streak = [0, 0]
        self.substitutions = []
        self.max_poss = random.randint(170, 195)

        poss_count = 0
        red1_applied = False
        red2_applied = False
        last_poss_team = None
        last_poss_result = None
        possession_side_history = []
        kickoff_done = False
        second_half_kickoff = False
        self.second_half_kickoff = False
        half_time_shown = False
        flavor_next = random.randint(8, 20)
        last_minute = 1

        while poss_count < self.max_poss:
            if minute > match_end:
                break

            if not kickoff_done:
                kickoff_done = True
                first_half_kickoff_idx = 0
                self._add_event(minute, _pick("KICKOFF", t=team1.name), key=False)
                self._add_event(minute, _pick("WEATHER_" + self.weather.upper()), key=False)
                if self.neutral_venue:
                    self._add_event(minute, _pick("NEUTRAL_VENUE"), key=False)
                if self.derby:
                    self._add_event(minute, _pick("DERBY", t=team1.name, o=team2.name), key=False)
                if self.occasion and self.occasion != "derby":
                    self._add_event(minute, self._occasion_narration(), key=False)

            if not half_time_shown and minute >= 46:
                half_time_shown = True
                self._add_event(int(45), _pick("HALF_TIME", t=team1.name, o=team2.name,
                                               g1=self.goals[0], g2=self.goals[1]), key=False)
                # v11.0: the broadcast half-time stat card (no RNG draw).
                self._add_event(int(45), "Half-time: {0}-{1} | shots {2}-{3} | on target {4}-{5} | xG {6:.2f}-{7:.2f}".format(
                    self.goals[0], self.goals[1], self.total_shots[0], self.total_shots[1],
                    self.sot[0], self.sot[1], self.xg[0], self.xg[1]), key=False)

            if not second_half_kickoff and minute >= 46:
                second_half_kickoff = True
                self.second_half_kickoff = True
                t_ko2 = team2.name if first_half_kickoff_idx == 0 else team1.name
                # v12.4: the team talks were written after this line, so the
                # dressing-room instruction printed below the kick-off. Keep
                # the slot and put the talks in front of the restart.
                ko2_slot = len(self.events)
                self._add_event(int(46), _pick("KICKOFF2", t=t_ko2), key=False)
                # momentum mostly resets at the break - a fresh game begins
                team1.momentum *= 0.3
                team2.momentum *= 0.3
                self._mom_threat = [self._mom_threat[0] * 0.3, self._mom_threat[1] * 0.3]
                # v11.4: a wave still running at the whistle must be logged,
                # otherwise the displayed wave count exceeds the wave list.
                if self.momentum_wave:
                    self.momentum_waves_log.append((int(round(self.momentum_wave["start"])),
                                                    46, self.momentum_wave["team"]))
                self.momentum_wave = None
                self.wave_cooldown_until = minute + 2.0
                # v8.0: half-time team talk - managers reshape the second half.
                # Snapshot from goal_times (t < 46), not live self.goals, so a
                # goal scored in the tick that straddles 46 doesn't leak into
                # the "first-half" totals (and 45.x stoppage goals are kept in).
                _ht0 = sum(1 for t in self.goal_times[0] if t < 46)
                _ht1 = sum(1 for t in self.goal_times[1] if t < 46)
                self.ht_goals = [_ht0, _ht1]
                self._half_time_talk(0, _ht0 - _ht1, 46, insert_at=ko2_slot)
                self._half_time_talk(1, _ht1 - _ht0, 46, insert_at=ko2_slot + 1)
            last_minute = minute

            block_start = minute
            block_duration = random.uniform(0.25, 0.85)
            block_end = min(match_end, minute + block_duration)
            # v10.x: the first half ends at the 46' boundary - don't let a block
            # straddle into the second half BEFORE the half-time whistle, else
            # play labeled "46'" appears ahead of KICK-OFF. Same idea at 90' so
            # stoppage-time play doesn't precede the added-time announcement.
            if minute < 46.0 and block_end > 46.0:
                block_end = 46.0
            elif minute < 90.0 and block_end > 90.0:
                block_end = 90.0

            if minute >= match_end:
                break

            if red1 and not red1_applied and minute >= red1_min:
                outfield = [p for p in team1.on_pitch() if p.position != "GK"]
                if outfield:
                    worst = min(outfield, key=lambda p: p.rating)
                    worst.red_cards += 1
                    team1.unavailable.add(worst.name)
                    red1_applied = True
                    self.red_card_log.append((int(round(minute)), worst.name, team1.name))
                    self._add_event(minute, _pick("SECOND_YELLOW" if worst.yellow_cards >= 1 else "RED_CARD",
                                                  p=worst.name, t=team1.name))
            if red2 and not red2_applied and minute >= red2_min:
                outfield = [p for p in team2.on_pitch() if p.position != "GK"]
                if outfield:
                    worst = min(outfield, key=lambda p: p.rating)
                    worst.red_cards += 1
                    team2.unavailable.add(worst.name)
                    red2_applied = True
                    self.red_card_log.append((int(round(minute)), worst.name, team2.name))
                    self._add_event(minute, _pick("SECOND_YELLOW" if worst.yellow_cards >= 1 else "RED_CARD",
                                                  p=worst.name, t=team2.name))

            sd = self.goals[0] - self.goals[1]
            if sd > 0:
                team1.morale = min(0.8, 0.5 + sd * 0.08)
                team2.morale = max(0.2, 0.5 - sd * 0.08)
            elif sd < 0:
                team1.morale = max(0.2, 0.5 - abs(sd) * 0.08)
                team2.morale = min(0.8, 0.5 + abs(sd) * 0.08)
            else:
                team1.morale = 0.5 + random.uniform(-0.05, 0.05)
                team2.morale = 0.5 + random.uniform(-0.05, 0.05)

            self.current_minute = minute
            self.minute_for_stats = minute

            self._manage_subs(minute, sd)
            self._update_pressure(minute, sd, match_end)
            self._update_time_mgmt(minute, sd, match_end)
            self._momentum_decay(block_duration)

            # real stoppage time: at the 90' whistle the added time is computed
            # from actual events and the match is extended - announced BEFORE
            # any stoppage-time play is narrated (not 2-3 minutes into it).
            if not self._stoppage_computed and minute >= 90.0:
                self._announce_stoppage(minute)
                match_end = self.match_end

            if poss_count == 0:
                self.tactical_mismatch = self._compute_tactical_mismatch(team1, team2)

            base_poss_prob = 0.5 + quality_diff * 0.15
            base_poss_prob += self.tactical_mismatch
            base_poss_prob += (team1.momentum - team2.momentum) * 0.08
            base_poss_prob += team1.morale * 0.08 - team2.morale * 0.08
            # v10.6: the home possession edge was 0.11, which pinned the home
            # side on 57% of the ball against a real ~51-52%.  Real home
            # advantage shows up in the scoreline (home teams win ~44%), not
            # in a lopsided possession share, so the edge is trimmed here and
            # the crowd's shot-quality edge carries the home advantage instead
            # (see the crowd multiplier in _process_shot).
            base_poss_prob += 0.05
            base_poss_prob += self._poss_tilt  # v8.8: per-match possession lean

            # v9.8: continuous game-state pressure influences possession
            # Trailing teams press higher -> win more possession spells
            gs1_off, gs1_def = self._game_state_pressure(0, minute, match_end)
            gs2_off, gs2_def = self._game_state_pressure(1, minute, match_end)
            base_poss_prob += (gs1_off - gs2_off) * 0.08

            ins1 = team1.get_menality_instructions()
            ins2 = team2.get_menality_instructions()
            base_poss_prob += (ins1["tempo"] - ins2["tempo"]) * 0.02
            base_poss_prob += (self.time_mgmt[0] - self.time_mgmt[1]) * 0.02

            shock_factor = 0.0
            if minute < 15 and abs(sd) <= 1:
                seed = abs(hash("{0}{1}{2}".format(team1.name, team2.name, poss_count))) % 10000
                if poss_count > 0 and poss_count % 30 == 0:
                    shock_factor = random.uniform(-0.06, 0.06)

            base_poss_prob += shock_factor

            if len(team1.on_pitch()) < 11:
                base_poss_prob -= 0.12
            if len(team2.on_pitch()) < 11:
                base_poss_prob += 0.12

            base_poss_prob = np.clip(base_poss_prob, 0.25, 0.75)

            # ---- game-state psychology flavor ----
            self._game_state_flavor(minute, self.goals[0] - self.goals[1])

            # ---- gegenpress (v7.0): a pressing side wins it back immediately ----
            if getattr(self, "_gegenpress_override", None) is not None:
                team1_has_poss = (self._gegenpress_override == 0)
                self._gegenpress_override = None
                self.pending_ball_state = None
                self._poss_hint = {}
                self._update_shapes(team1, team2, sd, team1_has_poss)
            # ---- ball state resolution: contested balls decide who attacks ----
            elif self.pending_ball_state is not None:
                bs_winner = self._resolve_ball_state(team1, team2, minute, form1, motiv1,
                                                     form2, motiv2, stage_mod,
                                                     red1, red1_min, red2, red2_min)
                if bs_winner is not None:
                    team1_has_poss = (bs_winner == 0)
                else:
                    team1_has_poss = stats.bernoulli.rvs(base_poss_prob) == 1
            else:
                self._poss_hint = {}
                team1_has_poss = stats.bernoulli.rvs(base_poss_prob) == 1

            self._update_shapes(team1, team2, sd, team1_has_poss)

            # v7.3: emergent possession - count which side actually won each spell
            self.poss_wins[0 if team1_has_poss else 1] += 1

            if team1_has_poss:
                result = self._simulate_possession(team1, team2, 0, minute, stage_mod,
                                                    form1, motiv1, red1, red1_min,
                                                    last_poss_team, last_poss_result)
                carrier = team1.get_ball_carrier()
            else:
                result = self._simulate_possession(team2, team1, 1, minute, stage_mod,
                                                    form2, motiv2, red2, red2_min,
                                                    last_poss_team, last_poss_result)
                carrier = team2.get_ball_carrier()

            self._last_attacker = 0 if team1_has_poss else 1
            self._queue_next_ball_state(result)

            # geggnpress: the side that just lost it tries to win it back fast
            lost_idx = 1 - (0 if team1_has_poss else 1)
            press_win_idx = self._maybe_gegenpress(lost_idx, minute, result.get("ball_state_out"))
            if press_win_idx is not None:
                self._gegenpress_override = press_win_idx

            # sustained pressure: consecutive attacking spells feed momentum
            if team1_has_poss:
                self._poss_streak[0] += 1
                self._poss_streak[1] = 0
            else:
                self._poss_streak[1] += 1
                self._poss_streak[0] = 0
            for si in (0, 1):
                if self._poss_streak[si] >= 3 and self._poss_streak[si] % 2 == 0:
                    self._momentum_shift(si, 0.015)
                if self._poss_streak[si] == 4 and random.random() < 0.5 and self._narration_budget > 0:
                    # v10.3: a team down a man cannot be narrated as swarming
                    # the opposition box - it's holding on, not dominating.
                    if len(self.teams[si].on_pitch()) >= 11:
                        self._add_event(minute, _pick("SUSTAINED", t=self.teams[si].name,
                                                      o=self.teams[1 - si].name), key=False)
                        self._narration_budget -= 1

            if carrier:
                side = self._evaluate_attack_side(carrier, team1.get_pass_options(carrier) if team1_has_poss else team2.get_pass_options(carrier))
                possession_side_history.append(side)
                self.pos_events.append((int(round(minute)), 0 if team1_has_poss else 1, side))
                if len(possession_side_history) > 20:
                    possession_side_history.pop(0)

            last_poss_team = team_idx_this_poss = 0 if team1_has_poss else 1
            last_poss_result = result

            poss_count += 1
            if poss_count >= flavor_next:
                flavor_next = poss_count + random.randint(12, 26)
                fteam = team1 if random.random() < 0.5 else team2
                fopts = fteam.on_pitch()
                f_non_gk = [p for p in fopts if p.position != "GK"]
                fman = random.choice(f_non_gk) if f_non_gk else (random.choice(fopts) if fopts else fteam.players[0])
                foe = team2 if fteam is team1 else team1
                self._add_event(minute, _pick("FLAVOR", p=fman.name, t=fteam.name, o=foe.name), key=False)
            minute = block_end

            # v9.0: game-state adaptation uses the score AFTER this block's
            # possessions - goals scored within the block update self.goals, and
            # narrating "settle" / "gamble" from the stale pre-block score made a
            # trailing side look happy to settle. Re-read the live diff here.
            live_sd = self.goals[0] - self.goals[1]
            self._adapt_tactics(team1, minute, match_end, live_sd, possession_side_history)
            self._adapt_tactics(team2, minute, match_end, -live_sd, possession_side_history)
            self._update_momentum_wave(minute)

            if minute > match_end:
                break

            for p in team1.on_pitch() + team2.on_pitch():
                p.drain_stamina(block_duration)
                if not p.is_injured and p.minor_knock == 0 and p.stamina < 30 and random.random() < 0.002:
                    t = team1 if p in team1.players else team2
                    self._check_injury(t, p, minute, force_p=0.10, knocks=False)

        # v11.4: close the wave that is still running at the final whistle so
        # the displayed wave count and the wave list always agree.
        if self.momentum_wave:
            self.momentum_waves_log.append((int(round(self.momentum_wave["start"])),
                                            int(round(minute)), self.momentum_wave["team"]))
            self.momentum_wave = None
        self._compute_final_stats(team1, team2, stage_mod)
        return self._build_result(team1, team2, red1, red2, red1_min, red2_min)

    def _determine_phase(self, carrier, chain_length, last_poss_team, last_poss_result, team_idx):
        if last_poss_result is None:
            return "SETTLED"
        prev_team_had_poss = (last_poss_team == team_idx)
        if not prev_team_had_poss:
            was_shooting_poss = (
                last_poss_result.get("outcome") == "goal" or
                last_poss_result.get("had_shot", False)
            )
            if was_shooting_poss:
                return "TRANSITION"
            elif chain_length <= 2 and self._position_distance(carrier) < 0.4:
                return "COUNTER"
        if not prev_team_had_poss and getattr(self, "_regain_transition", False):
            # v12.3: the side that just won the ball can break at once.  Direct,
            # gegenpress and counter sides look for this; possession mostly does not.
            style = self.teams[team_idx].style if self.teams else "balanced"
            dist = self._position_distance(carrier)
            press_break = getattr(self, "_press_break", False)
            break_chain = 3 if style in ("direct", "gegenpress", "counter") else 2
            break_dist = 0.70 if press_break else {"direct": 0.58,
                                                   "gegenpress": 0.58,
                                                   "counter": 0.58,
                                                   "balanced": 0.45,
                                                   "possession": 0.38}.get(style, 0.45)
            if chain_length <= break_chain and dist < break_dist:
                if style == "counter" and dist < 0.40:
                    return "COUNTER"
                return "TRANSITION"
        if chain_length >= 3:
            if self._position_distance(carrier) < 0.35:
                return "FINAL_THIRD"
            return "SETTLED"
        if self._position_distance(carrier) < 0.35:
            return "FINAL_THIRD"
        return "SETTLED"

    def _manage_subs(self, minute, sd):
        """v7.3: substitutions happen DURING the match so fresh legs actually play.

        At each checkpoint a manager may make a change. The substitute joins the
        pitch immediately, gets a short fresh-legs boost, and can feature in the
        remainder of the game. Red-card gaps are never filled - a sent-off side
        plays short; only genuine injury subs replace a player.
        """
        if self._sub_check_idx >= len(self.SUB_CHECKPOINTS):
            return
        target = self.SUB_CHECKPOINTS[self._sub_check_idx]
        if minute < target:
            return
        self._sub_check_idx += 1
        for idx, team in enumerate(self.teams):
            if team.subs_used >= team.max_subs:
                continue
            p = 0.45 if target <= 46 else 0.92
            if random.random() > p:
                continue
            sub_sd = sd if idx == 0 else -sd
            before = team.subs_used
            team.check_substitution(target, sub_sd, self)
            if team.subs_used <= before:
                continue
            off, on = team.subs_events[-1][1], team.subs_events[-1][2]
            # v11.1: the SUB pool speaks about the man coming ON, so it must
            # get the on-player. The off-player goes in the short suffix.
            self._add_event(target, _pick("SUB", p=on, t=team.name)
                            + " ({0} off)".format(off), key=True)
            self.substitutions.append((target, off, on))
            self._sub_boost[idx] = 1.0

    def _adapt_tactics(self, team, minute, match_end, goal_diff, possession_side_history):
        sd_self = goal_diff
        if not hasattr(team, 'tactical_state'):
            return
        ts = team.tactical_state

        # v8.0: a half-time plan takes priority over reactive shifts
        self._apply_half_time_plan(team, minute)
        if ts.get("2h_mentality"):
            return

        time_ratio = minute / match_end
        is_close_game = abs(sd_self) <= 1
        is_leading = sd_self > 0
        is_trailing = sd_self < 0

        base_mentality = team.mentality
        mentalities = _MENTALITY_ORDER
        last_idx = len(mentalities) - 1

        def _idx():
            return mentalities.index(ts["current_mentality"]) if ts["current_mentality"] in mentalities else mentalities.index("Balanced")

        current_idx = _idx()
        opp = self.teams[1] if team is self.teams[0] else self.teams[0]
        is_underdog = team.elo < opp.elo

        if is_leading and not ts["has_adapted_lead"]:
            if time_ratio > 0.75:
                ts["current_mentality"] = "Cautious"
            elif time_ratio > 0.55:
                ts["current_mentality"] = "Balanced"
            ts["has_adapted_lead"] = True
            ts["adapt_count"] += 1

        if is_trailing and not ts["has_adapted_trail"]:
            if time_ratio > 0.80:
                target_idx = min(last_idx, current_idx + 2)
                ts["current_mentality"] = mentalities[target_idx]
                ts["desperate_minute"] = minute
            elif time_ratio > 0.60:
                target_idx = min(last_idx, current_idx + 1)
                ts["current_mentality"] = mentalities[target_idx]
            ts["has_adapted_trail"] = True
            ts["adapt_count"] += 1

        if is_trailing and ts["desperate_minute"] > 0 and minute - ts["desperate_minute"] > 10:
            target_idx = min(last_idx, _idx() + 1)
            ts["current_mentality"] = mentalities[target_idx]
            ts["desperate_minute"] = minute

        # ---- game-state psychology (v6.8) ----
        # underdog protects a late lead by parking the bus (v7.3: 6-min narrative cooldown)
        if is_leading and is_underdog and time_ratio > 0.70 and sd_self >= 1:
            ts["current_mentality"] = "Bus Parked"
            if minute - ts.get("last_bus", -99) >= 6:
                ts["last_bus"] = minute
                ts["adapt_count"] += 1
                self._add_event(minute, _pick("BUS_PARKED", t=team.name), key=False)
        # chasing a big game late -> all-or-nothing gamble
        elif is_trailing and time_ratio > 0.78 and sd_self <= -1:
            ts["current_mentality"] = "Gamble"
            if minute - ts.get("last_gamble", -99) >= 6:
                ts["last_gamble"] = minute
                ts["adapt_count"] += 1
                self._add_event(minute, _pick("GAMBLE", t=team.name), key=False)
        # level in a knockout with extra time looming -> both push, neither settles
        elif sd_self == 0 and time_ratio > 0.82 and self.is_knockout:
            ts["current_mentality"] = "Positive"
        # level in a low-stakes game near the end -> happy to settle
        elif sd_self == 0 and time_ratio > 0.80 and self.importance < 0.5:
            ts["current_mentality"] = "Settle"
            if (minute - ts.get("last_settle", -99) >= 9
                    and ts.get("settle_count", 0) < 2):
                ts["last_settle"] = minute
                ts["settle_count"] = ts.get("settle_count", 0) + 1
                ts["adapt_count"] += 1
                self._add_event(minute, _pick("SETTLE", t=team.name), key=False)

        if possession_side_history and len(possession_side_history) >= 5:
            left_attacks = sum(1 for s in possession_side_history[-5:] if s == "LEFT")
            right_attacks = sum(1 for s in possession_side_history[-5:] if s == "RIGHT")
            if max(left_attacks, right_attacks) >= 4:
                overload_side = "LEFT" if left_attacks > right_attacks else "RIGHT"
                if overload_side != ts["last_overload_side"] and is_leading:
                    ts["current_mentality"] = mentalities[max(0, _idx() - 1)]
                    ts["last_overload_side"] = overload_side
                    ts["adapt_count"] += 1

        if is_close_game and time_ratio < 0.25:
            b_idx = mentalities.index(base_mentality) if base_mentality in mentalities else mentalities.index("Balanced")
            if _idx() < b_idx:
                ts["current_mentality"] = base_mentality

    def _evaluate_attack_side(self, carrier, options):
        if not options or not carrier:
            return "CENTRE"
        left_positions = ("LW", "LB")
        right_positions = ("RW", "RB")
        target_positions = [opt.position for opt in options]
        left_count = sum(1 for pos in target_positions if pos in left_positions)
        right_count = sum(1 for pos in target_positions if pos in right_positions)
        if left_count > right_count + 1:
            return "LEFT"
        elif right_count > left_count + 1:
            return "RIGHT"
        return "CENTRE"

    def _get_defensive_shape_factor(self, opponent, cached=True):
        if cached and hasattr(opponent, '_cached_shape_factor'):
            return opponent._cached_shape_factor, opponent._cached_shape_ins
        shape = opponent.defensive_shape if hasattr(opponent, 'defensive_shape') else {}
        compactness = shape.get("compactness", 0.7)
        spacing = shape.get("spacing", 0.6)
        mid_protection = shape.get("midfield_protection", 0.6)
        pressing_intensity = 0.7
        # v12.3: the style's own pressing level shapes the block, not only the
        # current mentality.  A gegenpress side squeezes harder than a direct one.
        style_press = shape.get("pressing", pressing_intensity)
        ins = opponent.get_menality_instructions()
        if hasattr(opponent, 'tactical_state'):
            ts_ment = opponent.tactical_state.get("current_mentality", opponent.mentality)
            ins = _MENTALITY_INSTRUCTIONS.get(ts_ment, _MENTALITY_INSTRUCTIONS["Balanced"])
            pressing_intensity = ins.get("press_intensity", 0.7)
        pressing_intensity = 0.55 * pressing_intensity + 0.45 * style_press
        # dynamic shape phase reshapes the block (v6.8)
        sp = opponent.tactical_state.get("shape_phase", "balanced") if hasattr(opponent, 'tactical_state') else "balanced"
        if sp == "low_block":
            compactness = max(compactness, 0.92)
            spacing = min(spacing, 0.35)
            mid_protection = max(mid_protection, 0.88)
            pressing_intensity = min(pressing_intensity, 0.45)
        elif sp == "high":
            compactness = min(compactness, 0.55)
            spacing = max(spacing, 0.80)
            mid_protection = max(mid_protection, 0.6)
            pressing_intensity = max(pressing_intensity, 0.9)
        elif sp in ("push", "attack"):
            compactness = min(compactness, 0.6)
            spacing = max(spacing, 0.85)
            mid_protection *= 0.7
        press_mod = 1.0 + pressing_intensity * 0.3
        compact_mod = 0.7 + compactness * 0.6
        mid_mod = 0.8 + mid_protection * 0.4
        shape_factor = press_mod * compact_mod * mid_mod
        # a side riding a wave gets stretched going forward; the absorber parks up
        if self.teams:
            opp_idx = 0 if opponent is self.teams[0] else 1
            shape_factor *= self._wave_factor(opp_idx, "shape")
        if cached:
            opponent._cached_shape_factor = shape_factor
            opponent._cached_shape_ins = ins
        return shape_factor, ins

    def _compute_tactical_mismatch(self, team1, team2):
        s1 = team1.style_profile if hasattr(team1, 'style_profile') else {}
        s2 = team2.style_profile if hasattr(team2, 'style_profile') else {}
        if not s1 or not s2:
            return 0.0
        t1_pass = s1.get("pass_length", 0.5)
        t2_def = s2.get("compactness", 0.7) if hasattr(team2, 'defensive_shape') else 0.5
        style_match = 0.0
        if t1_pass < 0.4 and t2_def > 0.7:
            style_match = 0.06
        elif t1_pass > 0.7 and t2_def < 0.5:
            style_match = 0.04
        elif abs(t1_pass - 0.5) < 0.1:
            style_match = -0.02
        tempo1 = team1.style_profile.get("tempo_bias", 0.5)
        press2 = team2.defensive_shape.get("pressing", 0.6) if hasattr(team2, 'defensive_shape') else 0.5
        if tempo1 > 0.7 and press2 > 0.7:
            style_match -= 0.03
        elif tempo1 < 0.4 and press2 < 0.4:
            style_match += 0.03
        return np.clip(style_match, -0.08, 0.10)

    # ------------------------------------------------------------------
    # BIG-GAME & GAME-STATE CONTEXT (v6.8)
    # ------------------------------------------------------------------

    def _match_importance(self, stage, team1, team2):
        base = {"Group Stage": 0.45, "Round of 16": 0.60, "Quarter-final": 0.70,
                "Semi-final": 0.82, "Final": 0.95}.get(stage, 0.5)
        n1 = team1.name.lower()
        n2 = team2.name.lower()
        rival_pairs = [
            ("manchester city", "manchester united"), ("liverpool", "everton"),
            ("arsenal", "tottenham"), ("real madrid", "barcelona"),
            ("celtic", "rangers"), ("inter", "milan"), ("juventus", "torino"),
            ("boca", "river"), ("lazio", "roma"), ("benfica", "porto"),
            ("flamengo", "fluminense"), ("galatasaray", "fenerbahce"),
        ]
        for a, b in rival_pairs:
            if (a in n1 and b in n2) or (b in n1 and a in n2):
                base += 0.12
                break
        return float(np.clip(base, 0.15, 1.0))

    def _assign_markers(self, team, opponent):
        """Build man-marking matchups: best defenders take the biggest threats."""
        attackers = [p for p in team.on_pitch() if p.position in ("ST", "LW", "RW")]
        defs = opponent.defenders()
        if not attackers or not defs:
            return {}
        def _def_score(d):
            return (d.get_effective("marking") * 0.4 +
                    d.get_effective("tackling") * 0.3 +
                    d.get_effective("positioning") * 0.2 +
                    d.get_effective("anticipation") * 0.1)
        attackers_sorted = sorted(attackers, key=lambda p: p.rating, reverse=True)
        defs_sorted = sorted(defs, key=_def_score, reverse=True)
        assigned = set()
        marker_map = {}
        for atk in attackers_sorted:
            pref = {"ST": "CB", "LW": "LB", "RW": "RB"}.get(atk.position, "CB")
            cands = [d for d in defs_sorted if d.name not in assigned]
            if not cands:
                break
            same = [d for d in cands if d.position == pref]
            pool = same if same else cands
            chosen = max(pool, key=_def_score)
            marker_map[atk.name] = chosen.name
            assigned.add(chosen.name)
        self.marker_map.update(marker_map)
        return marker_map

    def _team_scramble_score(self, team):
        on = [p for p in team.on_pitch() if p.position != "GK"]
        if not on:
            return 10
        return float(np.mean([p.get_effective("first_touch") * 0.35 +
                              p.get_effective("anticipation") * 0.30 +
                              p.get_effective("strength") * 0.20 +
                              p.get_effective("decisions") * 0.15 for p in on]))

    def _update_pressure(self, minute, sd, match_end):
        time_left = (match_end - minute) / match_end
        imp = self.importance
        fav = self.teams[0].elo - self.teams[1].elo
        if getattr(self, "_pressure_override", None) is not None:
            # v8.9: manual pressure slider pins the baseline
            self.pressure[0] = np.clip(self._pressure_override, 0.01, 0.99)
            self.pressure[1] = np.clip(self._pressure_override, 0.01, 0.99)
        else:
            # favourites feel expectation; underdogs feel the chase
            self.pressure[0] = np.clip(0.30 + imp * 0.35 - fav * 0.0006 + time_left * 0.25, 0.15, 0.95)
            self.pressure[1] = np.clip(0.30 + imp * 0.35 + fav * 0.0006 + time_left * 0.25, 0.15, 0.95)
        if sd > 0:
            self.pressure[1] = min(0.95, self.pressure[1] + 0.12)  # chasing team stressed
        elif sd < 0:
            self.pressure[0] = min(0.95, self.pressure[0] + 0.12)
        elif abs(sd) == 0 and time_left < 0.25:
            # 0-0 tight at the death raises the temperature
            self.pressure[0] = min(0.95, self.pressure[0] + 0.10)
            self.pressure[1] = min(0.95, self.pressure[1] + 0.10)

    def _update_time_mgmt(self, minute, sd, match_end):
        time_left = match_end - minute
        for i in (0, 1):
            lead = sd if i == 0 else -sd
            t = 1.0
            if minute > 60 and time_left < 35:
                if lead >= 2:
                    t = 0.78  # comfortable - manage the game down
                elif lead >= 1:
                    t = 0.86  # protect the lead, kill the game
                elif lead == 0 and self.importance > 0.6 and minute > 75:
                    t = 0.90  # nervous, cautious in a tight big game
                elif lead == 0:
                    t = 1.02  # level - a hint more intent
                elif lead <= -2:
                    t = 1.30  # chasing - rush it
                elif lead <= -1:
                    t = 1.15  # behind - push for the equaliser
            self.time_mgmt[i] = t

    # ------------------------------------------------------------------
    # HALF-TIME TEAM TALK & SECOND-HALF RESHAPING (v8.0)
    # ------------------------------------------------------------------

    def _half_time_talk(self, team_idx, ht_diff, kickoff_minute, insert_at=None):
        """v8.0: managers reset their instructions at the break based on the
        half-time scoreline. A side behind shifts to a pushed-up 2H shape for
        the first ~20 minutes; a side ahead tightens up. The plan has a
        duration so it gradually fades back to reactive managing.
        """
        team = self.teams[team_idx]
        if not hasattr(team, "tactical_state"):
            return
        ts = team.tactical_state
        # coaches re-evaluate the whole shape at the break
        ts["has_adapted_lead"] = False
        ts["has_adapted_trail"] = False
        ts["shape_phase"] = "balanced"

        if ht_diff <= -2:
            ts["2h_plan"] = _pick("TEAM_TALK_DESPERATE", t=team.name)
            ts["2h_mentality"] = "Attacking"
            ts["2h_until"] = kickoff_minute + 24
            team.morale += 0.10
        elif ht_diff <= -1:
            ts["2h_plan"] = _pick("TEAM_TALK_CHASING", t=team.name)
            ts["2h_mentality"] = "Positive"
            ts["2h_until"] = kickoff_minute + 18
            team.morale += 0.05
        elif ht_diff >= 3:
            ts["2h_plan"] = _pick("TEAM_TALK_SMASHING", t=team.name)
            ts["2h_mentality"] = "Balanced"
            ts["2h_until"] = kickoff_minute + 30
        elif ht_diff >= 1:
            ts["2h_plan"] = _pick("TEAM_TALK_AHEAD", t=team.name)
            ts["2h_mentality"] = "Cautious"
            ts["2h_until"] = kickoff_minute + 12
            team.morale += 0.02
        else:
            ts["2h_plan"] = _pick("TEAM_TALK_LEVEL", t=team.name)
            ts["2h_mentality"] = "Balanced"
            ts["2h_until"] = kickoff_minute + 8

        self._add_event(kickoff_minute, ts["2h_plan"], key=False,
                        insert_at=insert_at)
        self._ht_talk_log.append((team_idx, ht_diff, ts["2h_plan"]))

    def _apply_half_time_plan(self, team, minute):
        """While a 2H talk plan is live it overrides the adaptive mentality."""
        ts = team.tactical_state
        if not ts.get("2h_mentality"):
            return
        if minute <= ts.get("2h_until", 0):
            ts["current_mentality"] = ts["2h_mentality"]
        elif ts.pop("2h_mentality", None) is not None:
            # plan expired - the team drifts back to game-state managing
            ts["current_mentality"] = "Balanced"
        return

    # ------------------------------------------------------------------
    # CONTINUOUS GAME-STATE PRESSURE (v9.8)
    # ------------------------------------------------------------------
    # Real teams don't just have an xG value - their chance creation, possession
    # style, defensive shape, and risk tolerance all shift continuously based on
    # score, time, importance, and red cards. This method returns a per-team
    # pressure value [0, 1] that drives:
    #   - passing risk (safe vs progressive)
    #   - shot selection (quality vs volume)
    #   - defensive line height / pressing intensity
    #   - tactical foul likelihood
    #   - time wasting
    #   - substitution urgency
    # ------------------------------------------------------------------

    def _game_state_pressure(self, team_idx, minute, match_end):
        """Returns (offensive_pressure, defensive_vulnerability) for team_idx.
        Both in [0, 1]. High offensive_pressure = more risk, more shots, higher line.
        High defensive_vulnerability = more space conceded, more counter-attacks.
        """
        sd = self.goals[0] - self.goals[1]
        my_lead = sd if team_idx == 0 else -sd
        opp_lead = -my_lead
        time_left = max(0.0, (match_end - minute) / match_end)

        # v10.0 calibration: score-state pressure, time-ramped so it reads
        # like a real match.  The gate is 0 before the hour and 1 from ~80'.
        # Early on nothing is decided, so teams stay balanced; after the hour
        # the trailing side forces the issue while the leading side banks the
        # lead (drops bus, concedes no space, strikes on the counter).  The old
        # constants pushed 0.60+ chasing pressure from minute one, which kept
        # re-leveling single-goal leads and bloated the draw rate to 35-40%.
        gate = min(1.0, max(0.0, (minute - 50.0) / 30.0))
        if my_lead >= 2:
            off_pressure = 0.30 - 0.05 * gate
            def_vuln = 0.22 - 0.04 * gate
        elif my_lead == 1:
            off_pressure = 0.40 - 0.06 * gate
            def_vuln = 0.30 - 0.05 * gate
        elif my_lead == 0:
            off_pressure = 0.52 + 0.10 * gate
            def_vuln = 0.42 + 0.08 * gate
        elif my_lead == -1:
            off_pressure = 0.55 + 0.15 * gate
            def_vuln = 0.48 + 0.12 * gate
        elif my_lead == -2:
            off_pressure = 0.60 + 0.16 * gate
            def_vuln = 0.56 + 0.12 * gate
        else:
            off_pressure = 0.66 + 0.14 * gate
            def_vuln = 0.62 + 0.10 * gate

        # importance gives matters-of-the-game's edge in both boxes
        off_pressure += self.importance * 0.1
        def_vuln += self.importance * 0.05

        # Red card modifiers
        shooters_n = len(self.teams[team_idx].on_pitch())
        if shooters_n < 11:
            off_pressure *= 0.7
            def_vuln = min(0.95, def_vuln * 1.2)
        elif len(self.teams[1 - team_idx].on_pitch()) < 11:
            off_pressure = min(0.95, off_pressure * 1.15)
            def_vuln *= 0.8

        # Late-game urgency (last 15 minutes) - v10.0: the ramps above already
        # carry the chase-and-bank shape, so just lean a touch more on the side
        # that still needs a goal in stoppage time.
        if minute > 78 and my_lead < 0:
            off_pressure = min(0.92, off_pressure + 0.06)
            def_vuln = min(0.92, def_vuln + 0.05)

        return float(np.clip(off_pressure, 0.15, 0.9)), float(np.clip(def_vuln, 0.15, 0.9))

    # ------------------------------------------------------------------
    # MOMENTUM WAVES & PLAY NARRATION (v6.8)
    # ------------------------------------------------------------------

    def _momentum_shift(self, idx, delta, threat=1.0):
        """Apply a momentum change for team idx and narrate big swings.

        v8.3: `threat` weights how dangerous the moment was (a 0.6 xG chance
        moves the needle far more than a speculative pot-shot), matching real
        momentum feeds that are driven by xG / box entries / sustained attacks.
        """
        if not self.teams:
            return
        team = self.teams[idx]
        opp = self.teams[1 - idx]
        d = float(delta) * threat
        self._mom_threat[idx] += d
        team.momentum = float(np.clip(team.momentum + d, -0.5, 0.5))
        diff = team.momentum - opp.momentum
        if self.importance > 0.2 and random.random() < 0.30:
            if diff >= 0.22 and team.momentum > 0.10 and self._wave_note_done != idx:
                self._add_event(self.current_minute, _pick("MOMENTUM_SHIFT", t=team.name, o=opp.name), key=False)
                self._wave_note_done = idx
            elif diff <= -0.22 and opp.momentum > 0.10 and self._wave_note_done != 1 - idx:
                self._add_event(self.current_minute, _pick("MOMENTUM_SHIFT", t=opp.name, o=team.name), key=False)
                self._wave_note_done = 1 - idx

    def _momentum_decay(self, dt=0.55):
        """Recency-weighted decay (v8.3): momentum fades exponentially with a
        ~3-minute half-life - the same sliding-window weighting real providers
        apply (recent events dominate; old spikes wash out)."""
        f = math.exp(-dt / 3.0)
        for i in (0, 1):
            self._mom_threat[i] *= f
            self.teams[i].momentum = float(np.clip(self._mom_threat[i], -0.5, 0.5))
            # v7.3: fresh legs fade over ~8 minutes of play
            if self._sub_boost[i] > 0:
                self._sub_boost[i] = max(0.0, self._sub_boost[i] - 0.06)

    def _update_momentum_wave(self, minute):
        """Start / sustain / end a wave of pressure for the side on top.

        v8.3: hysteresis-based like real game-phases - a wave persists while the
        tilt holds (it is not cut off by an arbitrary timer), it flips when the
        other side takes over decisively, and it only casts when dominance
        genuinely collapses.
        """
        self.momentum_trace.append((int(round(minute)),
                                    round(self.teams[0].momentum, 3),
                                    round(self.teams[1].momentum, 3)))
        diff = self.teams[0].momentum - self.teams[1].momentum
        if self.momentum_wave:
            wave = self.momentum_wave
            if abs(diff) < 0.10 or minute >= wave["until"]:
                team = self.teams[wave["team"]]
                opp = self.teams[1 - wave["team"]]
                self._add_event(int(minute), _pick("MOMENTUM_WAVE_END", t=team.name, o=opp.name), key=False)
                self.momentum_waves_log.append((int(round(wave["start"])), int(round(minute)), wave["team"]))
                self.momentum_wave = None
                # v11.5: shorter cooldown - a goal right after a wave used to
                # miss the next wave and the pressure read as a dead spell.
                self.wave_cooldown_until = minute + random.uniform(2, 4)
            else:
                # a decisive takeover flips the wave to the other side
                new_team = 0 if diff > 0 else 1
                if new_team != wave["team"] and abs(diff) >= 0.26:
                    self.momentum_waves_log.append((int(round(wave["start"])), int(round(minute)), wave["team"]))
                    self.momentum_wave = {"team": new_team, "start": minute,
                                          "until": minute + random.uniform(5, 10)}
                    self.wave_count += 1
                    self._add_event(int(minute), _pick("MOMENTUM_WAVE_START",
                                                       t=self.teams[new_team].name,
                                                       o=self.teams[1 - new_team].name), key=False)
                elif random.random() < 0.045 and self._narration_budget > 0:
                    self._add_event(int(minute), _pick("MOMENTUM_WAVE_ACTIVE",
                                                       t=self.teams[wave["team"]].name,
                                                       o=self.teams[1 - wave["team"]].name), key=False)
                    self._narration_budget -= 1
            return
        if minute < self.wave_cooldown_until:
            return
        # v11.5: 0.20 catches sustained pressure that 0.22 missed, especially
        # right after a goal, without turning every shot into a wave.
        if abs(diff) < 0.20:
            return
        w_team = 0 if diff > 0 else 1
        team = self.teams[w_team]
        opp = self.teams[1 - w_team]
        self.momentum_wave = {"team": w_team, "start": minute, "until": minute + random.uniform(5, 10)}
        self.wave_count += 1
        self._add_event(int(minute), _pick("MOMENTUM_WAVE_START", t=team.name, o=opp.name), key=False)

    def _wave_factor(self, team_idx, attr):
        """Multipliers for the side riding a wave vs the side absorbing it.

        v8.3: intensity scales continuously with how dominant the tilt is -
        a narrow edge is a light nudge, a storm is the full boost.
        """
        if not self.momentum_wave:
            return 1.0
        diff = self.teams[0].momentum - self.teams[1].momentum
        strength = float(min(1.25, abs(diff) / 0.20))
        riding = {"shot": 1.10, "risk": 1.12, "tempo": 1.10, "press": 1.15,
                  "scramble": 1.10, "shape": 0.85}
        absorb = {"shot": 0.94, "risk": 0.92, "tempo": 0.94, "press": 0.90,
                  "scramble": 0.95, "shape": 1.10}
        if self.momentum_wave["team"] == team_idx:
            base = riding[attr]
            return 1.0 + (base - 1.0) * strength
        base = absorb[attr]
        return 1.0 - (1.0 - base) * strength

    def _narrate_play(self, minute, team, opponent, phase, start=False, end=False,
                      passer=None, target=None):
        """Emit a full-play narration line (capped by the narration budget)."""
        if self._narration_budget <= 0:
            return
        t = team.name
        o = opponent.name
        if start:
            if phase == "FINAL_THIRD":
                # v10.3: a side down a man is not "circling the box / pinning
                # them in" at full tilt - it defends in numbers and attacks
                # sparingly, so it gets the neutral start lines instead.
                if len(team.on_pitch()) < 11:
                    line = _pick("PLAY_START", t=t, o=o)
                else:
                    line = _pick("PLAY_START_FINAL", t=t, o=o)
            elif phase == "COUNTER":
                line = _pick("PLAY_COUNTER", t=t, o=o)
            elif phase == "TRANSITION":
                line = _pick("PLAY_TRANSITION", t=t, o=o)
            else:
                line = _pick("PLAY_START", t=t, o=o)
        elif end:
            line = _pick("PLAY_END", t=t, o=o)
        else:
            if not passer or not target:
                return
            line = _pick("BUILDUP", p=passer.name, q=target.name, t=t, o=o)
        if not line:
            return
        self._add_event(minute, line, key=False)
        self._narration_budget -= 1

    # ------------------------------------------------------------------
    # INJURIES (v7.0)
    # ------------------------------------------------------------------

    def _injury_minute(self, minute):
        """v12.4: the injury list must show the same minute as the commentary.

        _add_event prints first-half stoppage time as 45', so an injury at
        45'40" used to read 46' in the list and 45' in the text.
        """
        m = int(round(minute))
        if m == 46 and minute <= 46.0 and not getattr(self, "second_half_kickoff", False):
            m = 45
        return m

    def _check_injury(self, team, player, minute, force_p=0.0, knocks=True):
        """Roll for an injury on a heavy challenge / foul / fatigue dip.

        Returns True when a (serious) injury is recorded. Minor knocks just
        set `minor_knock` so the player plays on at reduced effect. v8.0:
        recurrence risk - a player who has been out before is more fragile,
        and fatigue from overuse (career minutes this competition) raises the
        odds.
        """
        if player is None:
            return False
        if player.is_injured:
            return False
        risk = player.injury_prone + force_p
        # a fully-overloaded player is at greater physical risk
        if player.stamina < 38:
            risk += 0.015
        if player.tournament_stamina < 45:
            risk += 0.008
        # coming straight back from a layoff: fragile, managed minutes
        if player.returning > 0:
            risk += 0.012
        if team.tactical_state.get("shape_phase") == "push":
            risk += 0.004
        if random.random() > risk:
            return False
        if random.random() < 0.30:
            # serious: forces substitution, weeks on the sidelines
            player.is_injured = True
            player.matches_out = random.randint(2, 5)
            player.minor_knock = int(round(minute))
            player.career_injuries += 1
            self.injuries.append((self._injury_minute(minute), team.name, player.name, "serious"))
            self._add_event(minute, _pick("INJURY_SERIOUS", p=player.name, t=team.name), key=False)
            # v7.3: the manager is forced into an immediate change - it plays out
            # live. Still counts toward max_subs: if all changes are used the
            # stricken player plays on.
            bench = team.bench()
            on_names = {e[2] for e in team.subs_events}
            if player.position == "GK":
                cands = [b for b in bench if b.position == "GK" and b.name not in on_names]
            else:
                cands = [b for b in bench if b.position == player.position and b.name not in on_names]
                if not cands:
                    # v9.0: an outfield injury is never replaced by a keeper -
                    # the replacement must be outfield. A like-for-like swap is
                    # preferred, then the best remaining outfielder.
                    cands = [b for b in bench if b.position != "GK" and b.name not in on_names]
            if cands and team.subs_used < team.max_subs:
                rep = max(cands, key=lambda b: b.rating)
                team.subs_events.append((int(round(minute)), player.name, rep.name))
                team.subs_used += 1
                self.substitutions.append((int(round(minute)), player.name, rep.name))
                self._sub_boost[0 if team is self.teams[0] else 1] = 1.0
                # v11.1: injury path - the injured man is the one coming off.
                self._add_event(minute, _pick("SUB_INJURY", p=player.name,
                                              t=team.name, n=rep.name), key=True)
            else:
                # v11.5: tell the truth - no subs left is different from no
                # fit outfield replacement on the bench.
                if team.subs_used >= team.max_subs:
                    line = _pick("INJURY_PLAY_ON", p=player.name, t=team.name)
                else:
                    line = _pick("INJURY_NO_COVER", p=player.name, t=team.name)
                self._add_event(minute, line, key=True)
            return True
        if knocks:
            # minor: plays on but visibly hampered
            player.minor_knock = int(round(minute))
            player.niggles += 1
            self.injuries.append((self._injury_minute(minute), team.name, player.name, "minor"))
            self._add_event(minute, _pick("INJURY_MINOR", p=player.name, t=team.name), key=False)
            if random.random() < 0.35:
                self._add_event(minute, _pick("INJURY_RECOVER", p=player.name, t=team.name), key=False)
                player.minor_knock = 0
        return False

    # ------------------------------------------------------------------
    # WEATHER, VENUE & MATCHUPS (v7.0)
    # ------------------------------------------------------------------

    def _setup_conditions(self, stage, team1, team2):
        """Roll weather, venue, derby flavour and store their modifiers."""
        roll = random.random()
        if roll < 0.55:
            self.weather = "Clear"
        elif roll < 0.75:
            self.weather = "Rain"
        elif roll < 0.88:
            self.weather = "Wind"
        elif roll < 0.97:
            self.weather = "Heat"
        else:
            self.weather = "Snow"

        wmods = {"Clear": {}, "Rain": {}, "Wind": {}, "Heat": {}, "Snow": {}}
        if self.weather == "Rain":
            wmods = {"pass_acc": 0.92, "shot": 0.93, "tempo": 0.95,
                     "foul": 1.15, "injury": 0.004}
        elif self.weather == "Wind":
            wmods = {"long_ball": 0.90, "cross": 0.88, "shot": 0.96,
                     "tempo": 0.97, "injury": 0.001}
        elif self.weather == "Heat":
            wmods = {"stamina": 0.90, "tempo": 0.90, "shot": 0.97,
                     "injury": 0.002}
        elif self.weather == "Snow":
            wmods = {"pass_acc": 0.90, "dribble": 0.90, "shot": 0.92,
                     "tempo": 0.92, "injury": 0.004}
        self.weather_mods = wmods

        self.neutral_venue = (stage != "Group Stage") or random.random() < 0.15
        c1 = getattr(team1, "city", None)
        c2 = getattr(team2, "city", None)
        self.derby = bool(c1 and c2 and c1 == c2) and random.random() < 0.6
        self._setup_atmosphere(stage, team1, team2)

    def _setup_atmosphere(self, stage, team1, team2):
        """v8.0: crowd, occasion and atmosphere flavour. Bigger stakes and bigger
        clubs pull bigger gates; the occasion colours the opening narration.
        """
        base_cap = max(getattr(team1, "capacity", 0), getattr(team2, "capacity", 0))
        venue_caps = {"Group Stage": 46000, "Round of 16": 52000,
                      "Quarter-final": 58000, "Semi-final": 68000, "Final": 82000}
        # v12.4: a neutral venue is not either side's home ground, so the host
        # tournament's capacity sets the gate. A World Cup Final used to draw
        # the home side's ~42k instead of a full tournament stadium. It makes
        # the same single random draw as before, so the match stream is
        # unchanged for sides with no stadium of their own.
        if self.neutral_venue or base_cap <= 0:
            # v10.x: national sides have no club stadium - the host nation's
            # tournament venues scale with the occasion instead of a flat 15k,
            # so a group dead rubber and the final no longer share a 12k gate.
            base_cap = venue_caps.get(stage, 56000) + int(random.gauss(0, 4000))
        fill = np.clip(0.72 + self.importance * 0.18 + self.derby * 0.06 -
                       np.abs(team1.elo - team2.elo) * 0.00006, 0.55, 1.0)
        self.attendance = int(base_cap * fill * np.clip(stats.norm.rvs(1.0, 0.05), 0.85, 1.1))

        gap = abs(team1.elo - team2.elo)
        occasions = []
        if self.derby:
            occasions.append("derby")
        if self.importance >= 0.8:
            occasions.append("showpiece")
        elif self.importance >= 0.6:
            occasions.append("high-stakes")
        if self.importance > 0.2 and gap <= 30 and random.random() < 0.6:
            occasions.append("grudge match")
        if gap >= 120:
            occasions.append("mismatch on paper")
        if self.importance <= 0.45 and random.random() < 0.5:
            occasions.append("dead rubber")
        self.occasion = random.choice(occasions) if occasions else None

        # v8.1: the stage bites - occasion + crowd now roll into real forces
        # (they were pure flavour in v8.0; now they load the pressure gauge)
        self.crowd_fill = float(np.clip(fill, 0.55, 1.0))
        self.stage_factors = self._stage_factors()

    def _stage_factors(self):
        """v8.1: turn the rolled occasion and crowd into match-play mods.

        Derbies and grudge matches boil over with fouls; showpieces and
        high-stakes ties crank the tension; dead rubbers and mismatches go
        flat. A full house lifts the side playing at home and gnaws at the
        visitors' composure.
        """
        occ = self.occasion or ""
        f = {"foul_mult": 1.0, "nerves_mult": 1.0,
             "crowd_home": 1.0, "crowd_away": 1.0}
        if occ == "derby":
            f["foul_mult"] = 1.25
            f["nerves_mult"] = 1.10
        elif occ == "grudge match":
            f["foul_mult"] = 1.12
            f["nerves_mult"] = 1.06
        elif occ == "showpiece":
            f["nerves_mult"] = 1.18
        elif occ == "high-stakes":
            f["nerves_mult"] = 1.12
        elif occ == "dead rubber":
            f["foul_mult"] = 0.92
            f["nerves_mult"] = 0.80
        elif occ == "mismatch on paper":
            f["nerves_mult"] = 0.88  # underdog plays free; favourite can coast
        fill = self.crowd_fill
        # centred so average crowd ~ neutral 1.0 (no systematic home inflation)
        f["crowd_home"] = 0.85 + 0.18 * fill
        f["crowd_away"] = 1.05 - 0.06 * fill
        return f

    def _occasion_narration(self):
        """v8.1: kickoff line that sells the occasion (used mainly for keys)."""
        occ = self.occasion
        if occ == "showpiece":
            esc = self.importance
            if esc >= 0.95:
                return _pick("OCCASION_FINAL")
            return _pick("OCCASION_SHOWPIECE")
        if occ == "high-stakes":
            return _pick("OCCASION_HIGH_STAKES")
        if occ == "grudge match":
            return _pick("OCCASION_GRUDGE")
        if occ == "mismatch on paper":
            return _pick("OCCASION_MISMATCH")
        if occ == "dead rubber":
            return _pick("OCCASION_DEAD_RUBBER")
        return ""

    def _style_matchup(self, team, opp):
        """Style-vs-style matchup: a modifier map used inside possessions.

        Returns a dict with attack_vs_defence adjustments and a press bonus
        when one side's press keys on the other's weakness.
        """
        a = team.style if hasattr(team, "style") else "balanced"
        d = opp.style if hasattr(opp, "style") else "balanced"
        gap = abs(getattr(team, "elo", 1500) - getattr(opp, "elo", 1500))
        # v10.x: the default style pair gets a strength-aware label so a
        # 150+ Elo mismatch doesn't read as "Even match-up" next to the
        # underdog intro. Directional per team.
        if gap >= 150:
            default_label = ("Firm favourites on paper" if team.elo > opp.elo
                             else "Big underdogs on paper")
        elif gap >= 60:
            default_label = ("Slight favourites on paper" if team.elo > opp.elo
                             else "Slight underdogs on paper")
        else:
            default_label = "Even match-up"
        m = {"pass_mod": 1.0, "tempo_mod": 1.0, "press_bonus": 0.0,
             "shape_mod": 1.0, "label": default_label}
        if a == "possession" and d == "possession":
            m = {"pass_mod": 1.10, "tempo_mod": 0.95, "press_bonus": 0.08,
                 "shape_mod": 0.95, "label": "Midfield chess match"}
        elif a == "direct" and d == "possession":
            m = {"pass_mod": 1.05, "tempo_mod": 1.05, "press_bonus": 0.06,
                 "shape_mod": 1.02, "label": "Directness vs control"}
        elif a == "possession" and d == "direct":
            m = {"pass_mod": 0.98, "tempo_mod": 0.97, "press_bonus": 0.04,
                 "shape_mod": 1.00, "label": "Patience vs the long ball"}
        elif a == "counter" and d == "possession":
            m = {"pass_mod": 1.08, "tempo_mod": 1.10, "press_bonus": 0.10,
                 "shape_mod": 1.05, "label": "Counter-press targets the build-up"}
        elif a == "gegenpress" and d == "possession":
            m = {"pass_mod": 1.02, "tempo_mod": 1.10, "press_bonus": 0.12,
                 "shape_mod": 1.03, "label": "Press vs the build-up"}
        elif a == "possession" and d == "gegenpress":
            m = {"pass_mod": 0.96, "tempo_mod": 0.95, "press_bonus": 0.04,
                 "shape_mod": 0.98, "label": "Control under pressure"}
        elif a == "gegenpress" and d == "direct":
            m = {"pass_mod": 1.03, "tempo_mod": 1.08, "press_bonus": 0.08,
                 "shape_mod": 1.02, "label": "Press vs the long ball"}
        elif a == "direct" and d == "gegenpress":
            m = {"pass_mod": 1.00, "tempo_mod": 1.05, "press_bonus": 0.06,
                 "shape_mod": 1.00, "label": "Directness vs the press"}
        elif a == "gegenpress" and d == "gegenpress":
            m = {"pass_mod": 1.00, "tempo_mod": 1.12, "press_bonus": 0.10,
                 "shape_mod": 1.00, "label": "Press vs press"}
        elif a == "gegenpress" and d == "balanced":
            m = {"pass_mod": 1.02, "tempo_mod": 1.06, "press_bonus": 0.07,
                 "shape_mod": 1.01, "label": "Press vs the settled shape"}
        elif a == "balanced" and d == "gegenpress":
            m = {"pass_mod": 0.98, "tempo_mod": 0.98, "press_bonus": 0.03,
                 "shape_mod": 0.99, "label": "Settled vs the press"}
        return m

    def _apply_weather_mods(self, team_idx, attr, value):
        """Scale an engine quantity by the active weather modifier."""
        if not self.weather_mods:
            return value
        m = self.weather_mods.get(attr)
        if m is None:
            return value
        return value * m

    # ------------------------------------------------------------------
    # STOPPAGE TIME (v7.0)
    # ------------------------------------------------------------------

    def _stoppage_from_events(self):
        """Realistic added time driven by goals, cards, injuries, subs and VAR."""
        goals = sum(len(t) for t in self.goal_times)
        cards = sum(self.cards)
        injs = len(self.injuries)
        subs = len(getattr(self, "substitutions", []))
        var = len(getattr(self, "var_checks", []))
        minutes = 1.5 + goals * 0.5 + cards * 0.25 + injs * 0.6 + subs * 0.1 + var * 0.2
        minutes += random.uniform(0, 0.8)
        # v7.5: modern added time is routinely 5-7 minutes (extra-long stoppages)
        return int(round(min(7.0, minutes)))

    def _announce_stoppage(self, minute):
        """Recompute second-half added time and extend the match."""
        if self._stoppage_computed:
            return 0
        stoppage2 = self._stoppage_from_events()
        self._stoppage_computed = True
        old_end = self.match_end
        self.match_end = max(old_end, 90 + stoppage2)
        # v11.4: the announced second-half total must equal the clock.  The
        # recomputed figure could be smaller than the pre-rolled one, so the
        # display said "90+3" while play ran to 94.
        self.stoppage[1] = self.match_end - 90
        extra = self.match_end - old_end
        self.max_poss += int(max(0, extra) * 2.0)
        self._add_event(minute, _pick("STOPPAGE", x=self.stoppage[1]), key=False)
        return extra

    # ------------------------------------------------------------------
    # VAR / OFFSIDE (v7.0)
    # ------------------------------------------------------------------

    def _var_check(self, team_idx, minute, is_penalty=False):
        """Roll a VAR check. Returns (on_field_review, disallowed).
        ~85% of goals draw at least a silent check; only ~20% of those become
        formal on-field reviews, of which ~30% disallow the goal (v7.1).
        v8.5: silent checks are NOT logged as reviews - real broadcasts only
        show the formal on-field reviews (~0.5/game), not every glance at the
        monitor. v9.3: printing is deferred to the caller so the broadcast
        order reads GOAL! -> "VAR check" -> "goal stands"/"disallowed"."""
        if is_penalty:
            return (False, False)
        # v9.2: toward ~0.5 formal reviews per game (real broadcast rate).
        if random.random() > 0.90:
            return (False, False)
        if random.random() < 0.20:
            if random.random() < 0.70:
                return (True, False)
            return (True, True)
        return (False, False)

    # ------------------------------------------------------------------
    # GEGENPRESS (v7.0)
    # ------------------------------------------------------------------

    def _maybe_gegenpress(self, team_idx, minute, ball_state):
        """After losing the ball, a pressing side tries to win it back fast."""
        if self._gegenpress_override is not None:
            return None
        if minute < self._gegenpress_cooldown:
            return None
        if ball_state not in ("LOOSE", "SECOND_BALL", "REBOUND", None):
            return None
        team = self.teams[team_idx]
        opp = self.teams[1 - team_idx]
        style = team.style if hasattr(team, "style") else "balanced"
        press_prob = {"counter": 0.10, "direct": 0.04, "possession": 0.09,
                      "balanced": 0.06, "gegenpress": 0.20}.get(style, 0.06)
        press_prob *= self._wave_factor(team_idx, "press")
        if opp.tactical_state.get("shape_phase") in ("low", "deep"):
            press_prob *= 1.3
        if random.random() > press_prob:
            return None
        if not stats.bernoulli.rvs(0.32):
            return None
        self._gegenpress_cooldown = minute + random.uniform(3.5, 7.5)
        # v8.4: a coordinated press is a bet, not a guaranteed interception.
        # The pressing side still has to win the tackle - otherwise the "pressed"
        # side simply carries the ball through the trap and out. Reward the
        # press when the opposition's ball-playing quality is weak, punish it
        # when they have dwellers who can find an escape.
        carry_quality = 0.50 + (opp.get_technical_avg() - 50.0) * 0.006
        win_p = np.clip(0.45 + (team.get_technical_avg() - opp.get_technical_avg()) * 0.006
                        + (0.5 - carry_quality) * 0.3, 0.25, 0.75)
        if stats.bernoulli.rvs(win_p):
            # v12.3: a press win is a start, not a reward.  The winning side
            # gets the first chance to break on the next spell.
            self._press_regain = team_idx
            self._add_event(minute, _pick("GEGENPRESS", t=team.name, o=opp.name), key=False)
            return {"team": team_idx}
        # the trap failed: the ball-side team plays out cleanly with the space
        # the press just vacated - tempo threat, but the attacking side keeps it
        self._add_event(minute, _pick("PRESS_BROKEN", t=opp.name, o=team.name), key=False)
        return {"team": 1 - team_idx}

    # ------------------------------------------------------------------
    # POST-MATCH FORM (v7.0)
    # ------------------------------------------------------------------

    def _update_forms(self):
        """Cross-match form: winners climb, losers drop (bounded). v8.0: streaks
        persist at team level and individual goal contributions fire personal
        runs so scorers get hot and the rest of the side rides the result."""
        for i in (0, 1):
            team = self.teams[i]
            gd = self.goals[i] - self.goals[1 - i]
            goals_scored = self.goals[i]
            goals_conceded = self.goals[1 - i]
            if gd > 0:
                team.form_streak = min(5, team.form_streak + 1)
                team.win_streak += 1
                team.loss_streak = 0
                team.last_result = "win"
                team_mod = 0.35
            elif gd < 0:
                team.form_streak = max(-5, team.form_streak - 1)
                team.loss_streak += 1
                team.win_streak = 0
                team.last_result = "loss"
                team_mod = -0.35
            else:
                team.win_streak = 0
                team.loss_streak = 0
                team.last_result = "draw"
                team_mod = 0.0

            personal = {}
            for gs in team.goal_summary:
                m, pname, is_pen, is_og, a_name, is_sub = _parse_goal_entry(gs)
                personal.setdefault(pname, 0.0)
                personal[pname] += 0.45
                if a_name:
                    personal.setdefault(a_name, 0.0)
                    personal[a_name] += 0.25
            # defenders bank a clean sheet as a small boost
            if goals_conceded == 0 and goals_scored >= 0:
                for p in team.players:
                    if p.position in ("GK", "CB", "LB", "RB"):
                        personal[p.name] = personal.get(p.name, 0.0) + 0.10

            for p in team.players:
                if gd == 0:
                    p.form = float(np.clip(p.form * 0.85 + personal.get(p.name, 0.0), -3, 3))
                else:
                    p.form = float(np.clip(p.form + team_mod + personal.get(p.name, 0.0), -3, 3))
                if p.form >= 2.0:
                    p.hot_streak += 1
                elif p.form <= -2.0:
                    p.hot_streak = max(0, p.hot_streak - 1)
                else:
                    p.hot_streak = max(0, p.hot_streak - 1)

    def _clutch_score(self, team):
        """How well a team's personalities handle the big moments."""
        on = team.on_pitch()
        if not on:
            return 0.5
        top = sorted(on, key=lambda p: p.rating, reverse=True)[:5]
        return float(np.mean([0.4 + 0.6 * p.clutch for p in top]))

    def _clutch_mod(self, team_idx):
        """Late-game multiplier for the side that rises to the moment."""
        if not self.current_minute or self.importance < 0.4:
            return 1.0
        if self.current_minute < 75:
            return 1.0
        diff = self.goals[team_idx] - self.goals[1 - team_idx]
        if abs(diff) >= 2:
            return 1.0
        score = self._clutch_score(self.teams[team_idx])
        return 1.0 + (score - 0.5) * 0.12

    def _mental_fatigue(self, team, minute, match_end):
        """1.0 fresh decision-making -> lower later in the game as heads tire."""
        on = team.on_pitch()
        if not on:
            return 1.0
        phys = float(np.mean([p.fatigue_factor() for p in on]))
        t = np.clip(minute / max(match_end, 1), 0.0, 1.0)
        return float(np.clip(1.0 - (1.0 - phys) * 0.55 - t * 0.22, 0.35, 1.0))

    def _tactical_foul_chance(self, minute, phase, def_idx, att_idx, carrier):
        if phase not in ("TRANSITION", "COUNTER"):
            return None
        if carrier is None or self._position_distance(carrier) > 0.55:
            return None
        defender = self.teams[def_idx]
        lead = self.goals[def_idx] - self.goals[att_idx]
        if lead < -1:
            return None
        p = (0.0400 + defender.aggression * 0.007) * (1.30 - self.referee_strictness)
        if lead >= 1:
            p *= 1.40
        if lead == 0 and self.importance > 0.6:
            p *= 1.20
        p *= 1.0 + max(0.0, (minute - 60) / 30.0)
        p *= 0.6 + self.importance

        # v9.8: game-state pressure influences tactical fouls
        # Leading teams foul to break momentum; trailing teams foul out of desperation
        gs_off, gs_def = self._game_state_pressure(def_idx, minute, self.match_end)
        if gs_off > 0.7:  # trailing team defending
            p *= 1.25
        elif gs_off < 0.3:  # leading team defending
            p *= 1.15

        return min(p, 0.25)

    def _update_shapes(self, team1, team2, sd, team1_has_poss):
        self._shape_team(team1, team1_has_poss, sd)
        self._shape_team(team2, not team1_has_poss, -sd)

    def _shape_team(self, team, has_ball, sd):
        ts = team.tactical_state if hasattr(team, 'tactical_state') else None
        if ts is None:
            return
        ment = ts.get("current_mentality", team.mentality)
        team_idx = 0 if team == self.teams[0] else 1
        gs_off, gs_def = self._game_state_pressure(team_idx, self.current_minute, self.match_end)

        if has_ball:
            if ment in ("Attacking", "Very Attacking", "Gamble") or gs_off > 0.7:
                ts["shape_phase"] = "push"
            elif ment == "Positive" or gs_off > 0.5:
                ts["shape_phase"] = "attack"
            else:
                ts["shape_phase"] = "balanced"
        else:
            # Defensive shape influenced by game-state pressure
            # High defensive vulnerability = high line, aggressive pressing
            # Low defensive vulnerability = low block, compact
            if ment == "Bus Parked" or gs_def < 0.25:
                ts["shape_phase"] = "low_block"
            elif ment in ("Cautious", "Settle") and sd >= 1 and gs_def < 0.4:
                ts["shape_phase"] = "low_block"
            elif ment in ("Attacking", "Very Attacking", "Gamble") or gs_def > 0.6:
                ts["shape_phase"] = "high"
            elif gs_def > 0.45:
                ts["shape_phase"] = "high"
            else:
                ts["shape_phase"] = "compact"

    def _resolve_ball_state(self, team1, team2, minute, form1, motiv1, form2, motiv2,
                            stage_mod, red1, red1_min, red2, red2_min):
        """Resolve a pending loose ball / rebound / second ball / deflection."""
        bs = self.pending_ball_state
        self.pending_ball_state = None
        self.ball_states[bs] += 1

        if bs == "DEFLECTION":
            if random.random() < 0.5:
                att_idx = self._last_attacker
                team = self.teams[att_idx]
                opp = self.teams[1 - att_idx]
                fm = (form1, motiv1, red1, red1_min) if att_idx == 0 else (form2, motiv2, red2, red2_min)
                self._add_event(minute, _pick("BALL_STATE_DEFLECTION", t=team.name, o=opp.name), key=False)
                self._simulate_corner(team, opp, att_idx, minute, fm[0], fm[1],
                                      stage_mod, fm[2], fm[3], "FINAL_THIRD")
                return att_idx
            bs = "LOOSE"

        s1 = self._team_scramble_score(team1)
        s2 = self._team_scramble_score(team2)
        s1 *= self._wave_factor(0, "scramble")
        s2 *= self._wave_factor(1, "scramble")
        diff = s1 - s2 + float(stats.norm.rvs(0, 3.0))
        p1 = 1.0 / (1.0 + np.exp(-diff / 6.0))
        w = 0 if random.random() < p1 else 1

        if bs == "REBOUND":
            # v8.4: a save isn't a guaranteed second bite for the same attacker.
            # Keepers smother or hold most efforts; only genuine spills/parries
            # become scramble follow-ups. Route-dependent: weaker/longer shots are
            # far more likely to be held than point-blank parries.
            hold_p = 0.62 if self._last_save_is_closer is False else 0.38
            if random.random() < hold_p:
                self._shot_outcome = "held"
                w = 1 - self._last_attacker
                self._poss_hint = {"type": "keeper_hold", "winner": w, "tempo_mult": 0.95,
                                   "risk_mult": 1.0, "shoot_boost": 1.0}
                gk = self.teams[w].get_gk()
                self._recovery = (w, gk) if gk is not None else None
                self._add_event(minute, _pick("KEEPER_HOLD", gk=gk.name if gk else "the keeper",
                                              t=self.teams[w].name, o=self.teams[1 - w].name), key=False)
            else:
                w = self._last_attacker
                self._poss_hint = {"type": "rebound", "winner": w, "tempo_mult": 1.30,
                                   "shoot_boost": 1.45, "close": True, "risk_mult": 1.20}
                self._add_event(minute, _pick("REBOUND", t=self.teams[w].name,
                                              o=self.teams[1 - w].name), key=False)
        elif bs == "SECOND_BALL":
            self._poss_hint = {"type": "second_ball", "winner": w, "tempo_mult": 1.25,
                               "risk_mult": 1.10}
            self._momentum_shift(w, 0.02)
            self._momentum_shift(1 - w, -0.02)
            if random.random() < 0.5:
                self._add_event(minute, _pick("SECOND_BALL", t=self.teams[w].name,
                                              o=self.teams[1 - w].name), key=False)
        else:  # LOOSE
            self._poss_hint = {"type": "loose", "winner": w, "tempo_mult": 1.30,
                               "risk_mult": 1.15, "shoot_boost": 1.10}
            self._momentum_shift(w, 0.02)
            self._momentum_shift(1 - w, -0.02)
            if random.random() < 0.4:
                self._add_event(minute, _pick("LOOSE_BALL", t=self.teams[w].name,
                                              o=self.teams[1 - w].name), key=False)
        # v12.0: the winning side is not a vague block. The player nearest the
        # ball takes it, so the next spell starts with that man.
        if self._recovery is None or bs != "REBOUND":
            self._recovery = self._recoverer(w, self.teams[w])
        return w

    def _game_state_flavor(self, minute, sd):
        if random.random() > 0.05:
            return
        if self.importance > 0.7 and random.random() < 0.4:
            self._add_event(minute, _pick("PRESSURE_MOMENT"), key=False)
        elif self.time_mgmt[0] < 0.9 and sd >= 1:
            self._add_event(minute, _pick("TIME_WASTING", t=self.teams[0].name), key=False)
        elif self.time_mgmt[1] < 0.9 and sd <= -1:
            self._add_event(minute, _pick("TIME_WASTING", t=self.teams[1].name), key=False)
        elif self.time_mgmt[0] > 1.15:
            self._add_event(minute, _pick("RUSHING", t=self.teams[0].name), key=False)
        elif self.time_mgmt[1] > 1.15:
            self._add_event(minute, _pick("RUSHING", t=self.teams[1].name), key=False)

    def _queue_next_ball_state(self, result):
        bs = result.get("ball_state_out")
        if not bs:
            return
        prob = {"REBOUND": 0.70, "DEFLECTION": 0.50, "SECOND_BALL": 0.55, "LOOSE": 0.18}.get(bs, 0.0)
        if random.random() < prob:
            self.pending_ball_state = bs

    def _simulate_possession(self, team, opponent, team_idx, minute, stage_mod,
                              form, motiv, red, red_min,
                              last_poss_team=None, last_poss_result=None):
        # v12.0: a turnover has a name. If a defender won the ball, he starts
        # the next move instead of a fresh weighted draw.
        carrier = None
        rec = self._recovery
        self._recovery = None
        if rec is not None and rec[0] == team_idx and rec[1] is not None \
                and rec[1] in team.on_pitch():
            carrier = rec[1]
            self.continuity_starts[team_idx] += 1
            self.continuity_roles[carrier.position] += 1
        if carrier is None:
            carrier = team.get_ball_carrier()
        if not carrier:
            return {"outcome": "turnover"}
        # v12.3: a regain can become a break.  The chance depends on the style
        # and rises sharply when the ball was won by a press.
        self._regain_transition = False
        self._press_break = getattr(self, "_press_regain", None) == team_idx
        if last_poss_team is not None and last_poss_team != team_idx:
            style = team.style if hasattr(team, "style") else "balanced"
            p_break = {"possession": 0.08, "balanced": 0.18, "direct": 0.38,
                       "gegenpress": 0.40, "counter": 0.45}.get(style, 0.18)
            if self._press_break:
                p_break = min(0.90, p_break + 0.30)
            self._regain_transition = random.random() < p_break
        self._press_regain = None
        for x in (team, opponent):
            if hasattr(x, '_cached_shape_factor'):
                del x._cached_shape_factor
            if hasattr(x, '_cached_shape_ins'):
                del x._cached_shape_ins

        chain_length = 0
        recycle_count = 0
        last_passer = None
        poss_roll = random.random()
        if poss_roll < 0.45:
            max_chain = random.randint(1, 2)
        elif poss_roll < 0.85:
            max_chain = random.randint(3, 5)
        else:
            max_chain = random.randint(6, 10)
        fouled = False
        ball_lost = False
        out_of_play = False
        second_ball = False
        shot_taken = False
        buildup_done = False
        current = carrier

        ins = team.get_menality_instructions()
        pass_risk = ins["pass_risk"]
        tempo = ins["tempo"]
        shoot_freq = ins["shoot_freq"]
        # v8.6: possession must convert into shot volume. The dominant side
        # spends its spells camped in SETTLED play (shoot_freq x0.95) while the
        # bus-parker's rare spells are COUNTER/TRANSITION (x1.20-1.35), which
        # let a 30% side out-shoot a 70% side. Scale per-spell shot frequency by
        # the side's actual share of possession won so far so sustained dominance
        # produces the shot volume a real 60-70% side generates.
        # v10.1: steepened from (0.75 + 0.55*own_share) to (0.55 + 0.90*own_share)
        # so territorial ownership genuinely decides shot volume - a 50/50 game
        # anchors at ~1.0 while a 70% side (~1.18) out-shoots a 30% side (~0.82)
        # by the ~1.4x real football shows, instead of the pressure/counter
        # multipliers producing wild 2:1 splits on even possession.
        tw = sum(self.poss_wins)
        if tw > 0:
            own_share = self.poss_wins[team_idx] / float(tw)
        else:
            own_share = 0.5
        shoot_freq *= (0.55 + 0.90 * own_share)

        # v10.3: a team down to ten men (red card) does NOT keep attacking at
        # full strength. The live pitch count drives it: fewer bodies -> the
        # bus parks, tempo drops, shot ambition collapses, and the full-strength
        # side gets a modest probe boost against the depleted defence. This is
        # why a red-carded team was previously narrated "camped in the
        # opposition half" or "pinning them inside their own area" at 0-0 while
        # taking two shots all match (Bahamas-Samoa audit).
        if len(team.on_pitch()) < 11:
            tempo *= 0.82
            shoot_freq *= 0.55
            pass_risk *= 0.95
        if len(opponent.on_pitch()) < 11:
            shoot_freq *= 1.10

        # style-vs-style matchup (v7.0)
        mu = self.matchup.get((team_idx, 1 - team_idx)) or {}
        if mu:
            pass_risk *= mu.get("pass_mod", 1.0)
            tempo *= mu.get("tempo_mod", 1.0)
            shoot_freq *= mu.get("shoot_freq_mod", 1.0)
        # weather (v7.0)
        pass_risk *= self._apply_weather_mods(team_idx, "pass_acc", 1.0)
        tempo *= self._apply_weather_mods(team_idx, "tempo", 1.0)
        shoot_freq *= self._apply_weather_mods(team_idx, "shot", 1.0)
        shoot_freq *= 1.0 + 0.22 * (self._attack_edge[team_idx] - 1.0)

        hint = getattr(self, "_poss_hint", None) or {}
        if hint.get("type"):
            tempo *= hint.get("tempo_mult", 1.0)
            pass_risk *= hint.get("risk_mult", 1.0)
            shoot_freq *= hint.get("shoot_boost", 1.0)

        # time management: leading teams kill the game, chasing teams rush it
        tm = self.time_mgmt[team_idx]
        tempo *= tm
        if tm < 0.95:
            pass_risk *= (0.85 + 0.15 * tm)

        # mental fatigue: tired heads make riskier, greedier decisions
        mf = self._mental_fatigue(team, minute, self.match_end)
        pass_risk *= (1.0 + (1.0 - mf) * 0.9)
        shoot_freq *= (1.0 + (1.0 - mf) * 0.7)

        # momentum wave: the side on top plays with swagger, the other absorbs
        pass_risk *= self._wave_factor(team_idx, "risk")
        tempo *= self._wave_factor(team_idx, "tempo")
        shoot_freq *= self._wave_factor(team_idx, "shot")

        # v7.3: fresh legs lift the tempo and the press for a few minutes
        boost = self._sub_boost[team_idx]
        if boost > 0:
            tempo *= (1.0 + 0.14 * boost)
            pass_risk *= (1.0 + 0.08 * boost)
            shoot_freq *= (1.0 + 0.10 * boost)

        # dynamic shape: pushing team commits more bodies forward
        sp = team.tactical_state.get("shape_phase", "balanced") if hasattr(team, 'tactical_state') else "balanced"
        if sp == "push":
            pass_risk *= 1.15
            shoot_freq *= 1.10
            tempo *= 1.10
        elif sp == "attack":
            pass_risk *= 1.05
            shoot_freq *= 1.05

        # v11.0: game management. A side three goals up stops hunting more and
        # kills the game off; real football almost never reaches 5-0.
        if team.goals - opponent.goals >= 3:
            shoot_freq *= 0.78
            tempo *= 0.92

        # v9.8: continuous game-state pressure modifies possession behavior
        gs_off, gs_def = self._game_state_pressure(team_idx, minute, self.match_end)
        # Offensive pressure: more risk, more shots, faster tempo
        # v11.2: 1-1 came out 17% of the time (real ~11%) because the
        # trailing side's shot boost was much larger than the leader's. Trimmed.
        pass_risk *= (0.90 + 0.20 * gs_off)
        shoot_freq *= (0.90 + 0.18 * gs_off)
        tempo *= (0.92 + 0.18 * gs_off)
        # Defensive vulnerability: more space conceded -> opponent counter-attacks easier
        # (handled when opponent has possession)

        phase = self._determine_phase(carrier, chain_length, last_poss_team, last_poss_result, team_idx)
        self._last_phase = phase
        # v12.0: both teams move into their shape for this spell before any
        # pass or shot is judged from the geometry.
        self._advance_spatial(team, opponent, carrier, phase)
        role_mod = _ROLE_MODIFIERS.get(carrier.role, {})
        pass_risk *= role_mod.get("pass_risk", 1.0)
        shoot_freq *= role_mod.get("shoot_freq", 1.0)

        # full-play narration: describe how this attack is starting
        if random.random() < 0.35:
            self._narrate_play(minute, team, opponent, phase, start=True)

        trans_shot = {"direct": 1.55, "gegenpress": 1.55, "counter": 1.55,
                      "balanced": 1.0, "possession": 0.80}.get(team.style, 1.0)
        if phase == "TRANSITION":
            pass_risk *= 1.25
            shoot_freq *= 1.20 * trans_shot
            tempo *= 1.30
        elif phase == "COUNTER":
            pass_risk *= 1.40
            shoot_freq *= 1.35 * trans_shot
            tempo *= 1.50
        # v12.3: the ball won by a press is the best moment to shoot.
        if getattr(self, "_press_break", False):
            shoot_freq *= 1.45
            tempo *= 1.15
        elif phase == "SETTLED":
            pass_risk *= 0.90
            shoot_freq *= 0.95
        elif phase == "FINAL_THIRD":
            pass_risk *= 0.85
            shoot_freq *= 1.15
            tempo *= 0.90

        while chain_length < max_chain and not ball_lost and not shot_taken:
            phase = self._determine_phase(current, chain_length, last_poss_team, last_poss_result, team_idx)

            # possession-retention passes: teams with the ball knock it around the
            # back instead of always attacking - builds pass volume and gives a
            # pressing side structure interceptions (v7.1)
            recycle_style = {"possession": 1.6, "balanced": 1.0, "direct": 0.45,
                             "counter": 0.25, "gegenpress": 0.7}.get(team.style, 1.0)
            if recycle_count < 3 and phase == "SETTLED" and chain_length >= 1 \
                    and current.position not in ("ST", "LW", "RW") \
                    and random.random() < 0.40 * tempo * recycle_style:
                r = self._resolve_recycle(team, opponent, current, team_idx, minute, phase)
                recycle_count += 1
                if r["outcome"] == "intercepted":
                    self._handle_interception(opponent, r.get("interceptor"))
                    ball_lost = True
                    break
                current = r["target"]
                continue

            chain_length += 1
            phase = self._determine_phase(current, chain_length, last_poss_team, last_poss_result, team_idx)

            options = team.get_pass_options(current)
            if not options:
                ball_lost = True
                break

            in_shooting_zone = current.position in ("ST", "LW", "RW", "CM")
            distance_factor = self._position_distance(current)

            # attempts from range - real teams shoot from distance (v7.1)
            style_range = {"direct": 1.45, "gegenpress": 1.12, "balanced": 1.0,
                           "possession": 0.78, "counter": 0.95}.get(team.style, 1.0)
            if chain_length >= 2 and current.position in ("CM", "LB", "RB") \
                    and distance_factor >= 0.35 and phase == "SETTLED" \
                    and random.random() < 0.075 * shoot_freq * style_range * (1.05 - 0.25 * self._live_dominance(team_idx)):
                shot_taken = True
                self._shot_outcome = None
                self._process_shot(team, opponent, current, minute, team_idx,
                                   form, motiv, stage_mod, red, red_min, chain_length, phase,
                                   force_type=random.choice(["long_shot", "volley"]),
                                   assist=(last_passer if chain_length > 1 else None))
                break

            if in_shooting_zone and distance_factor < 0.5:
                # v11.0: midfielders took far too few shots - they scored 7% of
                # goals against a real ~20-25%. Wingers and strikers still lead.
                pos_shoot_mod = {"ST": 1.42, "LW": 1.3, "RW": 1.3, "CM": 1.28}.get(current.position, 0.5)
                if current.goals >= 2:
                    pos_shoot_mod *= 0.7  # v9.2: the hot hand is closed down
                # v11.0: a first-touch shot needs no pass, so half of all goals
                # had no assist (real: ~30% unassisted). Players now settle the
                # ball first much more often, which builds real passing moves.
                first_touch_factor = 0.18 if chain_length == 1 else 1.0
                phase_shoot_mod = 1.0
                if phase == "COUNTER":
                    phase_shoot_mod = 1.20
                elif phase == "FINAL_THIRD":
                    phase_shoot_mod = 1.15
                elif phase == "SETTLED":
                    phase_shoot_mod = 0.90
                close_boost = 1.0
                if hint.get("close") and chain_length <= 2:
                    close_boost = 1.6  # follow-up on a rebound
                shoot_chance = 0.0195 * shoot_freq * pos_shoot_mod * first_touch_factor * (1 + chain_length * 0.08) * phase_shoot_mod * close_boost
                if minute > 45:
                    shoot_chance *= 1.12  # teams push harder after the interval
                if stats.bernoulli.rvs(np.clip(shoot_chance, 0.03, 0.60)):
                    shot_taken = True
                    self._shot_outcome = None
                    self._process_shot(team, opponent, current, minute, team_idx,
                                       form, motiv, stage_mod, red, red_min, chain_length, phase,
                                       assist=(last_passer if chain_length > 1 else None))
                    break

            tact_foul_p = self._tactical_foul_chance(minute, phase, 1 - team_idx, team_idx, current)
            if tact_foul_p is not None and stats.bernoulli.rvs(np.clip(tact_foul_p, 0.0, 0.22)):
                self.fouls[1 - team_idx] += 1
                self._momentum_shift(team_idx, -0.02)
                fouler = self._get_fouling_player(opponent)
                self._note_foul(fouler)
                fname = fouler.name if fouler else "The defender"
                # a box foul is a penalty, not a cynical mid-pitch stop: roll the
                # box decision once so the narration and the restart can't clash.
                fb_in_box = (current is not None and
                             current.position in ("ST", "LW", "RW") and
                             self._position_distance(current) < 0.35 and
                             random.random() < 0.032)
                # v12.4: the professional-foul line no longer says "booked" -
                # the YELLOW CARD event below announces the card itself, so
                # one booking is not narrated twice. The line is still drawn
                # on the same roll either way, which keeps the match stream
                # (and the seeded test data) unchanged.
                if fb_in_box:
                    # v12.4: a box foul must not be narrated as a free kick.
                    self._add_event(minute, _pick("BOX_FOUL", p=fname, t=opponent.name, o=team.name), key=False)
                    booked = stats.bernoulli.rvs(self._booking_chance(0.20 * (1.3 - self.referee_strictness), fouler))
                else:
                    self.tactical_fouls[1 - team_idx] += 1
                    # v12.4: a tactical foul is not always a blatant
                    # "take one for the team" - real referees book about a
                    # third of them, not 97%. The 0.97 base gave 2.7 forced
                    # cards a match and pushed the total to 4.9 against the
                    # real 3.2-3.4. The foul still fires and still reads as
                    # a professional foul; only the card rate comes down.
                    booked = stats.bernoulli.rvs(self._booking_chance(0.42 * (1.3 - self.referee_strictness), fouler))
                    self._add_event(minute, _pick("PROFESSIONAL_FOUL_BOOKING" if booked else "PROFESSIONAL_FOUL",
                                                  p=fname, t=opponent.name,
                                                  o=(current.name if current is not None else team.name)), key=False)
                card_slot = len(self.events)
                # v12.4: the challenge hurts the man who was fouled.  The roll
                # used to run on `fouler`, so every foul injury struck the man
                # who gave the foul away (Argentina-France final: Dembélé's own
                # handball was followed by "a serious injury for Dembélé").
                self._check_injury(team, current, minute, force_p=0.015)
                if booked:
                    self.cards[1 - team_idx] += 1
                    if fouler:
                        fouler.yellow_cards += 1
                        self._last_yellow_min[1 - team_idx] = minute
                    if fouler and fouler.yellow_cards >= 2:
                        self._send_off(opponent, fouler, minute, 1 - team_idx)
                        self._add_event(minute, _pick("SECOND_YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                    else:
                        self._add_event(minute, _pick("YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                self._handle_foul_kick(team, opponent, team_idx, minute, form, motiv,
                                       stage_mod, red, red_min, phase, current, in_box=fb_in_box)
                ball_lost = True
                fouled = True
                break

            foul_chance = 0.048 + opponent.aggression * 0.024
            foul_chance += (1 - opponent.morale) * 0.02
            foul_chance *= self.stage_factors["foul_mult"]  # v8.1: derbies boil over; dead rubbers calm
            if phase in ("TRANSITION", "COUNTER"):
                foul_chance *= 1.15
            elif phase == "SETTLED":
                foul_chance *= 0.90
            if stats.bernoulli.rvs(np.clip(foul_chance, 0.02, 0.18)):
                self.fouls[1 - team_idx] += 1
                fouler = self._get_fouling_player(opponent)
                self._note_foul(fouler)
                fname = fouler.name if fouler else "The defender"
                foul_line = _pick("FOUL", p=fname, t=opponent.name, o=team.name)
                self._add_event(minute, foul_line, key=False)
                card_slot = len(self.events)
                # v12.4: the foul hurts the man who was fouled, not the man who
                # gave it away - and a handball hurts nobody, so no knock there.
                if "handball" not in foul_line:
                    self._check_injury(team, current, minute, force_p=0.012)
                # v10.6: 0.11 (from 0.07) - the benchmark booked only 2.7 men a
                # game against a real ~3.5, because most yellows come from this
                # ordinary-foul branch rather than the professional-foul one.
                # v12.4: 0.11 -> 0.095. The persistent-foul rule added ~0.8
                # yellows a match, so the ordinary-foul base comes down to
                # keep the total near the real 3.5-4.5 band.
                if stats.bernoulli.rvs(self._booking_chance(0.095, fouler)):
                    self.cards[1 - team_idx] += 1
                    if fouler:
                        fouler.yellow_cards += 1
                        self._last_yellow_min[1 - team_idx] = minute
                    if fouler and fouler.yellow_cards >= 2:
                        self._send_off(opponent, fouler, minute, 1 - team_idx)
                        self._add_event(minute, _pick("SECOND_YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                    else:
                        self._add_event(minute, _pick("YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                self._handle_foul_kick(team, opponent, team_idx, minute, form, motiv,
                                       stage_mod, red, red_min, phase, current)
                ball_lost = True
                break

            dribble_mod = role_mod.get("dribble_freq", 1.0)
            if random.random() < 0.25 * tempo * dribble_mod:
                dribble_result = self._resolve_dribble(current, opponent)
                if dribble_result:
                    current.drain_stamina_action("dribble")
                    continue
                else:
                    ball_lost = True
                    self._check_injury(team, current, minute, force_p=0.006)
                    break

            pass_result = self._resolve_pass(current, options, opponent, pass_risk, chain_length, team, phase)
            current.drain_stamina_action("pass")
            current.passes_attempted += 1
            last_passer = current

            if pass_result["outcome"] == "completed":
                last_passer.passes_completed += 1
                current = pass_result["target"]
                current.drain_stamina_action("positioning")
                self._move_ball(current)
                if not buildup_done and random.random() < 0.16 and chain_length > 1:
                    buildup_done = True
                    self._narrate_play(minute, team, opponent, phase,
                                       passer=last_passer, target=current)
                if pass_result.get("assist_chance", False):
                    last_passer.key_passes += 1
                    shot_taken = True
                    self._process_shot(team, opponent, current, minute, team_idx,
                                       form, motiv, stage_mod, red, red_min, chain_length, phase,
                                       assist=last_passer)
                    break
            elif pass_result["outcome"] == "offside":
                self.offsides[team_idx] += 1
                off_man = pass_result.get("attacker") or current.name
                # v10.7: the same striker was named for every flag of the
                # match. Rotate to a teammate when the name repeats.
                if self._offside_names[team_idx] == off_man:
                    mates = [p for p in team.on_pitch()
                             if p.position in ("ST", "LW", "RW") and p.name != off_man]
                    if mates:
                        off_man = mates[self.offsides[team_idx] % len(mates)].name
                self._offside_names[team_idx] = off_man
                self._add_event(minute, _pick("OFFSIDE", p=off_man, t=team.name), key=False)
                ball_lost = True
            elif pass_result["outcome"] == "intercepted":
                self._handle_interception(opponent, pass_result.get("interceptor"))
                ball_lost = True
            elif pass_result["outcome"] == "out":
                ball_lost = True
                out_of_play = True
                if random.random() < 0.78:
                    self._momentum_shift(team_idx, 0.02)
                    c_res = self._simulate_corner(team, opponent, team_idx, minute, form, motiv,
                                                  stage_mod, red, red_min, phase)
                    if c_res in ("cleared", "short"):
                        second_ball = True
            elif pass_result["outcome"] == "foul":
                self.fouls[1 - team_idx] += 1
                fouler = pass_result.get("fouler")
                self._note_foul(fouler)
                fname = fouler.name if fouler else "The defender"
                foul_line = _pick("FOUL", p=fname, t=opponent.name, o=team.name)
                self._add_event(minute, foul_line, key=False)
                card_slot = len(self.events)
                # v12.4: as above - the fouled man takes the knock, not the fouler.
                if "handball" not in foul_line:
                    self._check_injury(team, current, minute, force_p=0.012)
                if stats.bernoulli.rvs(self._booking_chance(0.086, fouler)):
                    self.cards[1 - team_idx] += 1
                    if fouler:
                        fouler.yellow_cards += 1
                        self._last_yellow_min[1 - team_idx] = minute
                    if fouler and fouler.yellow_cards >= 2:
                        self._send_off(opponent, fouler, minute, 1 - team_idx)
                        self._add_event(minute, _pick("SECOND_YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                    else:
                        self._add_event(minute, _pick("YELLOW", p=fname, t=opponent.name, o=team.name), insert_at=card_slot)
                self._handle_foul_kick(team, opponent, team_idx, minute, form, motiv,
                                       stage_mod, red, red_min, phase, current)
                ball_lost = True
                fouled = True
                break

        # full-play narration: how the move ended (unless it ended with a shot)
        if ball_lost and not shot_taken and not fouled and not out_of_play and random.random() < 0.4:
            self._narrate_play(minute, team, opponent, phase, end=True)

        ball_state_out = None
        if second_ball:
            ball_state_out = "SECOND_BALL"
        elif shot_taken:
            so = getattr(self, "_shot_outcome", None)
            if so == "save":
                ball_state_out = "REBOUND"
            elif so in ("deflection", "post"):
                ball_state_out = "DEFLECTION"
        elif ball_lost and not fouled and not out_of_play:
            ball_state_out = "LOOSE"

        return {"outcome": "goal" if shot_taken and self.goals[team_idx] > 0 else "no_goal",
                "had_shot": shot_taken, "ball_state_out": ball_state_out}

    def _resolve_pass(self, carrier, options, opponent, pass_risk, chain_length=1,
                      team=None, phase="SETTLED"):
        role_mod = _ROLE_MODIFIERS.get(carrier.role, {})
        fatigue = carrier.fatigue_factor()

        style = team.style if team else "balanced"
        style_long_bias = {"direct": 1.6, "counter": 1.3, "balanced": 1.0,
                           "possession": 0.6, "gegenpress": 1.15}
        tid = 0 if self.teams and team is self.teams[0] else 1
        wmod = lambda a, v: self._apply_weather_mods(tid, a, v)

        # v12.1: only passes the passer can actually reach are on the table.
        reach = self._pass_reach(carrier, team)
        in_reach = [o for o in options
                    if self._player_distance_factor(carrier, o) <= reach]
        if in_reach:
            options = in_reach
        elif options:
            # v12.2: nobody is in reach. Play the shortest ball there is and
            # drop every impossible option - do not restore the full list.
            nearest = min(options,
                          key=lambda o: self._player_distance_factor(carrier, o))
            options = [nearest]
            reach = max(reach, self._player_distance_factor(carrier, nearest))
            self.forced_passes += 1

        opp_ins = opponent.get_menality_instructions()
        press_intensity = opp_ins.get("press_intensity", 0.7)

        # a side riding a momentum wave presses with even more intensity
        opp_idx = 1 if team is self.teams[0] else 0
        if self.momentum_wave and self.momentum_wave["team"] == opp_idx:
            press_intensity *= 1.12

        # v7.3: fresh legs on the defending side press with renewed energy
        if self._sub_boost[opp_idx] > 0:
            press_intensity *= (1.0 + 0.12 * self._sub_boost[opp_idx])

        vision = carrier.get_effective("vision")
        decisions = carrier.get_effective("decisions")
        creativity = carrier.get_effective("creativity")

        mf = self._mental_fatigue(team, self.current_minute, self.match_end)
        decisions = decisions * (0.7 + 0.3 * mf)

        sp = team.tactical_state.get("shape_phase", "balanced") if hasattr(team, 'tactical_state') else "balanced"

        tm = self.time_mgmt[0] if team is self.teams[0] else self.time_mgmt[1]
        backpass_bias = 0.3 * max(0.0, 0.95 - tm) if tm < 0.95 else 0.0

        # pressing trap: a high-press side baits a pass into its kill zone
        trap_zone = None
        if press_intensity >= 0.75 and self.current_minute > 10:
            ots = getattr(opponent, "tactical_state", None)
            if ots is not None:
                trap_zone = ots.setdefault("trap_zone", random.choice(["L", "R", "C"]))
        bait_positions = {"L": ("LB",), "R": ("RB",), "C": ("CB",)}.get(trap_zone, ())

        pass_weights = []
        for opt in options:
            w = (opt.get_effective("positioning") * 0.3 +
                 carrier.get_effective("passing") * 0.4 +
                 opt.get_effective("anticipation") * 0.2 +
                 opt.get_effective("first_touch") * 0.1)
            dist = self._player_distance_factor(carrier, opt)
            lane_q = self._pass_lane(carrier, opt, opponent)

            is_short_pass = dist < 0.25
            is_long_pass = dist > 0.45
            is_forward = opt.position in ("ST", "LW", "RW") and carrier.position not in ("ST", "LW", "RW")
            is_sideways = (carrier.position == opt.position)
            is_backward = (carrier.position in ("ST", "LW", "RW") and opt.position not in ("ST", "LW", "RW"))

            if is_long_pass:
                w *= (1.8 - dist) * 0.6
            else:
                w *= (1.5 - dist)

            if is_forward:
                w *= (0.8 + 0.3 * pass_risk)
                if sp == "push":
                    w *= 1.25
                elif sp == "attack":
                    w *= 1.10
            elif is_backward:
                w *= 1.2 + backpass_bias

            long_bias = role_mod.get("long_pass_bias", 0.3) * style_long_bias.get(style, 1.0)
            vision_through_mod = 1.0 + (vision / 20.0) * 1.5
            if is_forward:
                w *= (1.0 + (1 - long_bias) * 0.5) * vision_through_mod * (creativity / 15.0)
            elif is_long_pass:
                w *= (0.5 + long_bias) * (1.0 + (vision / 40.0))
            else:
                w *= (1.0 + (1 - long_bias) * 0.3)

            creative_boost = creativity / 20.0
            if is_forward and random.random() < creative_boost * 0.15:
                w *= 1.5

            if pass_risk > 1.2:
                risky_positions = [p for p in options if p.position in ("ST", "LW", "RW")]
                if opt in risky_positions:
                    w *= pass_risk * 0.6

            press_mod = 1.0 - (press_intensity * 0.5 * self._player_distance_factor(carrier, opt))
            w *= max(0.5, press_mod)
            if opt.position in bait_positions:
                w *= 1.15  # the bait pass looks tempting

            w *= fatigue
            w *= (0.55 + 0.90 * lane_q)      # v12.0: open lanes get the ball
            if opt.goals >= 2:
                # v9.2: the defence reacts to a man already on a brace - they
                # cut the supply to him. Without this, the final-third funnel
                # keeps feeding the top striker and 4/5-goal hauls keep stacking.
                w *= 0.62

            pass_weights.append(max(0.1, w))

        pass_weights = np.array(pass_weights, dtype=float)
        pass_weights /= pass_weights.sum()
        target = options[np.random.choice(len(options), p=pass_weights)]
        lane_q = self._pass_lane(carrier, target, opponent)
        pass_kind = self._pass_kind(carrier, target)
        self.pass_kinds[pass_kind] += 1

        # ---- pass completion: passing quality vs press (v7.1 calibration) ----
        q = (carrier.get_effective("passing") * 0.5 +
             carrier.get_effective("vision") * 0.3 +
             carrier.get_effective("decisions") * 0.2) / 20.0
        completion = 0.76 + q * 0.62
        completion -= (1.0 - fatigue) * 0.10
        completion -= press_intensity * 0.06
        # v12.0: the same passer keeps the ball through an open lane and loses
        # it through a blocked one. Centred near the old rate.
        completion += (lane_q - 0.39) * 0.20
        # v12.1: a short ball is the safest, a switch or a long ball is not
        completion += {"short": 0.02, "switch": -0.06, "long": -0.03}.get(pass_kind, 0.0)

        through_bias = role_mod.get("through_bias", 0.2)
        vision_through = vision / 20.0
        is_through_ball = (target.position in ("ST", "LW", "RW") and
                           random.random() < (0.08 * pass_risk * (0.5 + through_bias)) * (0.5 + vision_through))
        if is_through_ball:
            completion -= 0.08

# v7.3: offside - balls over the top and through balls get caught by the
        # flag, more often against a high defensive line or a rushed attack
        # v8.3: retuned to real-rate - ordinary final-third moves catch forwards
        # planted beyond the last defender far more often than before
        # v9.7: increased base rates to match real offside frequency (~3-5 per team per match)
        offside_try = (is_through_ball or
                       target.position in ("ST", "LW", "RW"))
        if offside_try:
            opp_shape = opponent.tactical_state.get("shape_phase", "balanced") if hasattr(opponent, "tactical_state") else "balanced"
            line_mod = {"high": 1.9, "push": 1.6, "attack": 1.3, "compact": 1.0,
                        "balanced": 1.2, "low_block": 0.6, "low": 0.7, "deep": 0.6}.get(opp_shape, 1.0)
            if is_through_ball:
                base_p = 0.12
            elif target.position in ("ST", "LW", "RW") and self._player_distance_factor(carrier, target) > 0.45:
                base_p = 0.08
            else:
                base_p = 0.03
            base_p *= line_mod
            # v12.0: the real height of the opponent's back line now moves the
            # flag. A line pushed up to the halfway line steps into offside;
            # a deep block does not.
            if getattr(self, "_spatial_ready", False) and self.space is not None:
                base_p *= (0.75 + 1.10 * float(np.clip(self.space.def_line[1 - tid], 0.0, 0.85)))
            base_p *= (0.7 + 0.6 * self.time_mgmt[tid])
            base_p *= self.OFFSIDE_CAL  # v10.7: real sides are flagged about twice a game
            # v10.7: a defence steps up once the flag has gone up a few times,
            # so the tail end goes. Before this, one side could be flagged 9
            # times in a match (measured max); the mean was only 1.37.
            base_p *= max(0.30, 1.0 - 0.16 * self.offsides[tid])
            if random.random() < base_p:
                return {"outcome": "offside", "attacker": target.name}

        cross_bias = role_mod.get("cross_bias", 0.2)
        cross_chance = 0.0
        if carrier.position in ("LB", "RB", "LW", "RW"):
            cross_chance = 0.25 * carrier.get_effective("crossing") / 20.0 * (0.5 + cross_bias) * (0.5 + vision_through * 0.5)
            cross_chance *= wmod("cross", 1.0)
        if target.position == "ST" and random.random() < cross_chance:
            completion -= 0.05
            if not self._aerial_duel(target, self._best_headed_defender(opponent),
                                     delivery=self._delivery_quality(carrier)):
                return {"outcome": "intercepted",
                        "interceptor": self._get_interceptor(opponent, carrier, target)}

        # long forward balls are regularly contested in the air (v7.1)
        long_forward = (target.position in ("ST", "LW", "RW") and
                        self._player_distance_factor(carrier, target) > 0.45)
        if long_forward and random.random() < 0.3 and \
                not self._aerial_duel(target, self._best_headed_defender(opponent),
                                      delivery=self._delivery_quality(carrier)):
            return {"outcome": "intercepted",
                "interceptor": self._get_interceptor(opponent, carrier, target)}

        # spring the press trap when the bait is taken
        # v12.4: the trap line says the defender has won the ball, so it may
        # only print when the pass is really intercepted. It used to print
        # before the pass was judged, and a completed pass or a corner for the
        # attacking side followed (Serbia-Gabon: "It's a trap! Obissa steps in
        # and reads it perfectly for Gabon!" then a corner to Serbia).
        trap_line = None
        trap_minute = None
        if trap_zone and target.position in bait_positions and random.random() < 0.65:
            completion -= 0.18
            defs = [p for p in opponent.on_pitch() if p.position != "GK"]
            tname = random.choice(defs).name if defs else opponent.name
            # the draw stays here, so the random stream cannot move
            trap_line = _pick("SPRING_TRAP", p=tname, t=opponent.name)
            trap_minute = self.current_minute or 1

        safe_factor = 1.0 - (creativity / 40.0)
        out_chance = 0.05 * safe_factor * (1.0 + (1.0 - mf) * 0.8)
        if random.random() < out_chance:
            return {"outcome": "out"}

        completion *= wmod("pass_acc", 1.0)
        if random.random() < np.clip(completion, 0.45, 0.93):
            assist_chance = (is_through_ball or chain_length > 4) and target.position != "GK"
            # v8.0: a delicious through ball or an audacious backheel flash
            if self._narration_budget > 0 and carrier.get_effective("creativity") > 14:
                if is_through_ball and random.random() < 0.12:
                    if self._record_skill(self.current_minute or 1, carrier.name, "passing", "SKILL_BACKHEEL"):
                        self._add_event(self.current_minute or 1,
                                        _pick("SKILL_BACKHEEL", p=carrier.name, t=team.name), key=False)
                        self._narration_budget -= 2
                elif (chain_length > 4 or is_through_ball) and random.random() < 0.08:
                    if self._record_skill(self.current_minute or 1, carrier.name, "passing", "FLAIR_MOVE"):
                        self._add_event(self.current_minute or 1,
                                        _pick("FLAIR_MOVE", p=carrier.name, d=target.name), key=False)
                        self._narration_budget -= 1
            return {"outcome": "completed", "target": target, "assist_chance": assist_chance}
        # v12.0: the man in the lane cuts it out
        interceptor = self._get_interceptor(opponent, carrier, target)
        if trap_line:
            self._add_event(trap_minute, trap_line, key=False)
        return {"outcome": "intercepted", "interceptor": interceptor}


    def _resolve_dribble(self, carrier, opponent):
        attacker_score = (carrier.get_effective("dribbling") * 0.4 +
                          carrier.get_effective("acceleration") * 0.3 +
                          carrier.get_effective("agility") * 0.2 +
                          carrier.get_effective("composure") * 0.1)
        tid = 0 if self.teams and carrier in self.teams[0].players else 1
        attacker_score *= self._apply_weather_mods(tid, "dribble", 1.0)

        defenders = opponent.get_defenders_on_pitch()
        if not defenders:
            return True

        closest = min(defenders, key=lambda d: self._player_distance_factor(carrier, d))
        defender_score = (closest.get_effective("tackling") * 0.4 +
                          closest.get_effective("positioning") * 0.3 +
                          closest.get_effective("anticipation") * 0.2 +
                          closest.get_effective("pace") * 0.1)

        marker_name = self.marker_map.get(carrier.name)
        if marker_name and random.random() < 0.85:
            marker = next((d for d in defenders if d.name == marker_name), None)
            if marker is not None:
                marker_score = (marker.get_effective("tackling") * 0.4 +
                                marker.get_effective("marking") * 0.25 +
                                marker.get_effective("positioning") * 0.25 +
                                marker.get_effective("pace") * 0.1)
                defender_score = max(defender_score, marker_score * 1.10)
                closest = marker

        noise = float(stats.norm.rvs(0, 2.0))
        won = (attacker_score + noise) > defender_score
        if not won:
            closest.tackles_won += 1
            closest.drain_stamina_action("tackle")
            # v12.0: the tackler comes away with the ball.
            didx = self._team_idx_of(opponent)
            if didx is not None:
                self._recovery = (didx, closest)
                # v12.1: he steps onto the ball instead of winning it from afar
                cidx = self._team_idx_of(carrier)
                tx, ty = carrier.px, carrier.py
                if cidx is not None and cidx != didx:
                    tx, ty = 1.0 - tx, 1.0 - ty
                closest.px = float(np.clip(closest.px + (tx - closest.px) * 0.6, 0.02, 0.95))
                closest.py = float(np.clip(closest.py + (ty - closest.py) * 0.6, 0.03, 0.97))
                self._move_ball(closest)
        else:
            carrier.dribbles_completed += 1
            # v12.1: he actually goes past him. The carrier steps forward and
            # away from the defender, and the ball travels with him.
            cidx = self._team_idx_of(carrier)
            didx = self._team_idx_of(opponent)
            fx, fy = getattr(closest, "px", 0.5), getattr(closest, "py", 0.5)
            if cidx is not None and didx is not None and cidx != didx:
                fx, fy = 1.0 - fx, 1.0 - fy
            step = 0.035 + 0.004 * carrier.get_effective("acceleration")
            carrier.px = float(np.clip(carrier.px + step, 0.02, 0.95))
            carrier.py = float(np.clip(carrier.py + (0.04 if carrier.py >= fy else -0.04),
                                      0.03, 0.97))
            self._move_ball(carrier)
            # v8.0: skill moments - a genuinely slick attacker will flash one
            # past a beaten marker
            skill = carrier.get_effective("dribbling") + carrier.get_effective("agility")
            margin = (attacker_score + noise) - defender_score
            if self._narration_budget > 0 and skill > 20 and margin > 3.0 \
                and carrier.position != "GK":
                pick = random.random()
                if pick < 0.35:
                    cat, d = "SKILL_NUTMEG", closest.name
                elif pick < 0.60:
                    cat, d = "SKILL_ROULETTE", closest.name
                else:
                    cat, d = "SKILL_STEPOVER", closest.name
                if self._record_skill(self.current_minute or 1, carrier.name,
                                      self._phase_text(self._last_phase or "SETTLED").strip(" []") or "general",
                                      cat):
                    self._add_event(self.current_minute or 1,
                                    _pick(cat, p=carrier.name, d=d), key=False)
                    self._narration_budget -= 3
        carrier.dribbles_attempted += 1
        return won

    def _resolve_recycle(self, team, opponent, carrier, team_idx, minute, phase):
        """A safe possession-retention pass (back four / deep midfield knocking it
        around). High completion, low progress - this is where structure
        interceptions and real pass volume come from (v7.1)."""
        recycle_targets = [p for p in team.on_pitch() if p.position in ("CB", "LB", "RB", "CM")]
        # v12.1: keeping the ball means a pass he can actually play
        short = [p for p in recycle_targets
                 if self._player_distance_factor(carrier, p) <= 0.50]
        # v12.2: if nobody is near, pass to the nearest man only
        pool = short or sorted(recycle_targets,
                               key=lambda p: self._player_distance_factor(carrier, p))[:1]
        if not pool:
            pool = sorted(team.on_pitch(),
                          key=lambda p: self._player_distance_factor(carrier, p))[:1]
        target = random.choice(pool) if pool else random.choice(team.on_pitch())
        opp_ins = opponent.get_menality_instructions()
        press = opp_ins.get("press_intensity", 0.7) * 0.045
        fatigue = carrier.fatigue_factor()
        tid = team_idx
        wmod = lambda a, v: self._apply_weather_mods(tid, a, v)
        completion = np.clip(0.92 - press - (1.0 - fatigue) * 0.06, 0.72, 0.96) * wmod("pass_acc", 1.0)
        carrier.passes_attempted += 1
        carrier.drain_stamina_action("pass")
        if random.random() < np.clip(completion, 0.60, 0.96):
            carrier.passes_completed += 1
            target.drain_stamina_action("positioning")
            return {"outcome": "completed", "target": target}
        interceptor = self._get_interceptor(opponent, carrier, target)
        return {"outcome": "intercepted", "interceptor": interceptor}


    def _phase_text(self, phase):
        return {
            "TRANSITION": " [from defensive transition]",
            "COUNTER": " [counter-attack]",
            "FINAL_THIRD": " [settled final third]",
            "SETTLED": "",
        }.get(phase, "")

    # ------------------------------------------------------------------
    # SET-PIECE ENGINE
    # ------------------------------------------------------------------

    def _best_set_piece_taker(self, team):
        on_pitch = [p for p in team.on_pitch() if p.position != "GK"]
        if not on_pitch:
            return None
        return max(on_pitch, key=lambda p: p.get_effective("free_kick") * 0.5 +
                                           p.get_effective("crossing") * 0.3 +
                                           p.get_effective("long_shots") * 0.2)

    def _pick_header_attacker(self, team):
        on_pitch = [p for p in team.on_pitch() if p.position != "GK"]
        if not on_pitch:
            return None
        # CBs are tall but in real football they don't dominate corner scoring this much
        # Apply a position factor: CBs slightly less likely to be the primary target
        def header_score(p):
            base = (p.height_cm * 0.2 +
                    p.get_effective("jumping") * 0.4 +
                    p.get_effective("heading") * 0.3 +
                    p.get_effective("strength") * 0.1)
            # CBs get a slight penalty in open play, but NOT on corners (they're legitimate targets)
            # This is called for corners/free_kicks where CBs ARE legitimate targets
            return base
        return max(on_pitch, key=header_score)

    def _best_headed_defender(self, opponent):
        on_pitch = [p for p in opponent.on_pitch() if p.position != "GK"]
        if not on_pitch:
            return None
        return max(on_pitch, key=lambda p: p.height_cm * 0.2 +
                                           p.get_effective("jumping") * 0.4 +
                                           p.get_effective("marking") * 0.25 +
                                           p.get_effective("strength") * 0.1 +
                                           p.get_effective("positioning") * 0.05)

    def _aerial_duel(self, attacker, defender, delivery=0.0):
        if attacker is None or defender is None:
            return True
        attack = (attacker.height_cm * 0.02 +
                  attacker.get_effective("jumping") * 0.5 +
                  attacker.get_effective("strength") * 0.3 +
                  attacker.get_effective("heading") * 0.5)
        # CBs are overrepresented in aerial goals - slight penalty for CB attackers
        if attacker.position == "CB":
            attack *= 0.85
        defense = (defender.height_cm * 0.02 +
                   defender.get_effective("jumping") * 0.5 +
                   defender.get_effective("strength") * 0.2 +
                   defender.get_effective("marking") * 0.5 +
                   defender.get_effective("positioning") * 0.3)
        diff = attack - defense + delivery * 3.0 + float(stats.norm.rvs(0, 2.2))
        p = 1.0 / (1.0 + np.exp(-diff / 6.0))
        if attacker is not None:
            attacker.aerials_won += 1
        if defender is not None:
            defender.aerials_lost += 1
        won = random.random() < np.clip(p, 0.08, 0.65)
        if attacker is not None and not won:
            attacker.aerials_lost += 1
        if defender is not None and won:
            defender.aerials_won += 1
        return won

    def _delivery_quality(self, taker):
        if taker is None:
            return 0.4
        return np.clip((taker.get_effective("free_kick") * 0.4 +
                        taker.get_effective("crossing") * 0.4 +
                        taker.get_effective("decisions") * 0.2) / 20.0, 0.2, 1.0)

    def _corner_shot_type(self):
        r = random.random()
        if r < 0.14:
            return "header_close"
        if r < 0.58:
            return "header_mid"
        return "header_far"

    def _simulate_corner(self, team, opponent, team_idx, minute, form, motiv,
                         stage_mod, red, red_min, phase):
        """Deliver a corner: short corner, delivery, or clearance."""
        # v12.4: every corner is narrated here, once, from the real count.
        # Before, only one of the three corner paths printed a line, so the
        # log showed fewer corners than the stats, and the random phrase
        # pool could open with "Another corner" on a side's first corner.
        seen = self.corners[team_idx]
        if seen == 0:
            phrases = ("CORNER! {t} win a corner.",
                       "CORNER! It's a corner to {t}.",
                       "CORNER! The ball goes behind - corner to {t}.",
                       "CORNER! {t} will have a chance from the corner.",
                       "CORNER! {t} - that's a corner.",
                       "CORNER! {t} earn a corner through persistence.",
                       "CORNER! {t} force the issue and win a corner.",
                       "CORNER! {t} get a corner out of nothing.",
                       "CORNER! {t} will take it from the corner flag.",
                       "CORNER! {t} press forward and win a corner.",
                       "CORNER! It's all happening - corner to {t}.",
                       "CORNER! {t} win a corner from the right.")
        else:
            phrases = ("CORNER! Another corner for {t}.",
                       "CORNER! {t} win another corner.",
                       "CORNER! Corner to {t} once more.",
                       "CORNER! Another chance for {t} from the set piece.",
                       "CORNER! {t} win another set-piece.",
                       "CORNER! {t} keep the pressure on and win a corner.",
                       "CORNER! {t} are piling on the pressure - corner.",
                       "CORNER! {t} win a corner, a good chance here.",
                       "CORNER! Corner kick for {t} - a chance to load the box!",
                       "CORNER! {t} win a corner, and the big men come forward!",
                       "CORNER! The crowd rises as {t} win another corner!",
                       "CORNER! Corner to {t}. This is where set-piece drills pay off!")
        self._add_event(minute, phrases[seen % len(phrases)].format(t=team.name), key=False)
        self.corners[team_idx] += 1
        self.set_piece_events.append((minute, team.name, "corner"))

        if random.random() < 0.15:
            return "short"

        taker = self._best_set_piece_taker(team)
        attacker = self._pick_header_attacker(team)
        defender = self._best_headed_defender(opponent)
        delivery = self._delivery_quality(taker)

        # most deliveries are cleared or scrambled, but ~35% produce a real
        # attempt on goal in real football (v8.3: retuned from ~11%)
        if random.random() < 0.33:
            # contested defensive header on the clearing route (55% of clears)
            if random.random() < 0.55:
                self._aerial_duel(attacker, defender, delivery)
            return "cleared"

        tname = taker.name if taker else "the taker"
        self._add_event(minute, _pick("CORNER_SWING", p=tname, t=team.name, o=opponent.name), key=False)

        if not self._aerial_duel(attacker, defender, delivery):
            return "cleared"

        self.corner_shots[team_idx] += 1
        force_type = self._corner_shot_type()
        self._process_shot(team, opponent, attacker, minute, team_idx,
                           form, motiv, stage_mod, red, red_min, 1, phase,
                           route="corner", force_header=True, force_type=force_type,
                           set_piece=True, assist=taker if taker else None)
        return "shot"

    def _simulate_free_kick(self, team, opponent, team_idx, minute, form, motiv,
                            stage_mod, red, red_min, phase, carrier=None, in_box=False):
        """Free kick restart: penalty, direct attempt, delivery, or quick restart."""
        if in_box:
            self.penalties[team_idx] += 1
            self.set_piece_events.append((minute, team.name, "penalty"))
            self._simulate_penalty(team, opponent, team_idx, minute, form, motiv,
                                   stage_mod, red, red_min)
            return "penalty"

        self.set_piece_events.append((minute, team.name, "free_kick"))
        dangerous = False
        if carrier is not None:
            dangerous = (carrier.position in ("ST", "LW", "RW") and
                         self._position_distance(carrier) < 0.5)

        if not dangerous:
            # v9.2: free kicks used to be a dead restart - raise the swing-in
            # rate so set-piece goals climb back toward the real ~30-35% share.
            # v11.2: free kicks produced 2.2 shots a team, double real life.
            if random.random() < 0.06:
                taker = self._best_set_piece_taker(team)
                attacker = self._pick_header_attacker(team)
                defender = self._best_headed_defender(opponent)
                tname = taker.name if taker else "the taker"
                self._add_event(minute, _pick("FREE_KICK_SWING", p=tname, t=team.name, o=opponent.name), key=False)
                delivery = self._delivery_quality(taker)
                if self._aerial_duel(attacker, defender, delivery):
                    self.fk_shots[team_idx] += 1
                    self._process_shot(team, opponent, attacker, minute, team_idx,
                                       form, motiv, stage_mod, red, red_min, 1, phase,
                                       route="free_kick", force_header=True,
                                       force_type="header_far", set_piece=True,
                                       assist=taker if taker else None)
                    return "shot"
            return "restart"

        r = random.random()
        # v9.2: a dangerous free kick is a genuine scoring chance in real
        # football (~0.10 xG). Lift the direct-shot and swing-in frequencies so
        # dead-ball goals aren't a rounding error.
        if r < 0.14:
            taker = self._best_set_piece_taker(team)
            if taker:
                tname = taker.name
                gk = opponent.get_gk()
                self._add_event(minute, _pick("FK_POTENTIAL", p=tname, t=team.name,
                                              gk=gk.name if gk else "the keeper",
                                              o=opponent.name), key=False)
                self.fk_shots[team_idx] += 1
                self._process_shot(team, opponent, taker, minute, team_idx,
                                   form, motiv, stage_mod, red, red_min, 1, phase,
                                   route="free_kick", force_type="free_kick", set_piece=True)
                return "shot"
        if r < 0.55:
            taker = self._best_set_piece_taker(team)
            attacker = self._pick_header_attacker(team)
            defender = self._best_headed_defender(opponent)
            tname = taker.name if taker else "the taker"
            self._add_event(minute, _pick("FREE_KICK_SWING", p=tname, t=team.name, o=opponent.name), key=False)
            delivery = self._delivery_quality(taker)
            if self._aerial_duel(attacker, defender, delivery):
                self.fk_shots[team_idx] += 1
                self._process_shot(team, opponent, attacker, minute, team_idx,
                                   form, motiv, stage_mod, red, red_min, 1, phase,
                                   route="free_kick", force_header=True,
                                   force_type="header_far", set_piece=True)
                return "shot"
        return "restart"

    def _simulate_penalty(self, team, opponent, team_idx, minute, form, motiv,
                          stage_mod, red, red_min):
        on_pitch = [p for p in team.on_pitch() if p.position != "GK"]
        if not on_pitch:
            return
        taker = max(on_pitch, key=lambda p: p.get_effective("finishing") * 0.4 +
                                            p.get_effective("composure") * 0.4 +
                                            p.get_effective("long_shots") * 0.2)
        self._process_shot(team, opponent, taker, minute, team_idx,
                           form, motiv, stage_mod, red, red_min, 1, "FINAL_THIRD",
                           route="penalty", is_penalty=True, set_piece=True)

    def _handle_foul_kick(self, team, opponent, team_idx, minute, form, motiv,
                          stage_mod, red, red_min, phase, carrier, in_box=None):
        if in_box is None:
            in_box = False
            if carrier is not None:
                in_box = (carrier.position in ("ST", "LW", "RW") and
                          self._position_distance(carrier) < 0.35 and
                          random.random() < 0.032)
        if in_box:
            # v9.1: a box foul is a penalty, not a free kick - announce the
            # award so the restart reads like a real broadcast.
            self._add_event(minute, _pick("PENALTY_AWARD", p=carrier.name, t=team.name, o=opponent.name))
        self._simulate_free_kick(team, opponent, team_idx, minute, form, motiv,
                                 stage_mod, red, red_min, phase, carrier=carrier, in_box=in_box)

    def _process_shot(self, team, opponent, shooter, minute, team_idx,
                      form, motiv, stage_mod, red, red_min, chain_length, phase="SETTLED",
                      route="open_play", force_header=False, force_type=None,
                      is_penalty=False, assist=None, set_piece=False):
        # keepers never take shots (they only release the ball after build-up)
        if shooter is None or shooter.position == "GK":
            return None
        # defensive guard: a player taken off (sub/injury/red) is never the
        # credited shooter, whatever path selected them. Re-pick from live
        # outfielders so a stale reference can never star an off-field player.
        live = [p for p in team.on_pitch() if p.position != "GK"]
        if live and shooter.name not in {p.name for p in live}:
            self._process_shot_guard_triggers += 1
            shooter = max(live, key=lambda p: p.get_effective("finishing") * 0.4 +
                         p.get_effective("composure") * 0.3 +
                         p.get_effective("long_shots") * 0.3)
        # v11.4: a scorer can never assist his own goal.  The chain builder can
        # hand back the same player who then finishes the move, which produced
        # "assisted by Alex Rufer" on Alex Rufer's goal.
        if assist is not None and assist.name == shooter.name:
            assist = None
        self.total_shots[team_idx] += 1
        shooter.shots += 1
        self._move_ball(shooter)
        self._shot_outcome = None
        if not hasattr(self, "_process_shot_guard_triggers"):
            self._process_shot_guard_triggers = 0

        if is_penalty:
            shot_type = "penalty"
        elif force_type:
            shot_type = force_type
        else:
            # v8.5: an open-play header only materialises on a genuine delivery
            # into the box (cross/through-ball assist); otherwise the chance is
            # named by where the shooter actually is.
            dist = self._position_distance(shooter)
            cq = self._chance_quality(team, opponent, chain_length, phase, assist)
            # v11.0: open-play headers are ~12% of shots in real football; the
            # old 0.35 made every third box chance a header.
            header_rate = {"direct": 0.17, "gegenpress": 0.12,
                           "possession": 0.07, "balanced": 0.10,
                           "counter": 0.08}.get(team.style, 0.10)
            is_header = force_header or (assist is not None and dist <= 0.35
                                         and random.random() < header_rate)
            shot_type = self._determine_shot_type(shooter, is_penalty, is_header,
                                                  chain_length, dist, cq, phase,
                                                  team.style)
        base_xg = self.SHOT_BASE_XG.get(shot_type, 0.08)
        # v8.3: set-piece headers aren't the gilt-edged chances they used to be.
        # Real corner shots average ~0.10-0.14 xG (Opta) and corners only become
        # goals ~3.5% of the time. Swung-in free-kick headers convert even less
        # often than corner headers, so scale them independently.
        if set_piece and shot_type in ("header_close", "header_mid", "header_far"):
            base_xg *= 1.0 if route == "corner" else 0.82

        finisher_quality = (shooter.get_effective("finishing") * 0.45 +
                            shooter.get_effective("composure") * 0.35 +
                            shooter.get_effective("long_shots") * 0.2) / 20.0

        form_mod = form * motiv * stage_mod
        fatigue_mod = 0.9 + 0.1 * shooter.fatigue_factor()

        mental_boost = (shooter.get_effective("decisions") * 0.3 +
                        shooter.get_effective("anticipation") * 0.2) / 20.0

        final_xg = base_xg * finisher_quality * form_mod * fatigue_mod * (0.7 + 0.3 * mental_boost)

        # v9.7: CBs don't score from open play - they're not in scoring positions
        # unless it's a set piece (corner/free_kick). This prevents CB open-play
        # goals while preserving their legitimate set-piece aerial threat.
        if not is_penalty and not set_piece and shooter.position == "CB":
            final_xg *= 0.15  # severe penalty for CB open-play shots

        # v7.4 realism: the stronger side manufactures the clearer chances
        # (a modest elo-differential beat factor for scoring games, not possession)
        # v10.0 calibration: raised 0.00070 with a 0.76-1.70 clip to 0.00100 with
        # a 0.70-1.90 clip - the old factor could not convert a 200-350 Elo gap
        # into enough decisive wins (those bands still drew at 37%).
        quality_gap = float(np.clip(1.0 + (team.elo - opponent.elo) * 0.00100, 0.70, 1.90))
        # v8.2 parity openness: genuinely-even ties are open games, not cagey
        # snoozefests - give both sides a real creativity lift when the
        # strength gap is small, dialling it down as the gap grows.
        parity = float(np.clip(1.0 - abs(team.elo - opponent.elo) / 300.0, 0.0, 1.0))
        quality_gap *= 1.0 + 0.10 * parity
        final_xg *= quality_gap

        # big-game pressure: nerves hurt, ice-cold composure thrives.
        # v8.1: the occasion loads the nerves gauge (derbies/showpieces and
        # knockout ties tighten it; dead rubbers and mismatches loosen it)
        pr = self.pressure[team_idx]
        comp = shooter.get_effective("composure") / 20.0
        nerves = self.importance * pr * self.stage_factors["nerves_mult"]
        final_xg *= 1.0 - nerves * 0.18 + nerves * 0.35 * comp

        # tired heads scuff late chances
        mf = self._mental_fatigue(team, self.current_minute, self.match_end)
        final_xg *= 0.95 + 0.3 * mf

        # the man-marker breathing down his neck
        mname = self.marker_map.get(shooter.name)
        if mname:
            final_xg *= 0.97
            # v9.2: once the striker is on a brace the marker is let off the
            # leash - and the squeeze scales with his marking quality, so an
            # elite defender (Saliba/Konaté) clamps a hot striker far harder
            # than a minnow's centre-back. That's what stops 4/5-goal hauls
            # against strong defences while minnow blowouts still happen.
            if shooter.goals >= 2:
                marker = next((d for d in opponent.on_pitch() if d.name == mname), None)
                mp = (marker.get_effective("marking") / 20.0) if marker else 0.5
                # stronger clamp for brace/hat-trick attempts; also lower the floor
                final_xg *= (0.75 - 0.50 * mp)
                if base_xg >= 0.20:
                    final_xg = max(final_xg, base_xg * 0.08)

        # riding a momentum wave: chances fall more kindly for the confident side
        final_xg *= self._wave_factor(team_idx, "shot")

        if team_idx == 0 and not self.neutral_venue:
            # v10.6: 1.16 (from 1.06) carries the home advantage now that the
            # possession edge is back to a real ~52% - the crowd lifts the
            # quality of the home side's chances instead of its share of the ball.
            # Measured on 1000 national matches: home 34.6 / draw 33.6 /
            # away 31.8 with the old 1.10 / 0.98, against a real 44 / 26 / 30.
            final_xg *= self.CROWD_HOME * self.stage_factors["crowd_home"]
        elif team_idx == 1 and not self.neutral_venue:
            final_xg *= self.CROWD_AWAY * self.stage_factors["crowd_away"]  # v10.6: honest away drag (was 1.00)
        # v7.5 goal-timing curve: cagey opening, end-of-half surge,
        # gradual second-half build (replaces the older flat ramp)
        # v9.4: rebalanced against the real minute-by-minute goal split
        # (Opta, ~11/13/14/15/18/29% per 15-min block). The old ramp
        # front-loaded goals (0-15' too hot at ~13%, 76-90+' too cold at
        # ~19% vs real ~29% - stoppage-time goals are football's biggest
        # bucket). Opening dialled back, final stretch dialled up, mean kept.
        if minute <= 15:
            final_xg *= 0.60  # cagey opening - real 0-15' is the quietest block
        elif minute <= 30:
            final_xg *= 0.90
        elif minute <= 45:
            final_xg *= 1.10  # teams push for the break
        elif minute <= 60:
            final_xg *= 1.05  # regrouping after the restart
        elif minute <= 75:
            final_xg *= 1.15
        else:
            final_xg *= 1.55  # the finish approaches - games open up late

        # game state: trailing sides force it, comfortable leaders manage it (v7.1)
        sd_now = self.goals[0] - self.goals[1]
        my_lead = sd_now if team_idx == 0 else -sd_now
        if minute > 55:
            elo_adv = (team.elo - opponent.elo) / 400.0  # v7.5 comeback push
            strong_push = max(0.0, elo_adv)  # only the stronger side gets the full boost
            # v9.2: the flat "everyone pushes when trailing" boost is scaled by how
            # competitive the tie actually is. Real football's draw-inflation lives at
            # even gaps (0-0/1-1 are common), but a minnow a goal down to a giant does
            # NOT find a late equaliser - the game just stays 1-0 or the giant adds
            # more. This killed the excess 1-1/2-2 results at 250+ Elo gaps while
            # leaving genuinely-even ties untouched.
            comeback = max(0.0, 1.0 - abs(team.elo - opponent.elo) / 400.0)
            # v9.7: no trailing push if team has a red card - 10 men don't magically create more chances
            has_red = len(team.on_pitch()) < 11
            if my_lead <= -3:
                # v9.2: game already decided - the loser eases off (legs saved,
                # pride protected) and the winner manages it out. The old code
                # pushed every 2+ deficit at +7-19%, so 0-3 games ballooned
                # into 5-2/6-1 blowouts instead of winding down.
                final_xg *= 0.995
            elif my_lead <= -2:
                # trailing: NO xG boost. Real teams press but create lower-quality chances.
                # The "comeback" factor only reduces the *penalty* for being behind, doesn't add a bonus.
                final_xg *= 0.995 + 0.005 * comeback if not has_red else 0.99
            elif my_lead <= -1:
                # trailing: strong push for draws, scaled by how even the match is
                # favorites get small boost when trailing
                # v9.7: NO push if team has red card - 10 men don't get a comeback boost
                if has_red:
                    final_xg *= 0.95  # slight penalty for being a man down and trailing
                else:
                    final_xg *= 1.0 + (0.002 + 0.005 * comeback)  # very mild push for draws
            elif my_lead >= 2:
                final_xg *= 0.95
            elif my_lead >= 1:
                # leading: protect the lead aggressively
                manage = 0.98 - 0.02 * (1.0 - comeback)
                final_xg *= manage

# v8.5: calibrated scoring rate - real top-level football averages
        # ~2.9-3.0 goals/game in the 48-team era (real 2026: 2.96/match).
        # The raw xG chain overshoots that, so a single global calibration
        # factor keeps the scoreline distribution on the real curve while
        # preserving conversion / save ratios.
        final_xg = np.clip(final_xg * self.XG_CAL, 0.01, 0.95)

        # v9.2: a red card is football's single biggest luck/swing event. Real
        # data: a side reduced to ten loses ~2/3 of the time - its attack
        # collapses while it concedes more. The old flat ×0.85 + -0.12
        # possession barely moved the needle (10-men sides still avoided defeat
        # ~57%, real is ~30-40%). Scales by how much game is left: an early red
        # is a hammer blow, a 90th-minute one changes nothing. Uses the actual
        # on-pitch count so emergent second-yellow reds count too, not just the
        # scripted straight red.
        shooters_n = len(team.on_pitch())
        defenders_n = len(opponent.on_pitch())
        # v9.7: red card penalty applied EARLY, before game state adjustments.
        # This prevents the "trailing push" from offsetting the red card penalty.
        # Also store red card state for game state logic.
        self._shooters_n = shooters_n
        self._defenders_n = defenders_n
        if shooters_n < 11:
            # v9.7: stronger early red penalty - real 10-men sides score ~40% less
            red_penalty = 0.45 + 0.55 * (minute / 90.0)
            final_xg *= red_penalty
        elif defenders_n < 11:
            # v9.7: stronger advantage for team vs 10 men
            red_bonus = 1.35 + 0.20 * (minute / 90.0)
            final_xg *= min(red_bonus, 1.8)

        shape_factor, _ = self._get_defensive_shape_factor(opponent)
        final_xg *= np.clip(1.0 / (0.7 + shape_factor * 0.3), 0.7, 1.2)

        # clutch: big-game players rise in the dying minutes (v7.0)
        final_xg *= self._clutch_mod(team_idx)

        # v9.2: a gilt-edged chance must keep its identity. The context stack
        # (finisher quality, fatigue, nerves, form, shape, game state) was
        # compounding to ~0.5, crushing a 0.62-xG header into a ~0.16 pot-shot
        # and flooding games with "worldie" goals from nowhere. Guarantee strong
        # chances convert at least half their nominal rate so the xG label stays
        # honest, scoring returns to the ~2.9 curve, and goals come from quality
        # positions instead of a low-xG lottery. v10.0: floor 0.56 calibrates the
        # aggregate to ~2.93 goals amid the reworked score-state pressure.
        # v10.1 fix: the gilt-edged floor above only guards base_xg >= 0.20, so
        # mid/range/long chances (the majority of shots) were crushed by the deep
        # context stack down to final_xg 0.002-0.009, then forced in at the 0.01
        # goal-roll floor - yielding a flood of 0.01-xG "worldie" goals (5.8% of
        # all goals sub-0.03 xG vs real ~2-3%). Give EVERY non-penalty shot a
        # floor tied to its base quality so the xG label stays honest: a 0.048
        # long_shot should bottom out around 0.02-0.03, never 0.002. Scripted
        # low-base shots (long_shot/free_kick/volley) get a stricter relative
        # floor than quality chances so they stay rare but not impossible.
        if not is_penalty:
            # v11.3: a side that owns the ball works it into better areas. The
            # engine gave a dominant team MORE shots of the SAME (or worse)
            # quality, so a 74%-possession, 21-shot game could finish on 0.75 xG
            # while the underdog's five shots were worth 0.90. Chance quality
            # now rises with the live share of possession.
            final_xg *= 1.0 + 0.30 * self._live_dominance(team_idx)
            # v10.6: the floors used to be pure functions of the shot type, so
            # they erased the strength gap the stack above had just built: a
            # giant's gilt-edged chance and a minnow's came out worth the same,
            # and the benchmark showed it (France beat San Marino only 86% of
            # the time by 2.6-0.5; real is ~95% by four).  Scaling the floors by
            # the same quality gap restores the mismatch in the one place that
            # actually sets most shots' xG.
            floor_gap = float(np.clip(quality_gap, self.FLOOR_GAP_LO, self.FLOOR_GAP_HI))
            if base_xg >= 0.20:
                final_xg = max(final_xg, base_xg * 0.56 * floor_gap)
            # v11.3: the near-zero floor let a busy but toothless side pile up
            # 21 shots for 0.6 xG. Real 20-shot games still clear ~1.0 xG.
            low_floor = base_xg * (0.34 if shot_type in ("long_shot", "free_kick", "volley") else 0.22)
            final_xg = max(final_xg, max(low_floor * floor_gap, 0.020))
            # v10.6: the floors above set almost every shot's xG, so the
            # real-curve calibration has to come after them (see SCORE_CAL).
            # Penalties are excluded - a spot kick keeps its 0.72-0.88.
            final_xg = max(final_xg * self.SCORE_CAL * self._match_tempo, 0.012)

        # v11.3: finishing form and the match edge describe the SHOOTING, not
        # the chances. Keeping them out of final_xg keeps the xG number honest
        # (a dominant 21-shot side can no longer be shown at 0.75 xG) while the
        # scoreline spread they create stays. They enter the goal roll below.
        if not is_penalty:
            finish_edge = self._finish_form[team_idx]
            finish_edge *= (1.0 + self._match_edge) if team_idx == 0 else (1.0 - self._match_edge)
            # a hot day should not turn into a 7-0; keep the swing sane
            finish_edge = float(np.clip(finish_edge, 0.55, 1.90))
        else:
            finish_edge = 1.0

        # v9.4: penalty cooldown - prevent multiple pens in same match
        # Applied BEFORE the penalty clamp so it actually suppresses
        if is_penalty:
            since_pen = minute - getattr(self, '_last_pen_min', -99.0)
            if since_pen < 10.0:
                final_xg *= 0.2 + 0.8 * (since_pen / 10.0)
        self._last_pen_min = minute if is_penalty else getattr(self, '_last_pen_min', -99.0)

        if is_penalty:
            # v11.0: spot kicks converted at ~0.70 all game; real is ~0.78.
            final_xg = np.clip(final_xg * 2.0, 0.76, 0.88)

        # v9.4: post-goal cooldown. Real football rarely produces a second
        # goal inside 2-3 minutes after one - teams reset from kick-off,
        # the conceding side reorganises, the scorer's side relaxes.
        # The old symmetric cooldown equalised both sides; real upsets
        # happen when the favourite dominates but concedes on a break.
        if not is_penalty:
            since_goal = minute - self._last_goal_min
            if 0.0 <= since_goal < 5.0:
                if self._last_goal_team == team_idx:
                    # Scoring team relaxes heavily
                    if since_goal < 2.0:
                        final_xg *= 0.15
                    else:
                        final_xg *= 0.15 + 0.85 * ((since_goal - 2.0) / 3.0)
                else:
                    # Conceding team: brief shell-shock then normal
                    if since_goal < 2.0:
                        final_xg *= 0.30
                    else:
                        final_xg *= 0.95

        self.xg[team_idx] += final_xg
        self.xg_by_phase[phase] += final_xg
        self.xg_by_shot_type[shot_type] += final_xg
        if shooter is not None:
            shooter.xg += final_xg

        gk = opponent.get_gk()
        if gk:
            save_skill = (gk.get_effective("reflexes") * 0.5 +
                          gk.get_effective("positioning") * 0.3 +
                          gk.get_effective("anticipation") * 0.2) / 20.0
        else:
            save_skill = 0.5

        # Penalties: keeper skill has minimal effect (~75-80% conversion)
        if is_penalty:
            keeper_factor = 1.0 + (0.50 - save_skill) * 0.08
        else:
            # v8.5: keepers genuinely keep the ball out. A shot-stopper's quality
            # suppresses the goal probability itself - an elite keeper converts a
            # gilt-edged chance into a save, a weak one lets more in. Centered on
            # the roster median (~0.5) so aggregate scoring is unchanged while the
            # identity of the man in goal visibly decides close matches.
            keeper_factor = 1.0 + (0.50 - save_skill) * 0.25
        scored = stats.bernoulli.rvs(np.clip(final_xg * keeper_factor * finish_edge, 0.01, 0.95)) == 1

        # v8.9: calibration log - every shot's model probability and raw outcome.
        # Excludes penalties (fixed 0.72-0.88) so the curve reflects open play;
        # the keeper factor is logged too so calibration can be checked both raw
        # (final_xg vs goal rate) and effective (final_xg*keeper vs goal rate).
        if not is_penalty:
            self.shot_log.append((float(final_xg), float(keeper_factor), int(scored)))

        pht = "" if set_piece else self._phase_text(phase)

        if scored:
            self._last_goal_min = minute
            self._last_goal_team = team_idx
            self.sot[team_idx] += 1
            shooter.shots_on_target += 1
        else:
            # v8.5: on-target rate tuned toward real football (~35% of shots
            # on target; real 2026: 8.4 SoT from 24.5 shots). Whether the
            # effort is on target is a SHOOTER trait, not a keeper one -
            # accuracy comes from the striker, and higher-xG chances are more
            # likely to be directed goalwards. The keeper then decides how many
            # of those are saved (below), so a keeper's quality doesn't inflate
            # the on-target count itself.
            on_target_prob = np.clip(0.215 + final_xg * 0.50, 0.21, 0.62)
            on_target = stats.bernoulli.rvs(on_target_prob) == 1

            if on_target:
                self.sot[team_idx] += 1
                shooter.shots_on_target += 1
                if gk:
                    gk.saves += 1
                self._shot_outcome = "save"
                # v8.4: record whether the effort was close-range so the keeper
                # claims long efforts far more often than point-blank parries
                self._last_save_is_closer = shot_type in (
                    "one_on_one", "tap_in", "header_close", "open_play_close",
                    "close_range", "penalty", "volley")
                # momentum: a gilt-edged chance has been turned away - and kept out
                # v8.3: threat-weighted by chance quality (big xG = big swing)
                thr = min(1.6, 0.3 + final_xg * 1.5)
                self._momentum_shift(team_idx, 0.05, threat=thr)
                self._momentum_shift(1 - team_idx, -0.02, threat=thr)
                if shot_type == "one_on_one" and self._narration_budget > 0 and random.random() < 0.6:
                    if self._record_skill(minute, gk.name if gk else "GK", "goalkeeping", "KEEPER_SWEEP"):
                        self._add_event(minute, _pick("KEEPER_SWEEP", gk=gk.name if gk else "the keeper",
                                                      p=shooter.name, t=team.name) + pht)
                        self._narration_budget -= 2
                elif set_piece and shot_type in ("header_close", "header_mid", "header_far"):
                    self._add_event(minute, _pick("HEADER_SAVE", p=shooter.name, gk=gk.name if gk else "the keeper",
                                                  t=team.name, o=opponent.name) + pht)
                elif self.importance > 0.5 and minute > 70 and random.random() < 0.6:
                    self._add_event(minute, _pick("GREAT_SAVE", gk=gk.name if gk else "the keeper",
                                                  t=team.name, o=opponent.name) + pht)
                elif is_penalty:
                    self._add_event(minute, _pick("PENALTY_SAVE",
                                                  gk=gk.name if gk else "the keeper", p=shooter.name) + pht)
                else:
                    self._add_event(minute, _pick("SAVE", p=shooter.name, gk=gk.name if gk else "the keeper",
                                                  t=team.name, o=opponent.name) + pht)
                self.shots_detail.append((int(round(minute)), team_idx, float(final_xg),
                                          1, 0, 0, _shot_channel(shot_type, phase, route, team.style)))
                return

            # v11.0: the post was hit by 8% of off-target shots (~0.7 a game).
            # Real football hits the woodwork ~0.25 times a team per match.
            miss_desc = random.choices(
                ["wide", "over", "into the side netting", "deflected wide", "hits the post"],
                weights=[0.37, 0.32, 0.14, 0.14, 0.03])[0]
            thr = min(1.6, 0.3 + final_xg * 1.5)
            if miss_desc in ("deflected wide", "hits the post"):
                self._shot_outcome = "deflection"
                self._momentum_shift(team_idx, 0.05, threat=thr)
            else:
                self._shot_outcome = "miss"
                self._momentum_shift(1 - team_idx, 0.02, threat=thr)
            if miss_desc == "hits the post":
                self.woodwork[team_idx] += 1
                self._add_event(minute, _pick("POST", p=shooter.name, t=team.name) + pht)
            elif is_penalty:
                # a missed penalty must read like a spot kick, not a routine shot
                self._add_event(minute, _pick("PENALTY_MISS", p=shooter.name) + pht)
            elif set_piece and shot_type in ("header_close", "header_mid", "header_far"):
                self._add_event(minute, _pick("HEADER_MISS", p=shooter.name, t=team.name) + pht)
            elif final_xg >= 0.30 and random.random() < 0.65:
                # v7.5: gilt-edged chances that go begging deserve drama
                line = _pick("NEAR_MISS", p=shooter.name, t=team.name,
                             o=opponent.name) + pht
                if miss_desc == "deflected wide":
                    line = _DEFLECTED_MISS[self.total_shots[team_idx] % len(_DEFLECTED_MISS)].format(
                        p=shooter.name, t=team.name) + pht
                self._add_event(minute, line)
            else:
                line = _pick("SHOT_MISS", p=shooter.name, t=team.name) + pht
                if miss_desc == "deflected wide":
                    line = _DEFLECTED_MISS[self.total_shots[team_idx] % len(_DEFLECTED_MISS)].format(
                        p=shooter.name, t=team.name) + pht
                self._add_event(minute, line)
            if miss_desc in ("deflected wide", "hits the post") and random.random() < 0.78 and not set_piece:
                self._simulate_corner(team, opponent, team_idx, minute, form, motiv,
                                      stage_mod, red, red_min, phase)
            self.shots_detail.append((int(round(minute)), team_idx, float(final_xg),
                                      0, 0, int(miss_desc == "hits the post"),
                                      _shot_channel(shot_type, phase, route, team.style)))
            return

        self.goals[team_idx] += 1
        self._shot_outcome = "goal"
        goal_minute = int(round(minute))
        # v12.4: the same 45' label _add_event uses. A shot at 45.6' showed
        # 45' in the commentary but 46' in the goal list and was counted in
        # the second half by the half-time talk.
        if goal_minute == 46 and minute <= 46.0 and not self.second_half_kickoff:
            goal_minute = 45
        # v11.4: keep the real stoppage-time minute.  Re-rolling it to a random
        # 90+1..90+5 put goals in the wrong place in the timeline and could
        # show one after the moment the match should have ended.
        goal_minute = min(goal_minute, 90 + self.stoppage[1])
        self.goal_times[team_idx].append(goal_minute)

        # VAR / offside (v7.0): a small share of goals get chalked off.
        # The roll happens here (before any narration) so the on-pitch outcome
        # is fixed first; prints are ordered below to read like a broadcast.
        review, overturn = self._var_check(team_idx, goal_minute, is_penalty=is_penalty)
        if overturn:
            self.goals[team_idx] -= 1
            self.goal_times[team_idx].pop()
            self._shot_outcome = None
            # v12.4: a goal chalked off is not a shot on target.  The scored
            # branch above had already added it to SoT and to the shooter's
            # total, so the table stopped adding up (SoT = goals + saves) and
            # the scorer kept the rating credit.  Argentina 4-1 France read
            # "on target 8" with 4 goals and 3 saves: the 18' VAR goal.
            self.sot[team_idx] = max(0, self.sot[team_idx] - 1)
            shooter.shots_on_target = max(0, shooter.shots_on_target - 1)
            self.var_checks.append((int(round(minute)), team_idx, True))
            # v10.4: announce the goal on the pitch BEFORE the review so the
            # disallowed goal reads like a broadcast, not a phantom review.
            self._add_event(goal_minute, _pick("GOAL_PHANTOM", p=shooter.name, t=team.name,
                                               o=opponent.name) + pht, key=False)
            self._add_event(goal_minute, _pick("VAR_CHECK", t=self.teams[team_idx].name,
                                               o=self.teams[1 - team_idx].name), key=False)
            self._add_event(goal_minute, _pick("GOAL_DISALLOWED", t=self.teams[team_idx].name,
                                               o=self.teams[1 - team_idx].name), key=False)
            self.shots_detail.append((goal_minute, team_idx, float(final_xg),
                                      1, 0, 0, _shot_channel(shot_type, phase, route, team.style)))
            return

        # v7.3: own goals are rare - only deflection-prone situations count
        # (delivered balls, scrambles, headers/volleys). v9.2: rate raised to
        # the real ~2.3% of goals (was ~1.5%) - an own goal is one of the
        # day's luck events, and they were under-arriving.
        is_own_goal = False
        og_scorer = None
        og_eligible = (route in ("corner", "free_kick")
                       or shot_type in ("header_close", "header_mid", "header_far",
                                        "volley", "close_range", "tap_in", "long_range"))
        if not is_penalty and og_eligible:
            og_p = 0.022 * (1.6 if route in ("corner", "free_kick") else 1.0)
            if random.random() < og_p:
                og_pool = [p for p in opponent.on_pitch() if p.position in ("CB", "LB", "RB")]
                if not og_pool:
                    og_pool = [p for p in opponent.on_pitch() if p.position != "GK"]
                if og_pool:
                    og_scorer = random.choice(og_pool)
                    is_own_goal = True
                    self.own_goals[team_idx] += 1

        # v8.4: assists are only ever credited to the player who actually made
        # the final pass or set-piece delivery. There is no random "any
        # teammate" attribution - if nobody played the ball (won it solo,
        # carried it himself, or a rebound fell to him), the goal is unassisted.
        assist_str = " assisted by {0}".format(assist.name) if assist else ""
        # v12.4: the scorer's role used to be printed after the assist line,
        # so it read as if it belonged to the man who passed ("assisted by
        # Messi (Complete Forward)"). The goal line already names the scorer,
        # so the role is dropped here.
        desc = SHOT_DESC.get(shot_type, "")
        if is_own_goal:
            goal_line = _pick("OWN_GOAL", p=og_scorer.name, t=team.name, o=opponent.name)
            self._add_event(goal_minute, "{0}{1}".format(goal_line, pht))
        elif set_piece and is_penalty:
            goal_line = _pick("PENALTY_GOAL", p=shooter.name, t=team.name, o=opponent.name,
                              d=desc, desc=desc)
            self._add_event(goal_minute,
                "{0} ({1:.2f} xG){2}{3}".format(goal_line, final_xg, pht, assist_str))
        elif set_piece and shot_type == "free_kick":
            goal_line = _pick("FK_GOAL", p=shooter.name, t=team.name, o=opponent.name,
                              d=desc, desc=desc)
            self._add_event(goal_minute,
                "{0} ({1:.2f} xG){2}{3}".format(goal_line, final_xg, pht, assist_str))
        elif set_piece:
            goal_line = _pick("SETPIECE_GOAL", p=shooter.name, t=team.name, o=opponent.name,
                              d=desc, desc=desc, rt=route.replace("_", " "))
            self._add_event(goal_minute,
                "{0} ({1:.2f} xG){2}{3}".format(goal_line, final_xg, pht, assist_str))
        else:
            score_self = self.goals[team_idx] - 1
            score_opp = self.goals[1 - team_idx]
            is_header = shot_type.startswith("header")
            goal_base = "GOAL_HDR" if is_header else "GOAL"
            if score_self > score_opp:
                goal_pool = (goal_base, "GOAL_EXT")
            elif score_self == score_opp:
                goal_pool = (goal_base, "GOAL_FIRST" if score_self == 0 else "GOAL_LEAD")
            elif score_self == score_opp - 1:
                goal_pool = (goal_base, "GOAL_EQUALIZER")
            else:
                goal_pool = (goal_base, "GOAL_ARREARS")
            goal_line = _pick(goal_pool, p=shooter.name, t=team.name, o=opponent.name, d=desc, desc=desc)
            self._add_event(goal_minute,
                "{0} ({1:.2f} xG){2}{3}".format(goal_line, final_xg, pht, assist_str))

        # v9.3: for a check that stands, the goal line leads and the review
        # follows - a broadcast announces the goal first, then the clearance.
        if review:
            self.var_checks.append((int(round(minute)), team_idx, False))
            self._add_event(goal_minute, _pick("VAR_CHECK", t=self.teams[team_idx].name,
                                               o=self.teams[1 - team_idx].name), key=False)
            self._add_event(goal_minute, _pick("VAR_GOAL", t=self.teams[team_idx].name), key=False)

        if is_own_goal:
            self.own_goal_details.append({
                "minute": goal_minute, "scorer": og_scorer.name, "team": team.name,
                "xg": final_xg, "route": route,
            })
        else:
            shooter.goals += 1
            shooter.tournament_goals += 1
            if assist:
                assist.assists += 1
            # v11.0: a hat-trick gets its own line - the biggest individual
            # moment of most matches was going unremarked.
            if shooter.goals == 3:
                self._add_event(goal_minute, _pick("HATTRICK", p=shooter.name, t=team.name), key=False)

        self.goal_details.append({
            "minute": goal_minute,
            "scorer": og_scorer.name if is_own_goal else shooter.name,
            "team": team.name, "xg": final_xg, "shot_type": shot_type,
            "chain_length": chain_length,
            # v11.4: an own goal has no assist - the credit belongs to the
            # defender's error, not to the last attacker who passed the ball.
            "assist": (assist.name if assist else None) if not is_own_goal else None,
            "is_penalty": is_penalty,
            "route": route, "is_own_goal": is_own_goal,
            "is_sub": (shooter.name in {e[2] for e in team.subs_events}) if not is_own_goal else False,
            "sub_goal": (shooter.name in {e[2] for e in team.subs_events}) if not is_own_goal else False,
        })
        self.goal_routes[route] += 1
        if is_penalty:
            self.penalty_goals[team_idx] += 1

        team.goals += 1
        if is_penalty:
            tag = " (Penalty)"
        elif is_own_goal:
            tag = " (OG)"
        elif route == "corner":
            tag = " (Corner)"
        elif route == "free_kick":
            tag = " (Free kick)"
        else:
            tag = ""
        assist_str = " a/s {0}".format(assist.name) if assist and not is_own_goal else ""
        team.goal_summary.append((goal_minute,
                                  og_scorer.name if is_own_goal else shooter.name,
                                  tag, assist_str))

        self.shots_detail.append((goal_minute, team_idx, float(final_xg),
                                  1, 1, 0, _shot_channel(shot_type, phase, route, team.style)))

        # v8.3: a goal scored against the run of play (while absorbing pressure)
        # is the biggest swing of all - the graph flips to the underdog
        absorbing = self._mom_threat[1 - team_idx] - self._mom_threat[team_idx]
        against_run = absorbing > 0.08
        goal_threat = 0.22 if not against_run else 0.30
        self._momentum_shift(team_idx, goal_threat)
        self._momentum_shift(1 - team_idx, -(goal_threat - 0.02))
        if against_run:
            self._add_event(goal_minute, _pick("AGAINST_RUN", t=team.name, o=opponent.name), key=False)

        # a late equaliser swings the whole game (v7.1)
        if minute > 55 and self.goals[team_idx] == self.goals[1 - team_idx] and random.random() < 0.8:
            self._momentum_shift(team_idx, 0.15)
            self._momentum_shift(1 - team_idx, -0.10)
            self._add_event(goal_minute, _pick("COMEBACK", t=team.name, o=opponent.name), key=False)

    def _determine_shot_type(self, shooter, is_penalty, is_header, chain_length,
                             distance=0.45, chance_quality=0.3, phase="SETTLED",
                             style="balanced"):
        """Pick the shot type from WHERE the chance was taken and HOW it was
        created, not just how many passes preceded it (v8.5).

        distance         - how far out the shooter is (0.15 .. 0.85)
        chance_quality   - how well the move opened up the defence:
                           1.0 a true through-ball / break, 0.0 a recycled ball
        """
        if is_penalty:
            return "penalty"
        if is_header:
            if distance <= 0.20:
                return "header_close"
            if distance <= 0.35:
                return "header_mid"
            return "header_far"
        finishing = shooter.get_effective("finishing")
        long_shots = shooter.get_effective("long_shots")
        dribbling = shooter.get_effective("dribbling")

        # a counter / through ball clear on goal becomes a one-on-one
        # v11.0: a one-on-one needs a ball played through - a solo first-touch
        # break is not a one-on-one. This also gives the through ball its assist.
        if phase == "COUNTER" and chain_length == 2 and chance_quality >= 0.45:
            counter_one_on_one = 0.70 if style == "gegenpress" else 0.55
            if random.random() < counter_one_on_one:
                return "one_on_one"
            return "open_play_close"

        if distance <= 0.15:
            # inside the six-yard box: only a genuinely created chance becomes
            # a tap-in. Recycled possession reaching a striker is a scuffed
            # effort, not a free pass at goal.
            if chance_quality >= 0.5 and random.random() < 0.35 + 0.25 * chance_quality:
                return "tap_in"
            if finishing > 13 and random.random() < 0.5:
                return "open_play_close"
            return random.choice(["header_close", "open_play_close", "tap_in"])

        if distance <= 0.30:
            # edge-of-the-box: wingers cut inside, strikers spin
            one_on_one_p = {"gegenpress": 0.50, "possession": 0.25}.get(style, 0.35)
            if chance_quality >= 0.65 and random.random() < one_on_one_p:
                return "one_on_one"
            if finishing > 14 and random.random() < 0.3:
                return "open_play_close"
            return random.choice(["open_play_close", "open_play_close", "open_play_mid"])

        if distance <= 0.50:
            # the midfield arc - only a genuine long-range merchant shoots here
            range_p = {"direct": 0.32, "gegenpress": 0.24,
                       "possession": 0.14}.get(style, 0.22)
            if long_shots > 14 and random.random() < range_p:
                return random.choice(["long_shot", "volley"])
            return random.choice(["open_play_mid", "open_play_far", "open_play_far"])

        # the rest are genuinely long shots / speculative volleys
        if style == "possession":
            return random.choice(["open_play_far", "open_play_far", "long_shot", "open_play_far"])
        if style == "direct":
            return random.choice(["long_shot", "long_shot", "long_shot", "volley"])
        return random.choice(["long_shot", "long_shot", "open_play_far", "volley"])

    def _live_dominance(self, team_idx):
        """Share of possession spells won so far, mapped to 0..1 dominance.

        v11.3: used to price chances. A team controlling the ball for long
        spells creates better chances, not simply more of them.
        """
        total = self.poss_wins[0] + self.poss_wins[1]
        if total < 4:
            return 0.0
        own = self.poss_wins[team_idx] / float(total)
        return float(np.clip((own - 0.5) * 2.0, 0.0, 1.0))

    def _chance_quality(self, team, opponent, chain_length, phase, assist):
        """How well the move actually opened the defence (v8.5).

        Recycled possession -> low. Through-balls / breaks onto goal -> high.
        """
        if chain_length <= 2 and phase in ("COUNTER", "TRANSITION"):
            if getattr(self, "_press_break", False):
                return 0.80
            return 0.85 if phase == "COUNTER" else 0.60
        if chain_length <= 2:
            return 0.45
        if chain_length == 3:
            return 0.55
        if chain_length >= 6:
            # long, recycled, keep-ball sequences rarely split the last line
            return 0.25
        return 0.40

    # ------------------------------------------------------------------
    # v12.0: SPATIAL FOUNDATION - places, movement, lanes, recovery
    # ------------------------------------------------------------------
    def _team_idx_of(self, player):
        if not self.teams:
            return None
        for i, t in enumerate(self.teams):
            if player in t.players:
                return i
        return None

    def _world_xy(self, player):
        """Put a player in one shared frame (team 0 attacks to the right)."""
        px = float(getattr(player, "px", 0.5))
        py = float(getattr(player, "py", 0.5))
        idx = self._pidx.get(id(player))
        if idx is None:
            idx = self._team_idx_of(player)
            if idx is None:
                return px, py
            self._pidx[id(player)] = idx
        if idx == 1:
            return 1.0 - px, 1.0 - py
        return px, py

    def _assign_slots(self, team, reset=False):
        """Give every player a starting place from his position and the shape."""
        groups = {}
        for p in team.on_pitch():
            groups.setdefault(p.position, []).append(p)
        slots = {}
        for pos, group in groups.items():
            bx, by = _SLOT_BASE.get(pos, (0.45, 0.5))
            n = len(group)
            for i, p in enumerate(group):
                mid = (n - 1) / 2.0
                if pos == "GK":
                    x, y = bx, 0.5
                elif pos in ("LB", "RB", "LW", "RW"):
                    x, y = bx, by
                elif pos == "ST":
                    y = 0.5 + (i - mid) * 0.26
                    x = bx - 0.03 * abs(i - mid)
                else:  # CB / CM spread across the middle
                    y = 0.5 + (i - mid) * 0.22
                    x = bx + (0.03 if i % 2 else 0.0)
                slots[p.name] = (float(np.clip(x, 0.03, 0.95)),
                                 float(np.clip(y, 0.07, 0.93)))
        team.spatial_slots = slots
        for p in team.on_pitch():
            x, y = slots.get(p.name, (0.45, 0.5))
            if reset or not hasattr(p, "px"):
                p.px, p.py = x, y

    def _init_spatial(self, team1, team2):
        self.space = PitchSpace()
        self._pidx = {}
        for i, team in enumerate((team1, team2)):
            for p in team.players:
                self._pidx[id(p)] = i
            self._assign_slots(team, reset=True)
        self._spatial_ready = True

    def _move_player(self, player, tx, ty, speed=1.0):
        """Move a player toward a target place at a limited step."""
        cx = float(getattr(player, "px", 0.45))
        cy = float(getattr(player, "py", 0.50))
        step = 0.075 * speed * random.uniform(0.75, 1.25)
        dx, dy = tx - cx, ty - cy
        d = float(np.hypot(dx, dy))
        if d <= step or d < 1e-6:
            player.px, player.py = float(tx), float(ty)
        else:
            player.px = cx + dx / d * step
            player.py = cy + dy / d * step
        player.px = float(np.clip(player.px, 0.02, 0.96))
        player.py = float(np.clip(player.py, 0.03, 0.97))

    def _move_ball(self, player):
        if getattr(self, "_spatial_ready", False) and player is not None \
                and hasattr(player, "px"):
            self.space.ball = (player.px, player.py)
            self.space.carrier = player

    def _advance_spatial(self, team, opponent, holder, phase="SETTLED"):
        """Move both teams one step toward their jobs for this spell (v12.0).

        The side in possession pushes forward by role and tactics. The other
        side slides its block toward the ball and squeezes the space between
        the lines. Nobody teleports: each player moves at a pace-limited step.
        """
        if not getattr(self, "_spatial_ready", False) or holder is None \
                or not hasattr(holder, "px"):
            return
        if not hasattr(team, "spatial_slots"):
            self._assign_slots(team, reset=True)
        if not hasattr(opponent, "spatial_slots"):
            self._assign_slots(opponent, reset=True)

        idx = 0 if team is self.teams[0] else 1
        bx, by = holder.px, holder.py

        ins = team.get_menality_instructions()
        sp = (team.tactical_state.get("shape_phase", "balanced")
              if hasattr(team, "tactical_state") else "balanced")
        push = {"push": 0.14, "attack": 0.10, "high": 0.12, "balanced": 0.05,
                "compact": 0.03, "low_block": -0.03}.get(sp, 0.05)
        push += (ins.get("line_height", 0.5) - 0.5) * 0.12
        if phase in ("COUNTER", "TRANSITION"):
            push += 0.06
        elif phase == "FINAL_THIRD":
            push += 0.04

        for p in team.on_pitch():
            sx, sy = team.spatial_slots.get(p.name, _SLOT_BASE.get(p.position, (0.45, 0.5)))
            if p.position == "GK":
                tx = 0.05 + 0.10 * max(0.0, bx - 0.5)
                ty = 0.5 + (by - 0.5) * 0.25
                self._move_player(p, tx, ty, 0.8)
                continue
            role_push = {"ST": 0.10, "LW": 0.06, "RW": 0.06, "CM": 0.04,
                         "LB": 0.06, "RB": 0.06, "CB": -0.03}.get(p.position, 0.0)
            pull = {"ST": 0.10, "LW": 0.04, "RW": 0.04, "CM": 0.22,
                    "LB": 0.06, "RB": 0.06, "CB": 0.18}.get(p.position, 0.12)
            # v12.1: the player adds his own run to the team shape
            rdx, rdy = self._individual_run(p, team, phase, bx, by)
            tx = sx + push + role_push + rdx
            ty = sy + (by - sy) * pull + rdy
            self._move_player(p, tx, ty,
                              1.0 + (p.get_effective("pace") - 10) * 0.02)

        # v12.1: the ball sits where the carrier ended up, not where he was
        # when the spell began.

        oins = opponent.get_menality_instructions()
        line_h = oins.get("line_height", 0.5)
        oshape = getattr(opponent, "defensive_shape", {})
        # v12.3: the style's own line height now moves the block, so a
        # gegenpress side holds a higher line than a counter side.
        line_h = 0.25 * line_h + 0.75 * oshape.get("line_height", line_h)
        ocompact = oshape.get("compactness", 0.7)
        opress = oshape.get("pressing", 0.6)
        obx, oby = 1.0 - bx, 1.0 - by      # ball in the defender's own frame
        outfield = [(p, opponent.spatial_slots.get(p.name,
                                                   _SLOT_BASE.get(p.position, (0.35, 0.5))))
                    for p in opponent.on_pitch() if p.position != "GK"]
        if outfield:
            mean_x = float(np.mean([s[0] for _, s in outfield]))
            block = float(np.clip(obx - 0.30 - 0.95 * (0.5 - line_h), 0.07, 0.70))
            shift = (block - mean_x) * 0.70
            # v12.1: a marker tracks his man instead of only his zone
            marked_by = {v: k for k, v in self.marker_map.items()}
            attackers = {p.name: p for p in team.on_pitch()}
            for p, (sx, sy) in outfield:
                tx = float(np.clip(sx + shift, 0.04, 0.85))
                ty = sy + (oby - sy) * (0.22 + 0.28 * opress)
                man = attackers.get(marked_by.get(p.name))
                if man is not None and hasattr(man, "px"):
                    tx = float(np.clip(tx + (man.px - sx) * 0.35, 0.04, 0.90))
                    ty = ty + (man.py - sy) * 0.35
                self._move_player(p, tx, ty,
                                  1.0 + (p.get_effective("pace") - 10) * 0.02)
            back = [p.px for p, _ in outfield if p.position in ("CB", "LB", "RB")]
            if back:
                self.space.def_line[1 - idx] = float(np.mean(back))
            else:
                self.space.def_line[1 - idx] = float(mean_x)
        gk = opponent.get_gk()
        if gk is not None:
            self._move_player(gk, 0.05, 0.5 + (oby - 0.5) * 0.20, 0.8)
        self._move_ball(holder)

    def _individual_run(self, p, team, phase, bx, by):
        """One player's own movement choice, on top of the team shape (v12.1).

        A winger cuts inside, a full-back overlaps, a midfielder drops to
        receive, a striker runs behind. Attributes and the match phase decide
        how often each one happens.
        """
        dx = dy = 0.0
        if p.position in ("LW", "RW"):
            if p.get_effective("dribbling") >= 13 and random.random() < 0.30:
                dy = (0.5 - p.py) * 0.90      # come inside onto the ball
                dx = 0.04
            elif random.random() < 0.20:
                dy = (1.0 - p.py) * 0.10      # stay wide, stretch the line
        elif p.position in ("LB", "RB"):
            if random.random() < 0.22 + 0.014 * p.get_effective("stamina"):
                dx = 0.15                     # overlap
                dy = (1.0 - p.py) * 0.06
        elif p.position == "CM":
            if phase == "FINAL_THIRD" and random.random() < 0.25:
                dx = 0.08                     # arrive in the box
            elif random.random() < 0.30:
                dx = -0.06                    # drop to receive
        elif p.position == "ST":
            behind = phase in ("COUNTER", "TRANSITION", "FINAL_THIRD")
            if random.random() < (0.25 if behind else 0.12) + 0.010 * p.get_effective("pace"):
                dx = 0.09                     # run behind the line
            elif random.random() < 0.18:
                dx = -0.06                    # drop deep to link play
        return dx, dy

    def _lane_gaps(self, passer, receiver, opponent):
        """Distance from each defender to the passing lane, world frame."""
        ax, ay = self._world_xy(passer)
        bx, by = self._world_xy(receiver)
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        gaps = {}
        for d in opponent.on_pitch():
            if d.position == "GK":
                continue
            wx, wy = self._world_xy(d)
            if L2 > 1e-6:
                t = ((wx - ax) * dx + (wy - ay) * dy) / L2
                if t < 0.02 or t > 1.04:
                    gaps[id(d)] = 1.0     # behind the passer, cannot cut it out
                    continue
                t = float(np.clip(t, 0.02, 1.0))
                g = float(np.hypot(wx - (ax + dx * t), wy - (ay + dy * t)))
                g = min(g, float(np.hypot(wx - bx, wy - by)) * 1.3)
            else:
                g = float(np.hypot(wx - bx, wy - by))
            gaps[id(d)] = g
        return gaps

    def _pass_reach(self, carrier, team=None):
        """The longest pass this player can realistically find (v12.1)."""
        reach = 0.45 + 0.026 * carrier.get_effective("passing")
        style = team.style if team is not None else "balanced"
        if style == "direct":
            reach += 0.10
        elif style == "counter":
            reach += 0.07
        elif style == "possession":
            reach -= 0.05
        elif style == "gegenpress":
            reach += 0.03
        return float(np.clip(reach, 0.35, 0.98))

    def _pass_kind(self, carrier, target):
        """Name the pass from its geometry: short, switch, long or through."""
        d = self._player_distance_factor(carrier, target)
        if target.position in ("ST", "LW", "RW") and carrier.position not in ("ST", "LW", "RW") and d > 0.30:
            return "through"
        if abs(getattr(target, "py", 0.5) - getattr(carrier, "py", 0.5)) > 0.45 and d > 0.30:
            return "switch"
        if d <= 0.28:
            return "short"
        if d >= 0.55:
            return "long"
        return "medium"

    def _pass_lane(self, passer, receiver, opponent):
        """How clear the passing lane is: 0 = blocked, 1 = wide open."""
        if not getattr(self, "_spatial_ready", False):
            return 0.6
        gaps = self._lane_gaps(passer, receiver, opponent)
        if not gaps:
            return 0.95
        return float(np.clip(min(gaps.values()) / 0.15, 0.0, 1.0))

    def _recoverer(self, team_idx, team):
        """Name the player who actually picks the ball up (v12.0)."""
        if not getattr(self, "_spatial_ready", False):
            p = team.get_ball_carrier()
            return (team_idx, p) if p is not None else None
        bx, by = self.space.ball
        if team_idx == 1:
            bx, by = 1.0 - bx, 1.0 - by
        pool = [p for p in team.on_pitch() if p.position != "GK"] or team.on_pitch()
        if not pool:
            return None
        best = min(pool, key=lambda p: np.hypot(getattr(p, "px", 0.5) - bx,
                                                (getattr(p, "py", 0.5) - by) * 0.75))
        return (team_idx, best)

    def _position_distance(self, player):
        """How far the player is from the goal he attacks (0 = on the line)."""
        dist_map = {"ST": 0.15, "LW": 0.30, "RW": 0.30, "CM": 0.45,
                    "LB": 0.55, "RB": 0.55, "CB": 0.65, "GK": 0.85}
        prior = dist_map.get(player.position, 0.5)
        if not getattr(self, "_spatial_ready", False):
            return prior
        px = getattr(player, "px", None)
        if px is None:
            return prior      # blend the live place with the positional prior
        return float(np.clip(0.55 * (1.0 - px) + 0.45 * prior - 0.02, 0.02, 0.98))

    def _player_distance_factor(self, p1, p2):
        if getattr(self, "_spatial_ready", False) and hasattr(p1, "px") and hasattr(p2, "px"):
            x1, y1 = self._world_xy(p1)
            x2, y2 = self._world_xy(p2)
            d = float(np.hypot(x1 - x2, (y1 - y2) * 0.75))
            return float(np.clip(d * 1.30, 0.03, 1.0))
        pos_dist = {
            ("ST", "ST"): 0.1, ("ST", "LW"): 0.2, ("ST", "RW"): 0.2,
            ("ST", "CM"): 0.35, ("ST", "CB"): 0.5, ("LW", "LW"): 0.1,
            ("LW", "CM"): 0.25, ("LW", "LB"): 0.2, ("RW", "RW"): 0.1,
            ("RW", "CM"): 0.25, ("RW", "RB"): 0.2, ("CM", "CM"): 0.15,
            ("CM", "CB"): 0.3, ("CB", "CB"): 0.1, ("CB", "GK"): 0.2,
        }
        key1 = (p1.position, p2.position)
        key2 = (p2.position, p1.position)
        return pos_dist.get(key1, pos_dist.get(key2, 0.4))

    def _best_nearby_defender(self, attacker, opponent):
        defenders = [p for p in opponent.on_pitch() if p.position != "GK"]
        if not defenders:
            return 8
        shape_factor, ins = self._get_defensive_shape_factor(opponent)

        # man-marking: the assigned marker contests the duel first
        marker_name = self.marker_map.get(attacker.name)
        marker = None
        if marker_name:
            marker = next((d for d in defenders if d.name == marker_name), None)
        if marker is not None and random.random() < 0.85:
            dist = self._player_distance_factor(attacker, marker)
            s = (marker.get_effective("tackling") * 0.40 +
                 marker.get_effective("marking") * 0.30 +
                 marker.get_effective("positioning") * 0.20 +
                 marker.get_effective("anticipation") * 0.10)
            s *= (1.3 - dist) * 1.15   # dedicated man-to-man tightness
            s *= shape_factor * 0.8
            s += 1.5
            if s > 18 and random.random() < 0.06:
                self._add_event(self.current_minute or 1,
                                _pick("MARKER_LOCKDOWN", p=marker.name, o=attacker.name,
                                      t=opponent.name), key=False)
            return s

        scored = []
        for d in defenders:
            dist = self._player_distance_factor(attacker, d)
            s = (d.get_effective("tackling") * 0.35 +
                 d.get_effective("marking") * 0.25 +
                 d.get_effective("positioning") * 0.2 +
                 d.get_effective("anticipation") * 0.2)
            s *= (1.3 - dist)
            s *= shape_factor * 0.8
            scored.append(s)
        best = max(scored) if scored else 8
        # an elite marker tied up on the star leaves a touch more space elsewhere
        if self.marker_map.get(attacker.name) and random.random() < 0.5:
            best *= 0.96
        return best

    def _get_interceptor(self, opponent, passer=None, receiver=None):
        defenders = [p for p in opponent.on_pitch() if p.position != "GK"]
        if not defenders:
            return None
        shape_factor, ins = self._get_defensive_shape_factor(opponent)
        weights = np.clip(np.array([p.get_effective("anticipation") * 0.4 +
                            p.get_effective("positioning") * 0.3 +
                            p.get_effective("tackling") * 0.3
                            for p in defenders], dtype=float), 0.0, None)
        weights *= shape_factor
        # v12.0: the man standing in the lane reads the ball, not a random
        # defender. Tight to the lane or the receiver means a real cut-out.
        if passer is not None and receiver is not None \
                and getattr(self, "_spatial_ready", False):
            gaps = self._lane_gaps(passer, receiver, opponent)
            for i, d in enumerate(defenders):
                g = gaps.get(id(d), 0.4)
                weights[i] *= (1.0 + 2.2 * max(0.0, 0.18 - g) / 0.18)
        weights = np.clip(weights, 0.0, None)
        if weights.sum() == 0:
            return random.choice(defenders)
        weights /= weights.sum()
        return defenders[np.random.choice(len(defenders), p=weights)]

    def _get_fouling_player(self, team):
        # v8.9: include attackers - forwards commit fouls (high press, holding
        # up, shirt tugs) and get booked too. Defenders & midfielders are still
        # far more likely to stop play, but a winger pressing or a striker
        # chasing back earns the odd card, matching real positional distribution.
        pool = [p for p in team.on_pitch() if p.position != "GK"]
        if not pool:
            return None
        weights = np.array([p.attrs.get("aggression", 10) for p in pool], dtype=float)
        for i, p in enumerate(pool):
            if p.position in ("ST", "LW", "RW"):
                weights[i] *= 0.35
            # v9.1: a player already on a yellow plays safer - they commit
            # far fewer fouls, so second-yellow dismissals stay rare.
            if p.yellow_cards >= 1:
                weights[i] *= 0.5
        if weights.sum() == 0:
            return random.choice(pool)
        weights /= weights.sum()
        return pool[np.random.choice(len(pool), p=weights)]

    def _handle_interception(self, opponent, interceptor):
        if interceptor:
            interceptor.interceptions += 1
            interceptor.drain_stamina_action("tackle")
            # v12.0: the man who wins it starts the next move.
            idx = self._team_idx_of(opponent)
            if idx is not None:
                self._recovery = (idx, interceptor)
                self._move_ball(interceptor)

    def _booking_chance(self, base, fouler):
        """Probability a foul earns a yellow. v9.1: a player already booked is
        given far more leeway by the referee - the second yellow stays a rare,
        dramatic moment rather than a cascade. v9.6: yellow card clustering
        cooldown - refs don't hand out multiple yellows in quick succession."""
        # v11.2: 22% of fouls were being booked (real ~15%), which pushed
        # cards to 2.5 a team. Scale every foul's booking chance together.
        p = base * 0.74
        if fouler and fouler.yellow_cards >= 1:
            # v11.0: 0.5 left second yellows at ~29% of all reds (real ~65%).
            p *= 0.62
        # v12.4: a persistent fouler is booked more often. Before this a man
        # on his sixth foul of the match was still judged one foul at a time
        # (Camavinga fouled six times and never saw a card). The first two
        # v12.4: persistent infringement. The fourth foul in a match is a
        # bookable offence in the Laws, so an unbooked repeat offender is
        # booked far more often. It applies only while the player has no
        # card yet: raising the chance for a man already on a yellow sent
        # second yellows, and reds, out of the real band (0.61 a match).
        if fouler and fouler.yellow_cards == 0:
            n = getattr(fouler, "fouls_committed", 0)
            if n >= 4:
                p = max(p, 0.50)
            elif n == 3:
                p = max(p, 0.28)
        # v9.6: yellow card clustering cooldown - refs don't hand out multiple
        # yellows to the same team in quick succession (real refs manage cards)
        team_idx = 0 if fouler in self.teams[0].players else 1
        if fouler and self._last_yellow_min[team_idx] > -50:
            since_yellow = getattr(self, 'current_minute', 0) - self._last_yellow_min[team_idx]
            if since_yellow < 3.0:
                p *= 0.3 + 0.7 * (since_yellow / 3.0)
        return float(np.clip(p, 0.0, 1.0))

    def _note_foul(self, fouler):
        """v12.4: count a player's fouls this match for the persistent-foul rule."""
        if fouler is not None:
            fouler.fouls_committed = getattr(fouler, "fouls_committed", 0) + 1

    def _send_off(self, team, player, minute, team_idx):
        """Send a player off (second yellow or straight red). A dismissed man is
        added to `unavailable` and counted in the result's red-card totals."""
        if player is None:
            return
        player.red_cards += 1
        team.unavailable.add(player.name)
        self.extra_reds[team_idx] += 1
        self.red_card_log.append((int(round(minute)), player.name, team.name))

    def _add_event(self, minute, text, key=True, insert_at=None):
        """v12.4: `insert_at` puts an event back at an earlier slot. A foul that
        also hurts a man is booked AFTER the injury and substitution lines were
        written, so the card named a player who had already left the pitch.
        The booking roll must stay where it is, or the match stream changes,
        so the line is placed at the slot it belongs to instead."""
        m = int(round(minute))
        # v10.x: first-half stoppage time (45'00"-45'59") sits before the whistle -
        # label it "45'" not "46'", so it can't read as a second-half event
        # ahead of KICK-OFF.
        if m == 46 and minute <= 46.0 and not getattr(self, "second_half_kickoff", False):
            m = 45
        if not key:
            # v7.3: no identical commentary line twice in close succession
            recent = [t for _, t in self.events[-24:]]
            if recent.count(text) >= 2:
                return
        if insert_at is not None and 0 <= insert_at <= len(self.events):
            self.events.insert(insert_at, (m, text))
        else:
            self.events.append((m, text))
        if key:
            self.key_events.append((m, text))

    def _compute_final_stats(self, team1, team2, stage_mod):
        self.sot[0] = max(self.sot[0], self.goals[0])
        self.sot[1] = max(self.sot[1], self.goals[1])
        if self.total_shots[0] > 0:
            self.sot[0] = min(self.sot[0], self.total_shots[0])
        if self.total_shots[1] > 0:
            self.sot[1] = min(self.sot[1], self.total_shots[1])

        total_wins = self.poss_wins[0] + self.poss_wins[1]
        if total_wins > 0:
            emergent = 100.0 * self.poss_wins[0] / float(total_wins)
        else:
            emergent = 50.0
        # v7.3: possession reflects REAL match dynamics - the quality gap and
        # the scoreboard, with a natural spread instead of a ~50/50 pin.
        # A clearly stronger side holds 60-70%; a technical side keeps the ball
        # even when narrowly trailing; a defending team cedes it (v7.3 fix).
        qual_diff = team1.avg_rating() - team2.avg_rating()
        tech_style = (team1.get_technical_avg() - team2.get_technical_avg()) * 1.2
        goal_diff = self.goals[0] - self.goals[1]
        # v8.5: possession follows the flow of play - the stronger, more
        # technical side keeps the ball and trailing sides are NOT handed a
        # possession bonus that inflates their number without chances. A small
        # state term flavours it only slightly (a chasing side does grab a
        # little more of the ball late), but it must never invert the
        # possession-vs-outcome relationship the way -2.6/goal did.
        state_term = -goal_diff * 0.7
        baseline = 50.0 + qual_diff * 1.15 + tech_style + state_term
        # v10.2: anchor the box-score possession to WHO ACTUALLY HAD THE BALL.
        # The old formula weighted the rating/scoreboard baseline at 60% and the
        # live spell share at only 40%, so the number barely moved with the flow
        # of play - a side winning 63% of possession spells got shown at 28%
        # (Aruba 28% vs Australia 72% audit). Shots couple to spell share, so
        # possession and shots drifted apart. Emergent (spell share) is now the
        # anchor and quality/scoreboard only colour it mildly (x0.25), never
        # inverting the relationship.
        team1.possession = float(np.clip(
            emergent + (baseline - 50.0) * 0.25 + stats.norm.rvs(0, 2.5), 20, 85))
        team2.possession = 100.0 - team1.possession

        # v8.4: the box score must reflect what actually happened on the pitch,
        # not a post-hoc Poisson reroll. The engine now generates realistic
        # shot/foul/corner volume from the raw flow, so drop the fabricated
        # floors that could paper over a genuinely quiet match. We still clamp
        # shots to a sane minimum so SoT <= shots always holds and no match ever
        # reports fewer shots than goals (a logical impossibility).
        self.total_shots[0] = max(self.total_shots[0], self.goals[0])
        self.total_shots[1] = max(self.total_shots[1], self.goals[1])

    def _get_scorer_weights(self, team):
        """Calculate scoring weights for players on a team based on position and rating."""
        scorers = team.available_scorers()
        if not scorers:
            scorers = [p for p in (team.outfield() or team.players) if p.position != "GK"]
        pos_weight = {"GK": 0.0, "CB": 0.05, "LB": 0.6, "RB": 0.6, "CM": 0.9,
                      "DM": 0.7, "AM": 1.2, "LW": 1.1, "RW": 1.1, "ST": 1.4,
                      "CF": 1.3, "WF": 1.0, "WB": 0.8}
        weights = np.array([p.rating for p in scorers], dtype=float) ** 2.5
        pos_mult = np.array([pos_weight.get(p.position, 1.0) for p in scorers], dtype=float)
        weights = weights * pos_mult
        if weights.sum() > 0:
            weights /= weights.sum()
            return dict(zip(scorers, weights))
        return {}

    def _pick_random_scorer(self, team):
        """Pick a random scorer from team, weighted by position and rating."""
        scorers = team.available_scorers()
        if not scorers:
            scorers = [p for p in (team.outfield() or team.players) if p.position != "GK"]
        if not scorers:
            return None
        pos_weight = {"GK": 0.0, "CB": 0.05, "LB": 0.6, "RB": 0.6, "CM": 0.9,
                      "DM": 0.7, "AM": 1.2, "LW": 1.1, "RW": 1.1, "ST": 1.4,
                      "CF": 1.3, "WF": 1.0, "WB": 0.8}
        weights = np.array([p.rating for p in scorers], dtype=float) ** 2.5
        pos_mult = np.array([pos_weight.get(p.position, 1.0) for p in scorers], dtype=float)
        weights = weights * pos_mult
        weights /= weights.sum()
        return np.random.choice(scorers, p=weights)

    def _build_result(self, team1, team2, red1, red2, red1_min, red2_min):
        # v9.x: the live engine already played the match - real chances, VAR
        # checks, scorer credit, goal minutes. That IS the result. The old
        # NB+Binomial re-roll threw the actual scorers away, replaced them
        # with a random lottery and double-counted player goals, so the goal
        # timeline disagreed with the commentary and the final score.
        goals1 = team1.goals
        goals2 = team2.goals
        return {
            "goals1": goals1, "goals2": goals2,
            "goals1_ht": self.ht_goals[0], "goals2_ht": self.ht_goals[1],
            "shots1": self.total_shots[0], "shots2": self.total_shots[1],
            "sot1": self.sot[0], "sot2": self.sot[1],
            "poss1": team1.possession, "poss2": team2.possession,
            "cards1": self.cards[0], "cards2": self.cards[1],
            "corners1": self.corners[0], "corners2": self.corners[1],
            "fouls1": self.fouls[0], "fouls2": self.fouls[1],
            "times1": sorted(self.goal_times[0]), "times2": sorted(self.goal_times[1]),
            "xg1": self.xg[0], "xg2": self.xg[1],
            "red1": red1 + self.extra_reds[0], "red2": red2 + self.extra_reds[1],
            "red1_min": red1_min, "red2_min": red2_min,
            "pens1": self.penalties[0], "pens2": self.penalties[1],
            "pen_goals1": self.penalty_goals[0], "pen_goals2": self.penalty_goals[1],
            "corner_shots1": self.corner_shots[0], "corner_shots2": self.corner_shots[1],
            "fk_shots1": self.fk_shots[0], "fk_shots2": self.fk_shots[1],
            "goal_routes": dict(self.goal_routes),
            "own_goals": list(self.own_goals),
            "own_goal_details": list(self.own_goal_details),
            "woodwork": list(self.woodwork),
            "offsides": list(self.offsides),
            "poss_wins": list(self.poss_wins),
            "substitutions": list(self.substitutions),
            "importance": self.importance,
            "pressure": list(self.pressure),
            "marker_map": dict(self.marker_map),
            "ball_states": dict(self.ball_states),
            "tactical_fouls": list(self.tactical_fouls),
            "time_mgmt": list(self.time_mgmt),
            "momentum": [team1.momentum, team2.momentum],
            "momentum_trace": list(self.momentum_trace),
            "pos_events": list(self.pos_events),
            "shots_detail": list(self.shots_detail),
            "momentum_waves": list(self.momentum_waves_log),
            "wave_count": self.wave_count,
            "weather": self.weather,
            "matchup0": self.matchup.get((0, 1), {}).get("label", ""),
            "matchup1": self.matchup.get((1, 0), {}).get("label", ""),
            "var_checks": list(self.var_checks),
            "injuries": list(self.injuries),
            "stoppage": list(self.stoppage),
            "derby": self.derby,
            "neutral_venue": self.neutral_venue,
            "attendance": self.attendance,
            "occasion": self.occasion,
            "skill_events": list(self._skill_events),
            "ht_talks": list(self._ht_talk_log),
        }

    def assign_scorers(self, team, n_goals, times, opponent=None):
        if n_goals == 0:
            return []
        scorers = team.available_scorers()
        if not scorers:
            scorers = [p for p in (team.outfield() or team.players) if p.position != "GK"]
        all_outfield = team.outfield() or team.players
        # Identify subs
        sub_names = {e[2] for e in getattr(team, 'subs_events', [])}
        # Position-based weighting: CBs score far less in open play
        pos_weight = {"GK": 0.0, "CB": 0.05, "LB": 0.6, "RB": 0.6, "CM": 0.9,
                      "DM": 0.7, "AM": 1.2, "LW": 1.1, "RW": 1.1, "ST": 1.4,
                      "CF": 1.3, "WF": 1.0, "WB": 0.8}
        weights = np.array([p.rating for p in scorers], dtype=float) ** 2.5
        pos_mult = np.array([pos_weight.get(p.position, 1.0) for p in scorers], dtype=float)
        weights = weights * pos_mult
        weights /= weights.sum()
        result = []
        for i in range(n_goals):
            minute = times[i] if i < len(times) else random.randint(1, 90)
            if opponent and random.random() < 0.015:
                defs = opponent.defenders()
                if defs:
                    result.append((random.choice(defs), minute, False, True, None, False))
                    continue
            idx = np.random.choice(len(scorers), p=weights)
            player = scorers[idx]
            is_pen = random.random() < 0.04
            assist = None
            if not is_pen and random.random() < 0.65:
                candidates = [p for p in all_outfield if p.name != player.name]
                if candidates:
                    a_weights = np.array([p.rating for p in candidates], dtype=float) ** 1.5
                    a_weights /= a_weights.sum()
                    assist = candidates[np.random.choice(len(candidates), p=a_weights)]
            is_sub = player.name in sub_names
            result.append((player, minute, is_pen, False, assist, is_sub))
        return result

# ====================================================================
# ELO RATING SYSTEM
# ====================================================================

class EloRating:
    def __init__(self, k_factor=30):
        self.ratings = {}
        self.k_factor = k_factor

    def get_rating(self, team_name):
        return self.ratings.setdefault(team_name, 1500)

    def expected(self, r1, r2):
        return 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))

    def update(self, team1, team2, goals1, goals2):
        r1 = self.get_rating(team1.name)
        r2 = self.get_rating(team2.name)
        e1 = self.expected(r1, r2)

        if goals1 > goals2:
            s1, s2 = 1.0, 0.0
        elif goals2 > goals1:
            s1, s2 = 0.0, 1.0
        else:
            s1, s2 = 0.5, 0.5

        diff = abs(goals1 - goals2)
        bonus = self.k_factor * 0.4 * np.sign(goals1 - goals2) if diff >= 3 else 0

        self.ratings[team1.name] = max(1000, r1 + self.k_factor * (s1 - e1) + bonus)
        self.ratings[team2.name] = max(1000, r2 + self.k_factor * ((1 - s1) - (1 - e1)) - bonus)
        return self.ratings[team1.name], self.ratings[team2.name]

# ====================================================================
# PLAYER
# ====================================================================

_ATTR_NAMES = [
    "passing", "finishing", "dribbling", "first_touch", "tackling",
    "decisions", "positioning", "anticipation", "composure", "teamwork",
    "pace", "acceleration", "strength", "stamina_attr", "agility",
    "reflexes", "crossing", "long_shots", "heading", "marking",
    "vision", "creativity", "jumping", "free_kick",
]

_POS_ATTR_BIAS = {
    "GK": {"reflexes": 6, "positioning": 4, "decisions": 3, "tackling": -3,
            "finishing": -5, "dribbling": -3, "passing": -1, "crossing": -4,
            "long_shots": -3, "heading": -1, "marking": -1, "pace": -2,
            "acceleration": -2, "agility": 1, "strength": 1,
            "vision": 3, "creativity": -2, "jumping": 3, "free_kick": -4},
    "CB": {"heading": 4, "marking": 5, "tackling": 4, "strength": 3,
            "positioning": 3, "finishing": -3, "dribbling": -2, "crossing": -3,
            "long_shots": -2, "pace": -1, "agility": -1,
            "vision": 1, "creativity": -1, "jumping": 4, "free_kick": -3},
    "LB": {"pace": 3, "acceleration": 3, "crossing": 4, "tackling": 2,
            "stamina_attr": 2, "heading": -1, "marking": 1, "finishing": -3,
            "long_shots": -2, "positioning": 1,
            "vision": 1, "creativity": 1, "jumping": 1, "free_kick": 1},
    "RB": {"pace": 3, "acceleration": 3, "crossing": 4, "tackling": 2,
            "stamina_attr": 2, "heading": -1, "marking": 1, "finishing": -3,
            "long_shots": -2, "positioning": 1,
            "vision": 1, "creativity": 1, "jumping": 1, "free_kick": 1},
    "CM": {"passing": 3, "decisions": 3, "teamwork": 3, "tackling": 2,
            "first_touch": 2, "positioning": 2, "crossing": 1, "long_shots": 1,
            "finishing": -1, "heading": -1, "marking": 0,
            "vision": 3, "creativity": 3, "jumping": 1, "free_kick": 3},
    "LW": {"pace": 4, "acceleration": 4, "dribbling": 4, "crossing": 3,
            "agility": 3, "passing": 1, "first_touch": 2, "finishing": 1,
            "tackling": -2, "marking": -2, "heading": -1,
            "vision": 2, "creativity": 4, "jumping": 0, "free_kick": 2},
    "RW": {"pace": 4, "acceleration": 4, "dribbling": 4, "crossing": 3,
            "agility": 3, "passing": 1, "first_touch": 2, "finishing": 1,
            "tackling": -2, "marking": -2, "heading": -1,
            "vision": 2, "creativity": 4, "jumping": 0, "free_kick": 2},
    "ST": {"finishing": 5, "composure": 3, "heading": 3, "strength": 2,
            "long_shots": 2, "dribbling": 1, "first_touch": 1, "pace": 1,
            "tackling": -3, "marking": -3, "crossing": -2, "passing": -1,
            "vision": 1, "creativity": 2, "jumping": 4, "free_kick": 1},
}

_ATTR_RNG = np.random.default_rng(42)
_AGE_RNG = np.random.default_rng()


def _derive_age(rating, position):
    if position == "GK":
        base = 29 + (rating - 70) * 0.15
    elif rating >= 85:
        base = 29 + (rating - 85) * 0.2
    elif rating >= 75:
        base = 26 + (rating - 75) * 0.15
    else:
        base = 22 + (rating - 60) * 0.12
    return int(np.clip(round(base + _AGE_RNG.uniform(-2.5, 2.5)), 17, 37))


def _generate_attrs(rating, position, seed=None):
    base = (rating - 55) / 3.8
    bias = _POS_ATTR_BIAS.get(position, {})
    attrs = {}
    for aname in _ATTR_NAMES:
        offset = bias.get(aname, 0)
        raw = base + offset + _ATTR_RNG.normal(0, 1.8)
        attrs[aname] = int(np.clip(round(raw), 1, 20))
    return attrs


class Player:
    def __init__(self, name, player_type, position, rating=80, attrs=None, role=None, age=None):
        self.name = name
        self.type = player_type
        self.position = position
        self.role = role
        self.rating = rating
        self.attrs = attrs if attrs else _generate_attrs(rating, position)
        self.base_attrs = dict(self.attrs)
        self.height_cm = self._derive_height()
        self.age = age if age is not None else _derive_age(rating, position)
        self.career_day = False
        self.stamina = 100
        self.tournament_stamina = 100
        self.match_load = 0
        self.minutes_played = 0
        # v12.0: place on the pitch (own attacking frame)
        self.px = 0.5
        self.py = 0.5
        # injury + form profile (v7.0)
        self.injury_prone = float(np.clip(
            0.003 + max(0, self.age - 24) * 0.0005 + random.uniform(0, 0.008), 0.003, 0.03))
        self.minor_knock = 0            # game-minute of a knock; 0 = fully fit
        self.is_injured = False
        self.matches_out = 0
        self.form = 0.0                 # cross-match form, -3 .. +3
        self.hot_streak = 0             # consecutive matches producing big form (v8.0)
        # physio profile (v8.0)
        self.career_injuries = 0        # serious injuries sustained
        self.niggles = 0                # minor knocks accrued recently
        self.returning = 0              # match number back from a layoff (0 = fully fit)
        self.clutch = random.random()   # rises to big moments, 0..1
        self.goals = 0
        self.tournament_goals = 0
        self.assists = 0
        self.shots = 0
        self.shots_on_target = 0
        self.xg = 0.0
        self.yellow_cards = 0
        self.red_cards = 0
        self.saves = 0
        self.shootout_saves = 0
        self.tackles_won = 0
        self.tackles_lost = 0
        self.interceptions = 0
        self.passes_completed = 0
        self.passes_attempted = 0
        self.dribbles_completed = 0
        self.dribbles_attempted = 0
        self.key_passes = 0
        self.aerials_won = 0
        self.aerials_lost = 0

    def get_effective(self, attr_name):
        base = self.base_attrs.get(attr_name, 10)
        ff = self.fatigue_factor()
        val = base * ff
        if self.career_day:
            val += 2.0
        if self.minor_knock:
            val *= 0.92            # playing through pain (v7.0)
        if self.is_injured:
            val *= 0.72            # v7.3: seriously hurt but staying on is costly
        if self.form:
            val += self.form * 0.4 # form streak carryover (v7.0)
        if self.returning > 0:
            val *= 0.95           # v8.0: easing back from a layoff
        return val

    def _derive_height(self):
        """Deterministic height from position + strength/jumping, 165-200 cm."""
        h_map = {"GK": 5, "CB": 7, "ST": 4, "LB": 2, "RB": 2, "CM": 0, "LW": -2, "RW": -2}
        height = (175 + h_map.get(self.position, 0)
                  + (self.base_attrs.get("strength", 10) - 10) * 1.3
                  + (self.base_attrs.get("jumping", 10) - 10) * 0.7)
        return int(np.clip(round(height), 165, 200))

    def avg_technical(self):
        vals = [self.get_effective(a) for a in ("passing", "finishing", "dribbling", "first_touch", "tackling")]
        return float(np.mean(vals))

    def avg_mental(self):
        vals = [self.get_effective(a) for a in ("decisions", "positioning", "anticipation", "composure", "teamwork")]
        return float(np.mean(vals))

    def avg_physical(self):
        vals = [self.get_effective(a) for a in ("pace", "acceleration", "strength", "stamina_attr", "agility")]
        return float(np.mean(vals))

    def drain_stamina(self, minutes):
        rate = {"GK": 0.35, "CB": 0.65, "LB": 0.85, "RB": 0.85,
                "CM": 0.80, "LW": 0.90, "RW": 0.90, "ST": 0.75}
        self.stamina = max(0, self.stamina - rate.get(self.position, 0.80) * minutes)
        self.minutes_played += minutes

    def drain_stamina_action(self, action_type):
        costs = {
            "sprint": 0.18, "dribble": 0.12, "tackle": 0.10,
            "pass": 0.04, "header": 0.06, "shot": 0.08,
            "clearance": 0.05, "jockey": 0.06, "positioning": 0.03,
            "save": 0.05, "kick": 0.03,
        }
        self.stamina = max(0, self.stamina - costs.get(action_type, 0.05))

    def fatigue_factor(self):
        if self.stamina >= 70:
            return 1.0
        elif self.stamina >= 40:
            return 0.95 + 0.05 * (self.stamina - 40) / 30.0
        else:
            return 0.80 + 0.15 * self.stamina / 40.0

    def effective_attrs(self):
        ff = self.fatigue_factor()
        return {a: self.base_attrs[a] * ff for a in _ATTR_NAMES}

    def conversion_rate(self):
        curves = {
            "World Class": (5, 8),
            "Good Striker": (4, 10),
            "Elite Midfielder": (3, 12),
        }
        a, b = curves.get(self.type, (2, 15))
        return stats.beta.rvs(a=a, b=b)

# ====================================================================
# TEAM
# ====================================================================

_FORMATION_POS_MAP = {
    "4-4-2":  {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 2, "LW": 1, "RW": 1, "ST": 2},
    "4-3-3":  {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 3, "LW": 1, "RW": 1, "ST": 1},
    "3-5-2":  {"GK": 1, "CB": 3, "LB": 1, "RB": 1, "CM": 3, "LW": 0, "RW": 0, "ST": 2},
    "4-2-3-1":{"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 2, "LW": 1, "RW": 1, "ST": 1},
    "5-3-2":  {"GK": 1, "CB": 3, "LB": 1, "RB": 1, "CM": 3, "LW": 0, "RW": 0, "ST": 2},
    "4-1-4-1":{"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 1, "LW": 1, "RW": 1, "ST": 1},
}

_MENTALITY_INSTRUCTIONS = {
    "Bus Parked":   {"pass_risk": 0.5, "line_height": 0.15, "tempo": 0.70, "press_intensity": 0.4, "shoot_freq": 0.5},
    "Cautious":     {"pass_risk": 0.7, "line_height": 0.3, "tempo": 0.80, "press_intensity": 0.5, "shoot_freq": 0.7},
    "Settle":       {"pass_risk": 0.65, "line_height": 0.35, "tempo": 0.75, "press_intensity": 0.5, "shoot_freq": 0.5},
    "Balanced":     {"pass_risk": 1.0, "line_height": 0.5, "tempo": 1.00, "press_intensity": 0.7, "shoot_freq": 1.0},
    "Positive":     {"pass_risk": 1.2, "line_height": 0.6, "tempo": 1.10, "press_intensity": 0.8, "shoot_freq": 1.15},
    "Attacking":    {"pass_risk": 1.4, "line_height": 0.75, "tempo": 1.20, "press_intensity": 0.9, "shoot_freq": 1.35},
    "Very Attacking":{"pass_risk": 1.6, "line_height": 0.9, "tempo": 1.35, "press_intensity": 1.0, "shoot_freq": 1.55},
    "Gamble":       {"pass_risk": 1.7, "line_height": 0.9, "tempo": 1.40, "press_intensity": 1.0, "shoot_freq": 1.6},
}

_MENTALITY_ORDER = ["Bus Parked", "Cautious", "Settle", "Balanced", "Positive",
                    "Attacking", "Very Attacking", "Gamble"]

_PLAYER_ROLES = {
    "CB": ["Centre-Back", "Ball-Playing Defender", "No-Nonsense CB"],
    "LB": ["Full-Back", "Wing-Back"],
    "RB": ["Full-Back", "Wing-Back"],
    "CM": ["Central Midfielder", "Deep-Lying Playmaker", "Box-to-Box Midfielder",
           "Ball-Winning Midfielder", "Advanced Playmaker", "Mezzala"],
    "LW": ["Winger", "Inverted Winger", "Inside Forward", "Wide Playmaker"],
    "RW": ["Winger", "Inverted Winger", "Inside Forward", "Wide Playmaker"],
    "ST": ["Advanced Forward", "Poacher", "Target Man", "False Nine", "Complete Forward"],
    "GK": ["Goalkeeper"],
}

_ROLE_MODIFIERS = {
    "Centre-Back":          {"pass_risk": 0.6, "shoot_freq": 0.3, "dribble_freq": 0.4, "long_pass_bias": 0.3, "through_bias": 0.0, "cross_bias": 0.0, "forward_pass_bias": 0.3},
    "Ball-Playing Defender":{"pass_risk": 1.1, "shoot_freq": 0.3, "dribble_freq": 0.6, "long_pass_bias": 0.5, "through_bias": 0.1, "cross_bias": 0.0, "forward_pass_bias": 0.5},
    "No-Nonsense CB":       {"pass_risk": 0.4, "shoot_freq": 0.2, "dribble_freq": 0.2, "long_pass_bias": 0.6, "through_bias": 0.0, "cross_bias": 0.0, "forward_pass_bias": 0.2},
    "Full-Back":            {"pass_risk": 0.8, "shoot_freq": 0.4, "dribble_freq": 0.7, "long_pass_bias": 0.2, "through_bias": 0.1, "cross_bias": 0.6, "forward_pass_bias": 0.5},
    "Wing-Back":            {"pass_risk": 1.1, "shoot_freq": 0.6, "dribble_freq": 0.9, "long_pass_bias": 0.3, "through_bias": 0.2, "cross_bias": 0.7, "forward_pass_bias": 0.6},
    "Central Midfielder":   {"pass_risk": 0.9, "shoot_freq": 0.8, "dribble_freq": 0.8, "long_pass_bias": 0.3, "through_bias": 0.2, "cross_bias": 0.1, "forward_pass_bias": 0.5},
    "Deep-Lying Playmaker": {"pass_risk": 1.3, "shoot_freq": 0.5, "dribble_freq": 0.6, "long_pass_bias": 0.6, "through_bias": 0.5, "cross_bias": 0.2, "forward_pass_bias": 0.7},
    "Box-to-Box Midfielder":{"pass_risk": 1.0, "shoot_freq": 1.2, "dribble_freq": 1.0, "long_pass_bias": 0.3, "through_bias": 0.2, "cross_bias": 0.2, "forward_pass_bias": 0.5},
    "Ball-Winning Midfielder":{"pass_risk": 0.6, "shoot_freq": 0.5, "dribble_freq": 0.5, "long_pass_bias": 0.2, "through_bias": 0.1, "cross_bias": 0.1, "forward_pass_bias": 0.3},
    "Advanced Playmaker":   {"pass_risk": 1.5, "shoot_freq": 1.0, "dribble_freq": 1.2, "long_pass_bias": 0.3, "through_bias": 0.7, "cross_bias": 0.3, "forward_pass_bias": 0.8},
    "Mezzala":              {"pass_risk": 1.2, "shoot_freq": 1.3, "dribble_freq": 1.1, "long_pass_bias": 0.3, "through_bias": 0.4, "cross_bias": 0.2, "forward_pass_bias": 0.7},
    "Winger":               {"pass_risk": 0.9, "shoot_freq": 0.9, "dribble_freq": 1.3, "long_pass_bias": 0.1, "through_bias": 0.2, "cross_bias": 0.8, "forward_pass_bias": 0.6},
    "Inverted Winger":      {"pass_risk": 1.1, "shoot_freq": 1.3, "dribble_freq": 1.4, "long_pass_bias": 0.1, "through_bias": 0.3, "cross_bias": 0.3, "forward_pass_bias": 0.7},
    "Inside Forward":       {"pass_risk": 1.0, "shoot_freq": 1.5, "dribble_freq": 1.4, "long_pass_bias": 0.1, "through_bias": 0.2, "cross_bias": 0.2, "forward_pass_bias": 0.6},
    "Wide Playmaker":       {"pass_risk": 1.4, "shoot_freq": 0.7, "dribble_freq": 1.0, "long_pass_bias": 0.4, "through_bias": 0.6, "cross_bias": 0.6, "forward_pass_bias": 0.7},
    "Advanced Forward":     {"pass_risk": 0.8, "shoot_freq": 1.6, "dribble_freq": 1.1, "long_pass_bias": 0.1, "through_bias": 0.2, "cross_bias": 0.1, "forward_pass_bias": 0.4},
    "Poacher":              {"pass_risk": 0.4, "shoot_freq": 1.8, "dribble_freq": 0.5, "long_pass_bias": 0.0, "through_bias": 0.1, "cross_bias": 0.0, "forward_pass_bias": 0.2},
    "Target Man":           {"pass_risk": 0.7, "shoot_freq": 1.3, "dribble_freq": 0.6, "long_pass_bias": 0.1, "through_bias": 0.1, "cross_bias": 0.1, "forward_pass_bias": 0.3},
    "False Nine":           {"pass_risk": 1.3, "shoot_freq": 1.0, "dribble_freq": 1.2, "long_pass_bias": 0.2, "through_bias": 0.5, "cross_bias": 0.2, "forward_pass_bias": 0.6},
    "Complete Forward":     {"pass_risk": 1.0, "shoot_freq": 1.4, "dribble_freq": 1.2, "long_pass_bias": 0.2, "through_bias": 0.4, "cross_bias": 0.2, "forward_pass_bias": 0.5},
    "Goalkeeper":           {"pass_risk": 0.4, "shoot_freq": 0.0, "dribble_freq": 0.1, "long_pass_bias": 0.7, "through_bias": 0.0, "cross_bias": 0.0, "forward_pass_bias": 0.3},
}

_PHASES = {
    "TRANSITION": 0,
    "COUNTER": 1,
    "SETTLED": 2,
    "FINAL_THIRD": 3,
}

class Team:
    def __init__(self, name, players, style="balanced", elo=1500, aggression=0.5,
                 formation="4-4-2", mentality="Balanced"):
        self.name = name
        self.players = players
        self.style = style
        self.elo = elo
        self.aggression = aggression
        self.formation = formation
        self.mentality = mentality
        self.passing_style = "Mixed"
        self.pressing = "Light"
        self.defensive_line = "Medium"
        self.tempo = "Normal"
        self.goals = 0
        self.shots = 0
        self.shots_on_target = 0
        self.fouls = 0
        self.yellow_cards = 0
        self.red_cards = 0
        self.subs_used = 0
        self.max_subs = 5
        self.subs_events = []
        self.goal_summary = []
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.gf = 0
        self.ga = 0
        self.gd = 0
        self.points = 0
        self.group_winner = False
        self.possession = 50
        self.unavailable = set()
        self.possession_count = 0
        self.possession_time = 0
        self.momentum = 0.0
        self.consecutive_possessions = 0
        self.morale = 0.5
        self.form_streak = 0   # cross-match run of wins/losses (v7.0)
        self.win_streak = 0    # consecutive wins (v8.0 hot streak)
        self.loss_streak = 0   # consecutive losses (v8.0 cold streak)
        self.last_result = None  # "win"/"draw"/"loss" from the last match (v8.0)

        # Defensive shape
        shape_by_style = {
            "possession": {"compactness": 0.7, "line_height": 0.5, "spacing": 0.6,
                           "midfield_protection": 0.8, "pressing": 0.7, "defensive_line": 0.5},
            "counter":    {"compactness": 0.8, "line_height": 0.3, "spacing": 0.7,
                           "midfield_protection": 0.6, "pressing": 0.5, "defensive_line": 0.3},
            "direct":     {"compactness": 0.6, "line_height": 0.4, "spacing": 0.5,
                           "midfield_protection": 0.5, "pressing": 0.8, "defensive_line": 0.4},
            "gegenpress": {"compactness": 0.75, "line_height": 0.68, "spacing": 0.55,
                           "midfield_protection": 0.7, "pressing": 0.9, "defensive_line": 0.68},
            "balanced":   {"compactness": 0.7, "line_height": 0.5, "spacing": 0.6,
                           "midfield_protection": 0.6, "pressing": 0.6, "defensive_line": 0.5},
        }
        base_shape = shape_by_style.get(self.style, shape_by_style["balanced"])
        variance = random.uniform(-0.1, 0.1)
        self.defensive_shape = {k: np.clip(v + variance, 0.2, 0.95) for k, v in base_shape.items()}

        # Style profile for statistical fingerprinting
        profile_by_style = {
            "possession": {"pass_length": 0.3, "tempo_bias": 0.4, "shoot_from_range": 0.3,
                           "cross_freq": 0.4, "through_ball_freq": 0.6, "short_pass_bias": 0.8,
                           "long_pass_bias": 0.2, "width": 0.7, "risk_aversion": 0.3},
            "counter":    {"pass_length": 0.6, "tempo_bias": 0.8, "shoot_from_range": 0.5,
                           "cross_freq": 0.5, "through_ball_freq": 0.7, "short_pass_bias": 0.4,
                           "long_pass_bias": 0.6, "width": 0.6, "risk_aversion": 0.5},
            "direct":     {"pass_length": 0.8, "tempo_bias": 0.7, "shoot_from_range": 0.6,
                           "cross_freq": 0.6, "through_ball_freq": 0.3, "short_pass_bias": 0.2,
                           "long_pass_bias": 0.8, "width": 0.5, "risk_aversion": 0.2},
            "gegenpress": {"pass_length": 0.55, "tempo_bias": 0.85, "shoot_from_range": 0.45,
                           "cross_freq": 0.5, "through_ball_freq": 0.65, "short_pass_bias": 0.5,
                           "long_pass_bias": 0.5, "width": 0.6, "risk_aversion": 0.35},
            "balanced":   {"pass_length": 0.5, "tempo_bias": 0.6, "shoot_from_range": 0.4,
                           "cross_freq": 0.5, "through_ball_freq": 0.5, "short_pass_bias": 0.5,
                           "long_pass_bias": 0.5, "width": 0.5, "risk_aversion": 0.5},
        }
        base_profile = profile_by_style.get(self.style, profile_by_style["balanced"])
        pv = random.uniform(-0.08, 0.08)
        self.style_profile = {k: np.clip(v + pv, 0.1, 0.9) for k, v in base_profile.items()}

        # Tactical state (mutable during match)
        self.tactical_state = {"current_mentality": self.mentality, "adapt_count": 0,
                               "last_overload_side": None, "has_adapted_lead": False,
                               "has_adapted_trail": False, "desperate_minute": 0,
                               "shape_phase": "balanced"}

    def add_goal(self, player, minute, is_penalty=False, is_own_goal=False, assist=None, is_sub=False):
        self.goals += 1
        if not is_own_goal:
            player.goals += 1
            player.tournament_goals += 1
        if assist:
            assist.assists += 1
        self.goal_summary.append((player, minute, is_penalty, is_own_goal, assist, is_sub))

    def reset_match_stats(self, tournament_mode=False, rest_days=2):
        self.goals = 0
        self.shots = 0
        self.shots_on_target = 0
        self.fouls = 0
        self.yellow_cards = 0
        self.goal_summary = []
        self.subs_used = 0
        self.subs_events = []
        self.possession = 50
        self.unavailable = set()
        self.possession_count = 0
        self.possession_time = 0
        self.momentum = 0.0
        self.consecutive_possessions = 0
        self.morale = 0.5
        self.formation = "4-4-2"
        self.mentality = "Balanced"
        for p in self.players:
            p.attrs = dict(p.base_attrs)
            p.career_day = False
            p.minor_knock = 0
            if p.is_injured:
                p.matches_out -= 1
                if p.matches_out <= 0:
                    p.is_injured = False
                    p.returning = 2   # v8.0: eased back over two matches
                else:
                    self.unavailable.add(p.name)
        for p in self.players:
            if tournament_mode:
                recovery_rate = 0.55 + 0.15 * (rest_days / 3)
                load_penalty = (p.match_load / 90) * 0.25
                p.stamina = min(100, max(30, p.tournament_stamina + recovery_rate * 100 - load_penalty * 100))
                p.tournament_stamina = p.stamina
            else:
                p.stamina = 100
                p.tournament_stamina = 100
                p.match_load = 0
            # v8.0: returning-from-layoff counter winds down one match at a time
            if p.returning > 0:
                p.returning -= 1
            # v8.0: a niggle can be shaken off between games; otherwise it
            # quietly heals but is logged for physio stats
            p.minutes_played = 0
            p.goals = 0
            p.assists = 0
            p.xg = 0.0
            p.yellow_cards = 0
            p.red_cards = 0
            # v9.2: clear every per-match stat so reused squads (tournament
            # rounds, probe harnesses) don't carry shots/saves/SoT/passes into
            # the next fixture - the rating tags and awards must reflect the
            # match just played, not the whole tournament. Cumulative honours
            # live on p.tournament_goals, which is deliberately untouched.
            p.shots = 0
            p.shots_on_target = 0
            p.saves = 0
            p.shootout_saves = 0
            p.tackles_won = 0
            p.tackles_lost = 0
            p.interceptions = 0
            p.passes_completed = 0
            p.passes_attempted = 0
            p.dribbles_completed = 0
            p.dribbles_attempted = 0
            p.key_passes = 0
            p.aerials_won = 0

    def update_tournament_load(self):
        for p in self.players:
            p.match_load = p.minutes_played
            p.tournament_stamina = p.stamina

    def drain_all_stamina(self, minutes):
        for p in self.on_pitch():
            p.drain_stamina(minutes)

    def avg_fatigue(self):
        on = self.on_pitch()
        if not on:
            return 1.0
        return float(np.mean([p.fatigue_factor() for p in on]))


    def reset_group_stats(self):
        self.wins = self.draws = self.losses = 0
        self.gf = self.ga = self.gd = self.points = 0
        self.group_winner = False

    def on_pitch(self):
        """Return the players currently on the pitch (after subs, red cards, injuries)."""
        off = {e[1] for e in self.subs_events}
        on = {e[2] for e in self.subs_events}
        pitch = [p for p in self.players[:11] if p.name not in off and p.name not in self.unavailable]
        for p in self.players[11:]:
            # v12.4: a substitute who was himself taken off later (a sub hurt at
            # 46' after coming on at 12') is in both sets. The off check must
            # win, or he keeps fouling and shooting after he has left the pitch.
            if p.name in on and p.name not in off and p.name not in self.unavailable:
                pitch.append(p)
        return pitch

    def outfield(self):
        return [p for p in self.on_pitch() if p.position != "GK"]

    def get_gk(self):
        for p in self.on_pitch():
            if p.position == "GK":
                return p
        return None

    def defenders(self):
        return [p for p in self.on_pitch() if p.position in ("CB", "LB", "RB")]

    def avg_rating(self):
        out = self.outfield()
        return float(np.mean([p.rating for p in out])) if out else 0

    def get_menality_instructions(self):
        mentality = self.mentality
        if hasattr(self, 'tactical_state') and self.tactical_state.get("current_mentality"):
            mentality = self.tactical_state["current_mentality"]
        return _MENTALITY_INSTRUCTIONS.get(mentality, _MENTALITY_INSTRUCTIONS["Balanced"])

    def get_formation_slots(self):
        return _FORMATION_POS_MAP.get(self.formation, _FORMATION_POS_MAP["4-4-2"])

    def get_technical_avg(self):
        return float(np.mean([p.avg_technical() for p in self.on_pitch()])) if self.on_pitch() else 10

    def get_mental_avg(self):
        return float(np.mean([p.avg_mental() for p in self.on_pitch()])) if self.on_pitch() else 10

    def get_physical_avg(self):
        return float(np.mean([p.avg_physical() for p in self.on_pitch()])) if self.on_pitch() else 10

    def get_best_by_attr(self, attr_name, n=1, exclude=None):
        on = self.on_pitch()
        if exclude:
            on = [p for p in on if p.name not in exclude]
        ranked = sorted(on, key=lambda p: p.get_effective(attr_name), reverse=True)
        return ranked[:n]

    def get_ball_carrier(self):
        on = self.on_pitch()
        if not on:
            return None
        weights = []
        for p in on:
            w = p.get_effective("first_touch") * 0.3 + p.get_effective("dribbling") * 0.3 + p.get_effective("decisions") * 0.2 + p.get_effective("composure") * 0.2
            if p.position == "GK":
                w *= 0.3
            weights.append(w)
        weights = np.clip(np.array(weights, dtype=float), 0.0, None)
        if weights.sum() == 0:
            return random.choice(on)
        weights /= weights.sum()
        return on[np.random.choice(len(on), p=weights)]

    def get_pass_options(self, carrier):
        on = self.on_pitch()
        options = [p for p in on if p.name != carrier.name]
        return options

    def get_shot_taker(self):
        on = self.on_pitch()
        attackers = [p for p in on if p.position in ("ST", "LW", "RW", "CM")]
        if not attackers:
            attackers = [p for p in on if p.position != "GK"]
        weights = np.array([p.get_effective("finishing") * 0.4 + p.get_effective("composure") * 0.3 + p.get_effective("long_shots") * 0.3 for p in attackers], dtype=float)
        weights = np.clip(weights, 0.0, None)
        if weights.sum() == 0:
            return random.choice(attackers)
        weights /= weights.sum()
        return attackers[np.random.choice(len(attackers), p=weights)]

    def get_defenders_on_pitch(self):
        return [p for p in self.on_pitch() if p.position != "GK"]

    def available_scorers(self):
        return [p for p in self.on_pitch() if p.position in ("ST", "LW", "RW", "CM")]

    def bench(self):
        """Return bench players not on the pitch. Red-carded (v9.0) and injured
        players in `unavailable` can never return to the match, so they are
        excluded here too - a sent-off man must not be subbed back on."""
        on_names = {p.name for p in self.on_pitch()}
        off = {e[1] for e in self.subs_events}
        return [p for p in self.players if p.name not in on_names and p.name not in off
                and p.name not in self.unavailable]

    def make_substitution(self, minute):
        """Fatigue-driven substitution. Returns (player_off, player_on) or None."""
        if self.subs_used >= self.max_subs:
            return None
        bench = self.bench()
        if not bench:
            return None
        off_names = {e[1] for e in self.subs_events}
        on_names = {e[2] for e in self.subs_events}
        eligible_off = [p for p in self.on_pitch() if p.name not in off_names and p.position != "GK"]
        if not eligible_off:
            return None
        sub_pool = [p for p in eligible_off if not self._is_protected_star(p, minute)]
        if not sub_pool:
            return None
        player_off = min(sub_pool, key=lambda p: p.stamina)
        pos = player_off.position
        candidates = [b for b in bench if b.position == pos and b.name not in on_names]
        if not candidates:
            # v9.0: never bring a keeper on for an outfield player - the outgoing
            # player is always outfield (GK excluded above), so the fallback pool
            # must stay outfield too. This prevents a second GK getting a rating.
            candidates = [b for b in bench if b.position != "GK" and b.name not in on_names]
        if not candidates:
            return None
        player_on = max(candidates, key=lambda p: p.rating)
        self.subs_events.append((minute, player_off.name, player_on.name))
        self.subs_used += 1
        return (player_off, player_on)

    def _is_protected_star(self, player, minute, emergency=False):
        """World-class players are rarely hooked before 70'.
        Exceptions: complete exhaustion/injury (<18 stamina) or a tactical emergency."""
        if player.position == "GK":
            return False
        if minute >= 70:
            return False
        if player.stamina < 18:
            return False
        if player.rating < 84:
            return False
        if emergency:
            return False
        return True

    def check_substitution(self, minute, score_diff, engine):
        """Reactive substitution based on match state."""
        if self.subs_used >= self.max_subs:
            return
        bench = self.bench()
        if not bench:
            return
        on_pitch = self.on_pitch()
        off_names = {e[1] for e in self.subs_events}
        on_names = {e[2] for e in self.subs_events}
        eligible_off = [p for p in on_pitch if p.name not in off_names and p.position != "GK"]
        if not eligible_off:
            return

        # Red card: a sent-off side plays short - only a genuine injury can be
        # replaced (handled live inside the engine, v7.3). No gap filling here.
        emergency = score_diff <= -2  # trailing by 2+ = tactical emergency

        # v9.3: a player who only recently joined as a substitute cannot be
        # tactically hooked. Real managers never yank a sub minutes after he
        # comes on unless an injury forces it - that path is handled separately
        # (_check_injury). Only exhaustion (<18 stamina) or 30+ minutes on the
        # pitch makes a player eligible for a tactical change.
        on_minute = {}
        for e in self.subs_events:
            on_minute.setdefault(e[2], e[0])

        def _settled(p):
            return p.stamina < 18 or minute - on_minute.get(p.name, 0) >= 30

        # Fatigue trigger
        fatigue_pool = [p for p in eligible_off if not self._is_protected_star(p, minute, emergency)
                        and _settled(p)]
        if not fatigue_pool:
            return
        most_fatigued = min(fatigue_pool, key=lambda p: p.stamina)
        # managers are more willing to hook players the later it gets (v7.1)
        if most_fatigued.stamina < 42 + 0.22 * minute + random.uniform(-7, 5):
            pos = most_fatigued.position
            candidates = [b for b in bench if b.position == pos and b.name not in on_names]
            if not candidates:
                # v9.0: outfield-only fallback (GK never replaces an outfield man)
                candidates = [b for b in bench if b.position != "GK" and b.name not in on_names]
            if candidates:
                best = max(candidates, key=lambda p: p.rating)
                self.subs_events.append((minute, most_fatigued.name, best.name))
                self.subs_used += 1
            return

        # Tactical: trailing by 1+ → sub on attacker
        if score_diff < 0:
            defenders_on = [p for p in eligible_off if p.position in ("CB", "LB", "RB")
                            and not self._is_protected_star(p, minute, emergency)
                            and _settled(p)]
            attackers_on_bench = [b for b in bench if b.position in ("ST", "LW", "RW") and b.name not in on_names]
            if defenders_on and attackers_on_bench:
                worst_def = min(defenders_on, key=lambda p: p.rating)
                best_att = max(attackers_on_bench, key=lambda p: p.rating)
                self.subs_events.append((minute, worst_def.name, best_att.name))
                self.subs_used += 1
                return

        # Tactical: leading by 2+ → sub on defender
        if score_diff > 1:
            attackers_on = [p for p in eligible_off if p.position in ("ST", "LW", "RW")
                            and not self._is_protected_star(p, minute, emergency)
                            and _settled(p)]
            defenders_on_bench = [b for b in bench if b.position in ("CB", "LB", "RB") and b.name not in on_names]
            if attackers_on and defenders_on_bench:
                worst_att = min(attackers_on, key=lambda p: p.rating)
                best_def = max(defenders_on_bench, key=lambda p: p.rating)
                self.subs_events.append((minute, worst_att.name, best_def.name))
                self.subs_used += 1
                return

        # Yellow card risk: hook a booked player before he picks up a second yellow
        # and gets sent off (v9.1). A man already on two yellows has been dismissed
        # live inside the engine, so this only ever catches players on one booking.
        yellow_risk = [p for p in eligible_off if p.yellow_cards >= 1
                       and not self._is_protected_star(p, minute, emergency)
                       and _settled(p)]
        if yellow_risk:
            risky = yellow_risk[0]
            candidates = [b for b in bench if b.position != "GK" and b.name not in on_names]
            if candidates:
                best = max(candidates, key=lambda p: p.rating)
                self.subs_events.append((minute, risky.name, best.name))
                self.subs_used += 1

# ====================================================================
# TEAM BUILDERS
# ====================================================================

def _build_team(name, lineup, style, elo, aggression=0.5):
    players = []
    used_names = set()
    for p in lineup:
        pname, ptype, pos, rating = p
        role = random.choice(_PLAYER_ROLES.get(pos, ["Unknown"]))
        display = pname
        if display in used_names:  # v7.3: disambiguate duplicate data names within a squad
            n = 2
            display = "{0} ({1})".format(pname, pos)
            while display in used_names:
                n += 1
                display = "{0} ({1} {2})".format(pname, pos, n)
        used_names.add(display)
        players.append(Player(display, ptype, pos, rating, role=role))
    return Team(name, players, style, elo, aggression)


def _norm_name_key(name):
    """v8.1: fold a player name down to a comparable key (diacritics stripped,
    apostrophes/spaces kept structurally). Used to catch the same player listed
    under two spellings ('Raul Jiminez' vs 'Raul Jimenez', 'Ake' vs 'Aké')."""
    if not name or not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("'", "").replace("-", " ").replace(".", " ").lower()
    return " ".join(s.split())


def _tokenize(name):
    return _norm_name_key(name).split()


def _lev_dist(a, b):
    """v9.3: classic Levenshtein distance for catching transliteration variants
    ('Tsygankov' vs 'Tsyhankov')."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _compatible_first(a, b):
    """v9.3: two names can only describe the same player if their forenames
    agree - either side has no forename, or they match/one prefixes the other.
    Guards against merging 'Liam Oberg' with 'William Oberg'."""
    fa = a[0] if len(a) > 1 else ""
    fb = b[0] if len(b) > 1 else ""
    if not fa or not fb:
        return True
    return fa == fb or fa.startswith(fb) or fb.startswith(fa)


def _dedup_roster(roster):
    """v8.1: collapse a squad roster down to unique players.

    The real-name database grew organically across many files, so the same
    player sometimes appears twice under (a) an identical name, (b) an
    accented vs unaccented spelling, or (c) a surname-only vs full-name
    spelling ('Cucurella' vs 'Marc Cucurella', 'de Jong' vs 'Frenkie de
    Jong'). Keep the highest-rated spelling; the preferred display name is
    the longest one (most informative).

    A token-suffix rule is used so genuinely different players are never
    merged: 'Nathan Ake' vs 'Ake' collapse, but 'Liam Oberg' vs
    'William Oberg' are left alone because neither name ends in the other.
    """
    out = []
    for p in roster:
        if not (isinstance(p, (tuple, list)) and len(p) == 4 and isinstance(p[0], str)):
            out.append(p)
            continue
        pname = p[0]
        tokens = _tokenize(pname)
        merged_at = None
        for j, q in enumerate(out):
            if not (isinstance(q, (tuple, list)) and len(q) == 4 and isinstance(q[0], str)):
                continue
            qtok = _tokenize(q[0])
            # identical spelling -> definite duplicate
            if tokens and tokens == qtok:
                merged_at = j
                break
            # suffix rule: one full name ends with the other's full name
            if tokens and qtok:
                lt, lq = len(tokens), len(qtok)
                if lt > lq and tokens[-lq:] == qtok:
                    merged_at = j
                    break
                if lq > lt and qtok[-lt:] == tokens:
                    merged_at = j
                    break
            # transliteration rule: surnames one edit apart with agreeing
            # forenames are the same player under two spellings ('Tsygankov'
            # vs 'Viktor Tsyhankov'). Only long surnames are considered - one
            # stray letter in a short name ('Laimer'/'Lainer',
            # 'Petkov'/'Petrov') is far more likely to be two real players.
            # A keeper is never merged with an outfield name, and autogenerated
            # placeholder names are ignored entirely. v9.3.
            if (merged_at is None and tokens and qtok
                    and len(tokens[-1]) >= 7 and len(qtok[-1]) >= 7
                    and not tokens[-1].isdigit() and not qtok[-1].isdigit()
                    and "bench player" not in " ".join(tokens)
                    and "bench player" not in " ".join(qtok)
                    and _lev_dist(tokens[-1], qtok[-1]) <= 1
                    and _compatible_first(tokens, qtok)
                    and (p[2] == q[2] or (p[2] != "GK" and q[2] != "GK"))):
                merged_at = j
                break
        if merged_at is None:
            out.append(p)
        else:
            cur = out[merged_at]
            cur_rating = cur[3] if isinstance(cur[3], (int, float)) else -1
            p_rating = p[3] if isinstance(p[3], (int, float)) else -1
            cur_len = len(_tokenize(cur[0]))
            p_len = len(tokens)
            # keep the higher-rated spelling; tie-break to the longer name
            if p_rating > cur_rating or (p_rating == cur_rating and p_len > cur_len):
                out[merged_at] = p
    return out


ALL_NATIONAL_ROSTERS = {
    "Afghanistan": [
        ('Ovays Azizy', 'Average', 'GK', 55),
        ('Sayed Mhashem', 'Defender', 'LB', 52),
        ('Abbas Aaryan', 'Defender', 'CB', 53),
        ('Ahmad Zia Azami', 'Defender', 'CB', 52),
        ('Faisal Shayesteh', 'Defender', 'RB', 51),
        ('Novin Nakhtar', 'Average', 'CM', 54),
        ('Abdul Ali', 'Average', 'CM', 53),
        ('Zohib Islam', 'Average', 'LW', 55),
        ('Omid Popalzay', 'Average', 'ST', 55),
        ('Abdullah Alizi', 'Average', 'RW', 54),
        ('Farshad Noor', 'Average', 'ST', 55),
        ('Ovays Azizi', 'Average', 'GK', 63),
        ('Mahboob Hanifi', 'Defender', 'CB', 62),
        ('Najim Haidary', 'Defender', 'CB', 63),
        ('Habibulla Askar', 'Defender', 'LB', 62),
        ('Thomas Safari', 'Defender', 'RB', 63),
        ('Zelfy Nazary', 'Average', 'CM', 65),
        ('Rahmat Akbari', 'Average', 'CM', 64),
        ('Suleman Zurmati', 'Average', 'CM', 63),
        ('Fareed Sadat', 'Good Striker', 'ST', 66),
        ('Omid Popalzay', 'Good Striker', 'ST', 65),
        ('Naim Rahimi', 'Average', 'LW', 63),
        ('Amanullah Sardari', 'Average', 'RW', 64),
    ],
    "Albania": [
        ('Berisha', 'Average', 'GK', 69),
        ('Hysaj', 'Defender', 'LB', 72),
        ('Gjimshiti', 'Defender', 'CB', 72),
        ('Kumbulla', 'Defender', 'CB', 74),
        ('Balliu', 'Defender', 'RB', 69),
        ('Ramadani', 'Average', 'CM', 71),
        ('Asllani', 'Average', 'CM', 73),
        ('Uzuni', 'Average', 'LW', 72),
        ('Broja', 'Average', 'ST', 72),
        ('Bajrami', 'Average', 'RW', 73),
        ('Manaj', 'Average', 'ST', 70),
        ('Elhan Kastrati', 'Average', 'GK', 62),
        ('Ardian Ismajli', 'Defender', 'CB', 68),
        ('Marash Kumbulla', 'Defender', 'CB', 67),
        ('Elseid Hysaj', 'Defender', 'LB', 70),
        ('Ivan Balliu', 'Defender', 'RB', 69),
        ('Amir Abrashi', 'Average', 'CM', 66),
        ('Qazim Laci', 'Average', 'CM', 67),
        ('Nedim Bajrami', 'Average', 'CM', 71),
        ('Rey Manaj', 'Average', 'ST', 68),
        ('Mirlind Daku', 'Average', 'ST', 66),
        ('Myrto Uzuni', 'Average', 'LW', 69),
        ('Jasir Asani', 'Average', 'RW', 67),
    ],
    "Algeria": [
        ('Mandrea', 'Average', 'GK', 75),
        ('Atal', 'Defender', 'RB', 77),
        ('Bensbane', 'Defender', 'CB', 74),
        ('Touba', 'Defender', 'CB', 75),
        ('Mandri', 'Defender', 'LB', 73),
        ('Bennacer', 'Elite Midfielder', 'CM', 79),
        ('Zerkane', 'Average', 'CM', 74),
        ('Mahrez', 'Good Striker', 'LW', 81),
        ('Slimani', 'Average', 'ST', 76),
        ('Gueriri', 'Average', 'RW', 73),
        ('Aboudlali', 'Average', 'ST', 72),
        ('Oussama Benbot', 'Average', 'GK', 72),
        ('Zineddine Belaid', 'Defender', 'CB', 72),
        ('Mohamed Tougai', 'Defender', 'CB', 71),
        ('Samir Chergui', 'Defender', 'LB', 69),
        ('Youcef Atal', 'Defender', 'RB', 76),
        ('Adem Zorgane', 'Average', 'CM', 74),
        ('Hicham Boudaoui', 'Average', 'CM', 75),
        ('Ramiz Zerrouki', 'Average', 'CM', 75),
        ('Baghdad Bounedjah', 'Good Striker', 'ST', 77),
        ('Monsef Bakrar', 'Average', 'ST', 72),
        ('Ilan Kebbal', 'Average', 'LW', 73),
        ('Redouane Berkane', 'Average', 'RW', 71),
    ],
    "American Samoa": [
        ('Hoyt Malauulu', 'Average', 'GK', 50),
        ('Ray Lemau', 'Defender', 'LB', 47),
        ('Nate Liu', 'Defender', 'CB', 48),
        ('Julian Duncan', 'Defender', 'CB', 47),
        ('Diamond Ott', 'Defender', 'RB', 46),
        ('Cade Kauhane', 'Average', 'CM', 49),
        ('Nicky Salapu', 'Average', 'CM', 48),
        ('Justin Paaga', 'Average', 'LW', 50),
        ('Roy Ledoux', 'Average', 'ST', 50),
        ('Kura Silulu', 'Average', 'RW', 49),
        ('Jaiyah Saelua', 'Average', 'ST', 50),
        ('Nick Salaia', 'Average', 'GK', 48),
        ("Te'O Sila", 'Defender', 'CB', 47),
        ('Paul Cahill', 'Defender', 'CB', 46),
        ('Kendal Smith', 'Defender', 'LB', 45),
        ('Jonathan Niu Worth', 'Defender', 'RB', 46),
        ('Amanimo Prescott', 'Average', 'CM', 47),
        ('Raymond Paaga', 'Average', 'CM', 46),
        ('Seta Tupou', 'Average', 'CM', 45),
        ('Diamond Ott', 'Average', 'ST', 47),
        ('Repšek Niu', 'Average', 'ST', 46),
        ('Marlon Tamua', 'Average', 'LW', 45),
        ('Lolo Lui', 'Average', 'RW', 44),
    ],
    "Andorra": [
        ('San Nicolás', 'Average', 'GK', 48),
        ('Rodríguez', 'Defender', 'LB', 47),
        ('Llovera', 'Defender', 'CB', 48),
        ('Rebés', 'Defender', 'CB', 47),
        ('Bover', 'Defender', 'RB', 46),
        ('Vales', 'Average', 'CM', 48),
        ('Moreira', 'Average', 'CM', 47),
        ('Aláez', 'Average', 'LW', 48),
        ('Martínez', 'Average', 'ST', 49),
        ('Cucu', 'Average', 'RW', 47),
        ('Sanz', 'Average', 'ST', 46),
        ('Josep Gómes', 'Average', 'GK', 60),
        ('Ildefons Lima', 'Defender', 'CB', 64),
        ('Marc García', 'Defender', 'CB', 61),
        ('Emili Bix', 'Defender', 'LB', 59),
        ('Moisés San Nicolás', 'Defender', 'RB', 58),
        ('Marc Pujol', 'Average', 'CM', 62),
        ('Alex Martínez', 'Average', 'CM', 60),
        ('Ludovic Clemente', 'Average', 'CM', 59),
        ('Cristian Martínez', 'Average', 'ST', 63),
        ('Álex Rodríguez', 'Average', 'ST', 61),
        ('Marc Vales', 'Average', 'LW', 60),
        ('Aaron Sánchez', 'Average', 'RW', 58),
    ],
    "Angola": [
        ('Neblu', 'Average', 'GK', 68),
        ('Jonathan', 'Defender', 'RB', 66),
        ('Gaspar', 'Defender', 'CB', 67),
        ('Dani Massunguna', 'Defender', 'CB', 66),
        ('Bastos', 'Defender', 'LB', 67),
        ('Show', 'Average', 'CM', 67),
        ('Eddie', 'Average', 'CM', 66),
        ('Gelson', 'Average', 'LW', 66),
        ('Djaló', 'Average', 'ST', 68),
        ('Fredy', 'Average', 'RW', 67),
        ('Mabululu', 'Average', 'ST', 67),
        ('Neblu', 'Average', 'GK', 69),
        ('Jonathan Buatu', 'Defender', 'CB', 72),
        ('Tó Carneiro', 'Defender', 'CB', 70),
        ('Nurio Fortuna', 'Defender', 'LB', 71),
        ('Eddie Afonso', 'Defender', 'RB', 70),
        ('Manuel Keliano', 'Average', 'CM', 71),
        ('Show', 'Average', 'CM', 72),
        ('Fredy', 'Average', 'CM', 73),
        ('Gelson Dala', 'Good Striker', 'ST', 75),
        ('Mabululu', 'Average', 'ST', 72),
        ('Zito Luvumbo', 'Average', 'LW', 73),
        ('Manuel Benson', 'Average', 'RW', 72),
    ],
    "Antigua and Barbuda": [
        ('Molson Scott', 'Average', 'GK', 65),
        ('Peter Byers', 'Defender', 'LB', 62),
        ('Corey Sargeant', 'Defender', 'CB', 63),
        ('Darrell Francis', 'Defender', 'CB', 62),
        ('Rakim Bryan', 'Defender', 'RB', 61),
        ('Kairo Archibald', 'Average', 'CM', 64),
        ('Josh Parker', 'Average', 'CM', 63),
        ('Kemroy Alexander', 'Average', 'LW', 65),
        ('Dexter Blackstock', 'Average', 'ST', 65),
        ('Kaheim Kirton', 'Average', 'RW', 64),
        ('Myles Weston', 'Average', 'ST', 65),
        ('Molvin James', 'Average', 'GK', 61),
        ('Kemode Roye', 'Defender', 'CB', 60),
        ('Peter Byers', 'Defender', 'CB', 59),
        ('Javorn Stevens', 'Defender', 'LB', 58),
        ('Raheem Deterville', 'Defender', 'RB', 59),
        ('Vincens Williams', 'Average', 'CM', 60),
        ('Aaron Parker', 'Average', 'CM', 59),
        ('Kellon Baptiste', 'Average', 'CM', 58),
        ('Temari Goodson', 'Average', 'ST', 60),
        ('Dwight Granville', 'Average', 'ST', 59),
        ('Miguel Jacobs', 'Average', 'LW', 58),
        ('Javorn Webbe', 'Average', 'RW', 57),
    ],
    "Argentina": [
        ('Martinez', 'World Class', 'GK', 88),
        ('Acuna', 'Defender', 'LB', 82),
        ('Romero', 'Defender', 'CB', 86),
        ('Otamendi', 'Defender', 'CB', 83),
        ('Molina', 'Defender', 'RB', 82),
        ('De Paul', 'Elite Midfielder', 'CM', 85),
        ('Fernandez', 'Elite Midfielder', 'CM', 84),
        ('Di Maria', 'Good Striker', 'LW', 83),
        ('Alvarez', 'Good Striker', 'ST', 86),
        ('Messi', 'World Class', 'RW', 93),
        ('Lautaro', 'Good Striker', 'ST', 87),
        ('Geronimo Rulli', 'Average', 'GK', 78),
        ('German Pezzella', 'Defender', 'CB', 78),
        ('Leonardo Balerdi', 'Defender', 'CB', 80),
        ('Marcos Acuna', 'Defender', 'LB', 79),
        ('Gonzalo Montiel', 'Defender', 'RB', 80),
        ('Leandro Paredes', 'Average', 'CM', 83),
        ('Exequiel Palacios', 'Average', 'CM', 82),
        ('Giovani Lo Celso', 'Average', 'CM', 82),
        ('Lautaro Martinez', 'Elite Midfielder', 'ST', 87),
        ('Paulo Dybala', 'Good Striker', 'ST', 82),
        ('Nicolas Gonzalez', 'Good Striker', 'LW', 81),
        ('Alejandro Garnacho', 'Average', 'RW', 79),
    ],
    "Armenia": [
        ('Yurchenko', 'Average', 'GK', 67),
        ('Hovhannisyan', 'Defender', 'LB', 68),
        ('Haroyan', 'Defender', 'CB', 70),
        ('Muradyan', 'Defender', 'CB', 67),
        ('Hambardzumyan', 'Defender', 'RB', 67),
        ('Spertsyan', 'Average', 'CM', 72),
        ('Grigoryan', 'Average', 'CM', 68),
        ('Briaschko', 'Average', 'LW', 69),
        ('Adamyan', 'Average', 'ST', 70),
        ('Zelarayán', 'Average', 'RW', 71),
        ('Miranyan', 'Average', 'ST', 68),
        ('Ognjen Čančarević', 'Average', 'GK', 63),
        ('Taron Voskanyan', 'Defender', 'CB', 65),
        ('André Calisir', 'Defender', 'CB', 67),
        ('Kamo Hovhannisyan', 'Defender', 'LB', 67),
        ('Aram Kacharatyan', 'Defender', 'RB', 64),
        ('Eduard Spertsyan', 'Average', 'CM', 71),
        ('Tigran Barseghyan', 'Average', 'CM', 69),
        ('Solomon Udo', 'Average', 'CM', 66),
        ('Alexander Karapetyan', 'Average', 'ST', 68),
        ('Zhirayr Shaghoyan', 'Average', 'ST', 65),
        ('Sargis Adamyan', 'Average', 'LW', 67),
        ('Grant-Leon Ranos', 'Average', 'RW', 64),
    ],
    "Aruba": [
        ('Eric Wiebers', 'Average', 'GK', 52),
        ('Erick de Gues', 'Defender', 'LB', 49),
        ('Terence Groothusen', 'Defender', 'CB', 50),
        ('Richley Figaroa', 'Defender', 'CB', 49),
        ('Raymond Baten', 'Defender', 'RB', 48),
        ('Diederick', 'Average', 'CM', 51),
        ('Rafael', 'Average', 'CM', 50),
        ('Mauro', 'Average', 'LW', 52),
        ('Ronald', 'Average', 'ST', 52),
        ('Carlos', 'Average', 'RW', 51),
        ('Frank', 'Average', 'ST', 52),
        ('Tyrone James', 'Average', 'GK', 56),
        ('Thierry Rochez', 'Defender', 'CB', 55),
        ('Gregory Ewald', 'Defender', 'CB', 54),
        ('Diederick Luydens', 'Defender', 'LB', 53),
        ('Denzell Puriel', 'Defender', 'RB', 54),
        ('Ronald Gomez', 'Average', 'CM', 56),
        ('Edgar Hector', 'Average', 'CM', 55),
        ('Jean-Pierre van der Linden', 'Average', 'CM', 54),
        ('Jonathan Ritelia', 'Average', 'ST', 56),
        ('Joshua Gross', 'Average', 'ST', 55),
        ('Marlon Albuquerque', 'Average', 'LW', 54),
        ('Terence Groothusen', 'Average', 'RW', 57),
    ],
    "Australia": [
        ('Mathew Ryan', 'Average', 'GK', 79),
        ('Aziz Behich', 'Defender', 'LB', 74),
        ('Kye Rowles', 'Defender', 'CB', 73),
        ('Thomas Deng', 'Defender', 'CB', 72),
        ('Nathaniel Atkinson', 'Defender', 'RB', 73),
        ('Jackson Irvine', 'Average', 'CM', 75),
        ('Ajdin Hrustic', 'Average', 'CM', 76),
        ('Craig Goodwin', 'Average', 'LW', 77),
        ('Mathew Leckie', 'Average', 'ST', 78),
        ('Martin Boyle', 'Average', 'RW', 76),
        ('Jamie Maclaren', 'Average', 'ST', 80),
        ('Paul Izzo', 'Average', 'GK', 71),
        ('Cameron Burgess', 'Defender', 'CB', 73),
        ('Kye Rowles', 'Defender', 'CB', 72),
        ('Aziz Behich', 'Defender', 'LB', 74),
        ('Lewis Miller', 'Defender', 'RB', 71),
        ("Aiden O'Neill", 'Average', 'CM', 72),
        ('Connor Metcalfe', 'Average', 'CM', 73),
        ('Riley McGree', 'Average', 'CM', 74),
        ('Mitchell Duke', 'Good Striker', 'ST', 73),
        ('Adam Taggart', 'Good Striker', 'ST', 74),
        ('Nishan Velupillay', 'Average', 'LW', 69),
        ('Brandon Borrello', 'Average', 'RW', 73),
    ],
    "Austria": [
        ('Schlager', 'Average', 'GK', 75),
        ('Wöber', 'Defender', 'LB', 76),
        ('Danso', 'Defender', 'CB', 78),
        ('Lienhart', 'Defender', 'CB', 76),
        ('Laimer', 'Defender', 'RB', 78),
        ('Seiwald', 'Average', 'CM', 76),
        ('Grillitsch', 'Average', 'CM', 77),
        ('Sabitzer', 'Average', 'LW', 79),
        ('Arnautović', 'Good Striker', 'ST', 79),
        ('Baumgartner', 'Average', 'RW', 78),
        ('Gregoritsch', 'Average', 'ST', 76),
        ('Alexander Schlager', 'GK', 'GK', 78),
        ('Kevin Danso', 'Defender', 'CB', 83),
        ('Philipp Lienhart', 'Defender', 'CB', 81),
        ('Phillipp Mwene', 'Defender', 'LB', 79),
        ('Stefan Lainer', 'Defender', 'RB', 80),
        ('Xaver Schlager', 'Average', 'CM', 80),
        ('Florian Grillitsch', 'Average', 'CM', 80),
        ('Marcel Sabitzer', 'Elite Midfielder', 'CM', 83),
        ('Michael Gregoritsch', 'Good Striker', 'ST', 80),
        ('Marko Arnautović', 'Good Striker', 'ST', 80),
        ('Marco Grüll', 'Average', 'LW', 78),
        ('Patrick Wimmer', 'Average', 'RW', 79),
    ],
    "Azerbaijan": [
        ('Məmmədov', 'Average', 'GK', 67),
        ('Quliyev', 'Defender', 'LB', 68),
        ('Həsənov', 'Defender', 'CB', 69),
        ('Bədəlov', 'Defender', 'CB', 67),
        ('Mədətov', 'Defender', 'RB', 66),
        ('Mahmudov', 'Average', 'CM', 70),
        ('Richard', 'Average', 'CM', 69),
        ('Madatov', 'Average', 'LW', 70),
        ('Sheydayev', 'Average', 'ST', 71),
        ('İsmayılov', 'Average', 'RW', 68),
        ('Makhmudov', 'Average', 'ST', 67),
        ('Shahrudin Mahammadaliyev', 'Average', 'GK', 66),
        ('Maksim Medvedev', 'Defender', 'CB', 69),
        ('Bahlul Mustafazadeh', 'Defender', 'CB', 68),
        ('Elvin Jafarguliyev', 'Defender', 'LB', 65),
        ('Abbas Huseynov', 'Defender', 'RB', 67),
        ('Richard Almeida', 'Average', 'CM', 70),
        ('Araz Abdullayev', 'Average', 'CM', 69),
        ('Tellur Mutallimov', 'Average', 'CM', 66),
        ('Ramil Sheydaev', 'Average', 'ST', 67),
        ('Mahir Emreli', 'Average', 'ST', 68),
        ('Namik Alaskarov', 'Average', 'LW', 65),
        ('Ismayil Ibrahimli', 'Average', 'RW', 64),
    ],
    "Bahamas": [
        ('Trevor Forbes', 'Average', 'GK', 52),
        ('Lesly St-Fleur', 'Defender', 'LB', 49),
        ('Dwayne Forbes', 'Defender', 'CB', 50),
        ('Jean François', 'Defender', 'CB', 49),
        ('Kinsall Boetang', 'Defender', 'RB', 48),
        ('Rodney Glinton', 'Average', 'CM', 51),
        ('Dante Webster', 'Average', 'CM', 50),
        ('Chris Siraki', 'Average', 'LW', 52),
        ('Lionel St-Geour', 'Average', 'ST', 52),
        ('Demont Baptiste', 'Average', 'RW', 51),
        ('Frantzly Rolle', 'Average', 'ST', 52),
        ('Ishmael Butler', 'Average', 'GK', 55),
        ('Donte Gee', 'Defender', 'CB', 54),
        ('Lesly St. Fleur', 'Defender', 'CB', 53),
        ('Rodney Glinton', 'Defender', 'LB', 52),
        ('Michael Bethel', 'Defender', 'RB', 53),
        ('Duvon Wallace', 'Average', 'CM', 55),
        ('Willis Bayne', 'Average', 'CM', 54),
        ('Nelson Pierre', 'Average', 'CM', 53),
        ('Dixon James', 'Average', 'ST', 55),
        ('Frances Guerrier', 'Average', 'ST', 54),
        ('Gardner Newton', 'Average', 'LW', 53),
        ('Vernal Bethel', 'Average', 'RW', 52),
    ],
    "Bahrain": [
        ('Sayed Shubbar', 'Average', 'GK', 69),
        ('Ahmed Humaidan', 'Defender', 'LB', 67),
        ('Sayed Baqer', 'Defender', 'CB', 68),
        ('Waleed Al-Hayam', 'Defender', 'CB', 67),
        ('Abdullah Al-Haza', 'Defender', 'RB', 66),
        ('Sayed Saeed', 'Average', 'CM', 68),
        ('Mohamed Al-Hardan', 'Average', 'CM', 67),
        ('Mahdi Al-Humaidan', 'Average', 'LW', 69),
        ('Abdulwahab Al-Safi', 'Average', 'ST', 69),
        ('Kamil Al-Aswad', 'Average', 'RW', 68),
        ('Isa Moosa', 'Average', 'ST', 69),
        ('Ebrahim Lutfalla', 'Average', 'GK', 69),
        ('Amine Benaddi', 'Defender', 'CB', 70),
        ('Hamad Al-Shamsan', 'Defender', 'CB', 71),
        ('Hazza Ali', 'Defender', 'LB', 70),
        ('Husain Al-Eker', 'Defender', 'RB', 69),
        ('Ali Haram', 'Average', 'CM', 72),
        ('Jasim Al-Shaikh', 'Average', 'CM', 71),
        ('Mahdi Al-Humaidan', 'Average', 'CM', 72),
        ('Husain Abdulkarim', 'Good Striker', 'ST', 70),
        ('Mahdi Abduljabbar', 'Good Striker', 'ST', 72),
        ('Ahmed Al-Sherooqi', 'Average', 'LW', 71),
        ('Ebrahim Al-Khattal', 'Average', 'RW', 71),
    ],
    "Bangladesh": [
        ('Anisur Rahman', 'Average', 'GK', 66),
        ('Yeasin Arafat', 'Defender', 'LB', 63),
        ('Tariq Kazi', 'Defender', 'CB', 64),
        ('Rimon Hossain', 'Defender', 'CB', 63),
        ('Shakil Hossain', 'Defender', 'RB', 62),
        ('Robiul Hasan', 'Average', 'CM', 65),
        ('Mamunul Islam', 'Average', 'CM', 64),
        ('Jamal Bhuyan', 'Average', 'LW', 66),
        ('Saad Uddin', 'Average', 'ST', 66),
        ('Mohammad Ibrahim', 'Average', 'RW', 65),
        ('Nasiruddin Chowdhury', 'Average', 'ST', 66),
        ('Anisur Rahman Zico', 'Average', 'GK', 62),
        ('Yasin Arafat', 'Defender', 'CB', 63),
        ('Tulio Costa', 'Defender', 'CB', 64),
        ('Rimon Hossain', 'Defender', 'LB', 62),
        ('Bishwanath Ghosh', 'Defender', 'RB', 63),
        ('Masuk Molla Jony', 'Average', 'CM', 63),
        ('Saad Uddin', 'Average', 'CM', 64),
        ('Rabiul Hasan', 'Average', 'CM', 62),
        ('Faisal Ahmed Fahim', 'Good Striker', 'ST', 65),
        ('Jewel Rana', 'Good Striker', 'ST', 64),
        ('Sohel Rana', 'Average', 'LW', 63),
        ('Mahbubur Rahman Sufil', 'Average', 'RW', 62),
    ],
    "Barbados": [
        ('Kemar Kellman', 'Average', 'GK', 61),
        ('Ricardo Morris', 'Defender', 'LB', 58),
        ('Akeem Hill', 'Defender', 'CB', 59),
        ('Lloyd Springer', 'Defender', 'CB', 58),
        ('Marlon Grimshaw', 'Defender', 'RB', 57),
        ('Khalil Grant', 'Average', 'CM', 60),
        ('Emmerson Boyce', 'Average', 'CM', 59),
        ('Owen Broomes', 'Average', 'LW', 61),
        ('Hadan Holligan', 'Average', 'ST', 61),
        ('Jomo Worrell', 'Average', 'RW', 60),
        ('Arantees Lawrence', 'Average', 'ST', 61),
        ('Kishmar Primus', 'Average', 'GK', 59),
        ('Jonathan Grant', 'Defender', 'CB', 58),
        ('Faedel Edwards', 'Defender', 'CB', 57),
        ('Liam Brathwaite', 'Defender', 'LB', 56),
        ('Rashad Jules', 'Defender', 'RB', 58),
        ('Emmerson Boyce', 'Average', 'CM', 60),
        ('Zoinque Young', 'Average', 'CM', 58),
        ('Jabari Cox', 'Average', 'CM', 57),
        ('Ackeel Applewhaite', 'Average', 'ST', 59),
        ('Nathan Walter', 'Average', 'ST', 58),
        ('Hadan Holligan', 'Average', 'LW', 57),
        ('Arantees Lawrence', 'Average', 'RW', 56),
    ],
    "Belarus": [
        ('Shcharbitski', 'Average', 'GK', 65),
        ('Sivakov', 'Defender', 'LB', 66),
        ('Naumov', 'Defender', 'CB', 67),
        ('Yablonski', 'Defender', 'CB', 65),
        ('Bakhar', 'Defender', 'RB', 64),
        ('Maevski', 'Average', 'CM', 66),
        ('Nyakhaychyk', 'Average', 'CM', 64),
        ('Stasevich', 'Average', 'LW', 67),
        ('Laptev', 'Average', 'ST', 68),
        ('Gromyko', 'Average', 'RW', 65),
        ('Kozlov', 'Average', 'ST', 64),
        ('Fedor Lapoukhov', 'Average', 'GK', 63),
        ('Syarhey Palitsevich', 'Defender', 'CB', 68),
        ('Dzmitry Pryshchepa', 'Defender', 'CB', 65),
        ('Kirill Pechenin', 'Defender', 'LB', 66),
        ('Vadim Pigas', 'Defender', 'RB', 64),
        ('Evgeni Yablonski', 'Average', 'CM', 69),
        ('Nikita Korzun', 'Average', 'CM', 70),
        ('Max Ebong', 'Average', 'CM', 68),
        ('Artem Shumanskiy', 'Average', 'ST', 65),
        ('German Barkovskiy', 'Average', 'ST', 64),
        ('Valery Gromyko', 'Average', 'LW', 67),
        ('Yuriy Kovalev', 'Average', 'RW', 68),
    ],
    "Belgium": [
        ('Courtois', 'World Class', 'GK', 88),
        ('Theate', 'Defender', 'LB', 80),
        ('Debast', 'Defender', 'CB', 79),
        ('Faes', 'Defender', 'CB', 80),
        ('Castagne', 'Defender', 'RB', 80),
        ('Onana', 'Elite Midfielder', 'CM', 82),
        ('Tielemans', 'Elite Midfielder', 'CM', 83),
        ('Doku', 'Good Striker', 'LW', 83),
        ('Openda', 'Good Striker', 'ST', 82),
        ('Trossard', 'Good Striker', 'RW', 83),
        ('Lukaku', 'Good Striker', 'ST', 85),
        ('Matz Sels', 'GK', 'GK', 80),
        ('Wout Faes', 'Defender', 'CB', 81),
        ('Arthur Theate', 'Defender', 'CB', 80),
        ('Maxim De Cuyper', 'Average', 'LB', 77),
        ('Thomas Meunier', 'Defender', 'RB', 80),
        ('Amadou Onana', 'Elite Midfielder', 'CM', 84),
        ('Hans Vanaken', 'Average', 'CM', 82),
        ('Nicolas Raskin', 'Average', 'CM', 79),
        ('Loïs Openda', 'Elite Midfielder', 'ST', 85),
        ('Romelu Lukaku', 'Elite Midfielder', 'ST', 85),
        ('Leandro Trossard', 'Elite Midfielder', 'LW', 85),
        ('Dodi Lukebakio', 'Good Striker', 'RW', 80),
    ],
    "Belize": [
        ('Woodrow West', 'Average', 'GK', 65),
        ('Ian Gaynair', 'Defender', 'LB', 62),
        ('Troyer Moulton', 'Defender', 'CB', 63),
        ('Evan Mariano', 'Defender', 'CB', 62),
        ('Deshaun Wade', 'Defender', 'RB', 61),
        ('Carlos Bernárdez', 'Average', 'CM', 64),
        ('Harold Murray', 'Average', 'CM', 63),
        ('Elroy Kuylen', 'Average', 'LW', 65),
        ('Deon McCaulay', 'Average', 'ST', 65),
        ('Marlon Morris', 'Average', 'RW', 64),
        ('Nelson Peace', 'Average', 'ST', 65),
        ('Woodrow West', 'Average', 'GK', 60),
        ('Trevor Lennan', 'Defender', 'CB', 59),
        ('Jahron McField', 'Defender', 'CB', 58),
        ('Ian Gaynair', 'Defender', 'LB', 59),
        ('Lionel Torres', 'Defender', 'RB', 58),
        ('Evan Mariano', 'Average', 'CM', 60),
        ('Elroy Smith', 'Average', 'CM', 61),
        ('Hilberto Muschamp', 'Average', 'CM', 59),
        ('Deon McCaulay', 'Good Striker', 'ST', 64),
        ('Carlos Villanueva', 'Average', 'ST', 60),
        ('Andres Makin Jr.', 'Average', 'LW', 59),
        ('Kervin Bainton', 'Average', 'RW', 58),
    ],
    "Benin": [
        ('Farnolle', 'Average', 'GK', 70),
        ('Adéoti', 'Defender', 'RB', 68),
        ('Kpatcha', 'Defender', 'CB', 69),
        ('Ahouéme', 'Defender', 'CB', 68),
        ('Barazé', 'Defender', 'LB', 67),
        ('Imourane', 'Average', 'CM', 70),
        ('Gounongbe', 'Average', 'CM', 69),
        ('Dossou', 'Average', 'LW', 69),
        ('Mounié', 'Good Striker', 'ST', 72),
        ('Sesugh', 'Average', 'RW', 68),
        ('Adebayor', 'Average', 'ST', 70),
        ('Saturnin Allagbé', 'Average', 'GK', 71),
        ('Olivier Verdon', 'Defender', 'CB', 73),
        ('Yohan Roche', 'Defender', 'CB', 72),
        ('David Kiki', 'Defender', 'LB', 70),
        ('Tamimou Ouorou', 'Defender', 'RB', 71),
        ("Sessi D'Almeida", 'Average', 'CM', 72),
        ('Junior Olaitan', 'Average', 'CM', 71),
        ('Dodo Dokou', 'Average', 'CM', 70),
        ('Steve Mounié', 'Good Striker', 'ST', 75),
        ('Jodel Dossou', 'Average', 'ST', 72),
        ('Tosin Aiyegun', 'Average', 'LW', 71),
        ('Rodolfo Aloko', 'Average', 'RW', 68),
    ],
    "Bermuda": [
        ('Dale Eve', 'Average', 'GK', 61),
        ('Roger Lee', 'Defender', 'LB', 58),
        ('Jaylen Bather', 'Defender', 'CB', 59),
        ('Dante Leverock', 'Defender', 'CB', 58),
        ('Nahki Wells', 'Defender', 'RB', 57),
        ('Kai Norenber', 'Average', 'CM', 60),
        ('Tyler Smith', 'Average', 'CM', 59),
        ('Reggie Lambe', 'Average', 'LW', 61),
        ('Lejaun Simmons', 'Average', 'ST', 61),
        ('Tre Ming', 'Average', 'RW', 60),
        ('Dwayne Smith', 'Average', 'ST', 61),
        ('Dale Eve', 'Average', 'GK', 62),
        ('Tomás Wilson', 'Defender', 'CB', 61),
        ('Jaylen Bather', 'Defender', 'CB', 60),
        ('Paul Circo', 'Defender', 'LB', 59),
        ('Roger Lee', 'Defender', 'RB', 61),
        ('Kaleef Lodge', 'Average', 'CM', 62),
        ('Lejaun Simmons', 'Average', 'CM', 61),
        ('Nahki Wells', 'Good Striker', 'ST', 70),
        ('Donte Brangman', 'Average', 'ST', 60),
        ('Zeiko Lewis', 'Average', 'LW', 62),
        ('Raymond Jones', 'Average', 'RW', 59),
        ('Khaleem Selassie', 'Average', 'CM', 61),
    ],
    "Bhutan": [
        ('Hem Tamang', 'Average', 'GK', 50),
        ('Karma Tshering', 'Defender', 'LB', 47),
        ('Garry Galtzen', 'Defender', 'CB', 48),
        ('Tshering Dorji', 'Defender', 'CB', 47),
        ('Phuntsho Wangchuk', 'Defender', 'RB', 46),
        ('Chencho Gyeltshen', 'Average', 'CM', 49),
        ('Lobzang Dorji', 'Average', 'CM', 48),
        ('Santosh Kumar', 'Average', 'LW', 50),
        ('Karma Shedrup', 'Average', 'ST', 50),
        ('Jigme Tshering', 'Average', 'RW', 49),
        ('Tenzin Dorji', 'Average', 'ST', 50),
        ('Tshering Dendup', 'Average', 'GK', 57),
        ('Karma Tshering', 'Defender', 'CB', 57),
        ('Phuntsho Wangchuk', 'Defender', 'CB', 56),
        ('Tenzin Dorji', 'Defender', 'LB', 56),
        ('Karma Dorji', 'Defender', 'RB', 57),
        ('Sonam Tobgay', 'Average', 'CM', 58),
        ('Thinley Dorji', 'Average', 'CM', 57),
        ('Gyeltshen Zangpo', 'Average', 'CM', 56),
        ('Chencho Gyeltshen', 'Good Striker', 'ST', 62),
        ('Tsenda Dorji', 'Good Striker', 'ST', 59),
        ('Yeshey Dorji', 'Average', 'LW', 57),
        ('Phurpa Dorji', 'Average', 'RW', 56),
    ],
    "Bolivia": [
        ('Lampe', 'Average', 'GK', 70),
        ('Sagredo', 'Defender', 'RB', 67),
        ('Quintana', 'Defender', 'CB', 68),
        ('Jusino', 'Defender', 'CB', 67),
        ('Sandez', 'Defender', 'LB', 66),
        ('Chumacero', 'Average', 'CM', 69),
        ('Saucedo', 'Average', 'CM', 68),
        ('Vaca', 'Average', 'LW', 67),
        ('Moreno', 'Average', 'ST', 68),
        ('Ramos', 'Average', 'RW', 66),
        ('Alvarez', 'Average', 'ST', 67),
        ('Carlos Lampe', 'Average', 'GK', 66),
        ('Adrian Jusino', 'Defender', 'CB', 68),
        ('Marcelo Suarez', 'Defender', 'CB', 68),
        ('Diego Medina', 'Defender', 'LB', 67),
        ('Yomar Rocha', 'Defender', 'RB', 67),
        ('Fernando Saucedo', 'Average', 'CM', 68),
        ('Boris Cespedes', 'Average', 'CM', 68),
        ('Hector Cuellar', 'Average', 'CM', 67),
        ('Cesar Menacho', 'Average', 'ST', 68),
        ('Bruno Miranda', 'Average', 'ST', 68),
        ('Lucas Chavez', 'Average', 'LW', 67),
        ('Jaume Cuellar', 'Average', 'RW', 69),
    ],
    "Bosnia and Herzegovina": [
        ('Šehić', 'Average', 'GK', 71),
        ('Kolašinac', 'Defender', 'LB', 76),
        ('Hadžikadunić', 'Defender', 'CB', 73),
        ('Bičakčić', 'Defender', 'CB', 72),
        ('Kvržić', 'Defender', 'RB', 70),
        ('Pjanić', 'Average', 'CM', 74),
        ('Bešić', 'Average', 'CM', 72),
        ('Kodro', 'Average', 'LW', 72),
        ('Džeko', 'Good Striker', 'ST', 75),
        ('Hajrović', 'Average', 'RW', 71),
        ('Prevljak', 'Average', 'ST', 72),
        ('Nikola Vasilj', 'GK', 'GK', 76),
        ('Sead Kolašinac', 'Defender', 'CB', 80),
        ('Nihad Mujakić', 'Defender', 'CB', 78),
        ('Amar Dedić', 'Defender', 'LB', 79),
        ('Jusuf Gazibegović', 'Defender', 'RB', 78),
        ('Rade Krunić', 'Average', 'CM', 79),
        ('Ivan Šunjić', 'Average', 'CM', 78),
        ('Armin Gigović', 'Average', 'CM', 77),
        ('Ermedin Demirović', 'Good Striker', 'ST', 81),
        ('Edin Džeko', 'Elite Midfielder', 'ST', 83),
        ('Luka Menalo', 'Average', 'LW', 78),
        ('Esmir Bajraktarević', 'Average', 'RW', 76),
    ],
    "Botswana": [
        ('Khuevani', 'Average', 'GK', 63),
        ('Tlhalefo', 'Defender', 'RB', 61),
        ('Moatlhaping', 'Defender', 'CB', 62),
        ('Nato', 'Defender', 'CB', 61),
        ('Morule', 'Defender', 'LB', 60),
        ('Setswalo', 'Average', 'CM', 62),
        ('Kgamanyane', 'Average', 'CM', 61),
        ('Soya', 'Average', 'LW', 61),
        ('Tshipangiso', 'Average', 'ST', 63),
        ('Dintwa', 'Average', 'RW', 60),
        ('Baruti', 'Average', 'ST', 62),
        ('Katlego Khube', 'Average', 'GK', 66),
        ('Thatayaone Ditlhokwe', 'Defender', 'CB', 71),
        ('Isaac Paaswan', 'Defender', 'CB', 67),
        ('Thabo Leinanyane', 'Defender', 'LB', 66),
        ('Gape Mohutsiwa', 'Defender', 'RB', 67),
        ('Thabiso Sandara', 'Average', 'CM', 67),
        ('Tumisang Orebonye', 'Average', 'CM', 69),
        ('Oarabile Sekwena', 'Average', 'CM', 66),
        ('Tefo Passiphatla', 'Average', 'ST', 68),
        ('Kabelo Seakanyeng', 'Good Striker', 'ST', 71),
        ('Lebogang Ditsele', 'Average', 'LW', 66),
        ('Thabang Sesinyi', 'Average', 'RW', 67),
    ],
    "Brazil": [
        ('Alisson Becker', 'World Class', 'GK', 89),
        ('Danilo', 'Defender', 'RB', 83),
        ('Marquinhos', 'Defender', 'CB', 87),
        ('Thiago Silva', 'Defender', 'CB', 85),
        ('Alex Sandro', 'Defender', 'LB', 81),
        ('Casemiro', 'Elite Midfielder', 'CM', 86),
        ('Bruno Guimaraes', 'Elite Midfielder', 'CM', 85),
        ('Vinicius Jr', 'Good Striker', 'LW', 90),
        ('Rodrygo', 'Good Striker', 'ST', 85),
        ('Raphinha', 'Good Striker', 'RW', 84),
        ('Richarlison', 'Good Striker', 'ST', 83),
        ('Bento', 'Average', 'GK', 76),
        ('Fabricio Bruno', 'Defender', 'CB', 78),
        ('Lucas Beraldo', 'Defender', 'CB', 76),
        ('Guilherme Arana', 'Defender', 'LB', 80),
        ('Danilo', 'Defender', 'RB', 80),
        ('Andre', 'Average', 'CM', 80),
        ('Gerson', 'Average', 'CM', 80),
        ('Joelinton', 'Average', 'CM', 80),
        ('Richarlison', 'Good Striker', 'ST', 82),
        ('Matheus Cunha', 'Good Striker', 'ST', 82),
        ('Gabriel Martinelli', 'Good Striker', 'LW', 84),
        ('Estevao', 'Average', 'RW', 79),
    ],
    "Brunei": [
        ('Haimie Anak Nyaring', 'Average', 'GK', 60),
        ('Muhammad Naziruddin', 'Defender', 'LB', 57),
        ('Yazid Zailani', 'Defender', 'CB', 58),
        ('Abdul Aziz Tamit', 'Defender', 'CB', 57),
        ('Faiq Bolkiah', 'Defender', 'RB', 56),
        ('Wan Kuzri', 'Average', 'CM', 59),
        ('Najib Tarif', 'Average', 'CM', 58),
        ('Azwan Ali', 'Average', 'LW', 60),
        ('Razimie Ramlli', 'Average', 'ST', 60),
        ('Adi Said', 'Average', 'RW', 59),
        ('Mohamad Fakhrul Radhi', 'Average', 'ST', 60),
        ('Haimie Anak Nyaring', 'Average', 'GK', 60),
        ('Ahmad Syazwan', 'Defender', 'CB', 60),
        ('Muhammad Naziruddin', 'Defender', 'CB', 59),
        ('Mohd Helmi', 'Defender', 'LB', 59),
        ('Muhammad Fakhoruddin', 'Defender', 'RB', 60),
        ('Abdul Aziz Tamit', 'Average', 'CM', 61),
        ('Nur Ikhwan Othman', 'Average', 'CM', 60),
        ('Muhammad Aminuddin', 'Average', 'CM', 59),
        ('Faiq Bolkiah', 'Good Striker', 'ST', 63),
        ('Razimie Ramlli', 'Good Striker', 'ST', 62),
        ('Mohd Asri', 'Average', 'LW', 60),
        ('Muhammad Hakimi', 'Average', 'RW', 59),
    ],
    "Bulgaria": [
        ('Mihaylov', 'Average', 'GK', 66),
        ('Nedyalkov', 'Defender', 'LB', 67),
        ('Petkov', 'Defender', 'CB', 68),
        ('Hristov', 'Defender', 'CB', 66),
        ('Simeonov', 'Defender', 'RB', 65),
        ('Kostadinov', 'Average', 'CM', 68),
        ('Chochev', 'Average', 'CM', 66),
        ('Yanev', 'Average', 'LW', 67),
        ('Despodov', 'Average', 'ST', 70),
        ('Kirilov', 'Average', 'RW', 65),
        ('Vasilev', 'Average', 'ST', 66),
        ('Daniel Naumov', 'Average', 'GK', 65),
        ('Valentin Antov', 'Defender', 'CB', 68),
        ('Hristiyan Petrov', 'Defender', 'CB', 67),
        ('Dimitar Velkovski', 'Defender', 'LB', 66),
        ('Ivan Turitsov', 'Defender', 'RB', 67),
        ('Andrian Kraev', 'Average', 'CM', 69),
        ('Filip Krastev', 'Average', 'CM', 68),
        ('Ilian Iliev', 'Average', 'CM', 66),
        ('Spas Delev', 'Average', 'ST', 68),
        ('Georgi Rusev', 'Average', 'ST', 67),
        ('Zdravko Dimitrov', 'Average', 'LW', 66),
        ('Kiril Despodov', 'Average', 'RW', 71),
    ],
    "Burkina Faso": [
        ('Koffi', 'Average', 'GK', 74),
        ('Kaboré', 'Defender', 'RB', 74),
        ('Tapsoba', 'Defender', 'CB', 76),
        ('Sanou', 'Defender', 'CB', 73),
        ('Guira', 'Defender', 'LB', 71),
        ('Kaboré M', 'Average', 'CM', 73),
        ('Sanou M', 'Average', 'CM', 72),
        ('Traoré B', 'Average', 'LW', 74),
        ('Djédjé', 'Average', 'ST', 73),
        ('Bayala', 'Average', 'RW', 72),
        ('Tapsoba E', 'Average', 'ST', 74),
        ('Kilian Nikiema', 'Average', 'GK', 68),
        ('Nasser Yacouba Djiga', 'Defender', 'CB', 72),
        ('Issoufou Dayo', 'Defender', 'CB', 74),
        ('Steeve Yago', 'Defender', 'LB', 73),
        ('Issa Kaboré', 'Defender', 'RB', 75),
        ('Stéphane Aziz Ki', 'Average', 'CM', 73),
        ('Ismahila Ouédraogo', 'Average', 'CM', 70),
        ('Cédric Badolo', 'Average', 'CM', 72),
        ('Lassina Traoré', 'Good Striker', 'ST', 75),
        ('Ousseni Bouda', 'Average', 'ST', 70),
        ('Georgi Minoungou', 'Average', 'LW', 69),
        ('Cyriaque Irié', 'Average', 'RW', 71),
    ],
    "Burundi": [
        ('Nizigiyimana', 'Average', 'GK', 62),
        ('Hakizimana', 'Defender', 'RB', 60),
        ('Nduwimana', 'Defender', 'CB', 61),
        ('Ntahomvukiye', 'Defender', 'CB', 60),
        ('Harerimana', 'Defender', 'LB', 59),
        ('Moussa', 'Average', 'CM', 61),
        ('Kamana', 'Average', 'CM', 60),
        ('Fitina', 'Average', 'LW', 60),
        ('Abdoul Razak', 'Average', 'ST', 62),
        ('Ciza', 'Average', 'RW', 59),
        ('Bigirimana', 'Average', 'ST', 61),
        ('Jonathan Nahimana', 'Average', 'GK', 67),
        ('Fiston Nizigiyimana', 'Defender', 'CB', 69),
        ('Patrick Nahimana', 'Defender', 'CB', 67),
        ('Aimé Nduwimana', 'Defender', 'LB', 66),
        ('Kevin Ndayishimiye', 'Defender', 'RB', 68),
        ('Gael Bigirimana', 'Average', 'CM', 72),
        ('Frédéric Nsabiyumva', 'Average', 'CM', 69),
        ('Cédric Nizigimana', 'Average', 'CM', 67),
        ('Benoît Nshimirimana', 'Average', 'ST', 70),
        ('Freddy Nkwizi', 'Average', 'ST', 68),
        ('Saido Berahino', 'Good Striker', 'LW', 73),
        ('Iradukunda', 'Average', 'RW', 67),
    ],
    "Cambodia": [
        ('Keo Soksela', 'Average', 'GK', 60),
        ('Chhun Bindar', 'Defender', 'LB', 57),
        ('Soeuy Visal', 'Defender', 'CB', 58),
        ('Nen Sothearoth', 'Defender', 'CB', 57),
        ('Sareth Krya', 'Defender', 'RB', 56),
        ('Prak Mony Udom', 'Average', 'CM', 59),
        ('Kouch Sokumpheak', 'Average', 'CM', 58),
        ('Sok Pheng', 'Average', 'LW', 60),
        ('Chan Vathanaka', 'Average', 'ST', 60),
        ('Keo Sokpheng', 'Average', 'RW', 59),
        ('Cristian Boude', 'Average', 'ST', 60),
        ('Keo Soksela', 'Average', 'GK', 62),
        ('Sos Suhana', 'Defender', 'CB', 63),
        ('Hong Pheng', 'Defender', 'CB', 62),
        ('Chhom Chansovorn', 'Defender', 'LB', 61),
        ('Kouch Sokumpheak', 'Defender', 'RB', 62),
        ('Orn Chanpolin', 'Average', 'CM', 64),
        ('In Sodavid', 'Average', 'CM', 63),
        ('Kouch Sokhon', 'Average', 'CM', 62),
        ('Sok Chanrasmey', 'Good Striker', 'ST', 65),
        ('Prak Mony Udom', 'Good Striker', 'ST', 66),
        ('Chan Vathanaka', 'Average', 'LW', 67),
        ('Keo Sokpheng', 'Average', 'RW', 64),
    ],
    "Cameroon": [
        ('Onana', 'World Class', 'GK', 84),
        ('Fai', 'Defender', 'RB', 76),
        ('Castelletto', 'Defender', 'CB', 75),
        ('Ngadeu', 'Defender', 'CB', 77),
        ('Tolo', 'Defender', 'LB', 74),
        ('Hongla', 'Average', 'CM', 75),
        ('Zambo Anguissa', 'Elite Midfielder', 'CM', 79),
        ('Choupo-Moting', 'Good Striker', 'LW', 78),
        ('Aboubakar', 'Good Striker', 'ST', 79),
        ('Bassogog', 'Average', 'RW', 75),
        ('Moumi Ngamaleu', 'Average', 'ST', 73),
        ('Simon Ngapandouetnbu', 'Average', 'GK', 69),
        ('Jean-Charles Castelletto', 'Defender', 'CB', 74),
        ('Christopher Wooh', 'Defender', 'CB', 73),
        ('Nouhou Tolo', 'Defender', 'LB', 74),
        ('Junior Tchamadeu', 'Defender', 'RB', 72),
        ('Arthur Avom', 'Average', 'CM', 70),
        ('Brice Ambina', 'Average', 'CM', 69),
        ('Martin Ndzie', 'Average', 'CM', 72),
        ('Frank Magri', 'Good Striker', 'ST', 74),
        ('Patrick Soko', 'Average', 'ST', 71),
        ('Danny Namaso', 'Average', 'LW', 70),
        ('Karl Etta Eyong', 'Average', 'RW', 69),
    ],
    "Canada": [
        ('Maxime Crépeau', 'Average', 'GK', 73),
        ('Alphonso Davies', 'Defender', 'LB', 81),
        ('Steve Vitoria', 'Defender', 'CB', 68),
        ('Kamal Miller', 'Defender', 'CB', 69),
        ('Alistair Johnston', 'Defender', 'RB', 70),
        ('Stephen Eustáquio', 'Average', 'CM', 72),
        ('Atiba Hutchinson', 'Average', 'CM', 70),
        ('Tajon Buchanan', 'Average', 'LW', 72),
        ('Cyle Larin', 'Average', 'ST', 71),
        ('Richie Laryea', 'Average', 'RW', 69),
        ('Jonathan David', 'Average', 'ST', 73),
        ('Dayne St. Clair', 'Average', 'GK', 73),
        ('Kamal Miller', 'Defender', 'CB', 72),
        ('Joel Waterman', 'Defender', 'CB', 70),
        ('Samuel Adekugbe', 'Defender', 'LB', 72),
        ('Richie Laryea', 'Defender', 'RB', 73),
        ('Jonathan Osorio', 'Average', 'CM', 73),
        ('Nathan Saliba', 'Average', 'CM', 70),
        ('Mathieu Choinière', 'Average', 'CM', 71),
        ('Cyle Larin', 'Good Striker', 'ST', 75),
        ('Tani Oluwaseyi', 'Average', 'ST', 71),
        ('Jacob Shaffelburg', 'Average', 'LW', 72),
        ('Jayden Nelson', 'Average', 'RW', 70),
    ],
    "Cape Verde": [
        ('Vozinha', 'Average', 'GK', 72),
        ('Stopira', 'Defender', 'RB', 70),
        ('Diney', 'Defender', 'CB', 71),
        ('Bébé', 'Defender', 'CB', 70),
        ('Fortes', 'Defender', 'LB', 69),
        ('Nuno Rocha', 'Average', 'CM', 71),
        ('Tavares', 'Average', 'CM', 70),
        ('Olim', 'Average', 'LW', 70),
        ('Garry Rodrigues', 'Good Striker', 'ST', 74),
        ('Platini', 'Average', 'RW', 71),
        ('Ryan Mendes', 'Average', 'ST', 72),
        ('Vozinha', 'Average', 'GK', 71),
        ('Stopira', 'Defender', 'CB', 73),
        ('Borja', 'Defender', 'CB', 72),
        ('Diney', 'Defender', 'LB', 71),
        ('Steve Fortes', 'Defender', 'RB', 72),
        ('Nuno Borges', 'Average', 'CM', 70),
        ('Jamiro Monteiro', 'Average', 'CM', 73),
        ('Pelé', 'Average', 'CM', 72),
        ('Ryan Mendes', 'Good Striker', 'ST', 75),
        ('Willy Semedo', 'Average', 'ST', 71),
        ('Garry Rodrigues', 'Good Striker', 'LW', 76),
        ('Dailon Livramento', 'Average', 'RW', 73),
    ],
    "Cayman Islands": [
        ('Shaquin Grant', 'Average', 'GK', 54),
        ('Jermaine Baker', 'Defender', 'LB', 51),
        ('Mason Duval', 'Defender', 'CB', 52),
        ('Oshane Hall', 'Defender', 'CB', 51),
        ('Kensell Coe', 'Defender', 'RB', 50),
        ('Woodsley Whittaker', 'Average', 'CM', 53),
        ('Troy Ebanks', 'Average', 'CM', 52),
        ('Lorento Williams', 'Average', 'LW', 54),
        ('Rommie Johnson', 'Average', 'ST', 54),
        ('Lumbala Mbola', 'Average', 'RW', 53),
        ('Andreas Afonso', 'Average', 'ST', 54),
        ('Shaquin Harris', 'Average', 'GK', 56),
        ('Micheal Martin', 'Defender', 'CB', 55),
        ('Waylon Ray', 'Defender', 'CB', 54),
        ('Dion Brandon', 'Defender', 'LB', 53),
        ('Jermaine Johnson', 'Defender', 'RB', 54),
        ('Matthew Duarte', 'Average', 'CM', 56),
        ('Kahim Kelly', 'Average', 'CM', 55),
        ('Oshane West', 'Average', 'CM', 54),
        ('Andrés Ruiz', 'Average', 'ST', 56),
        ('Magne Davidsen', 'Average', 'ST', 55),
        ('Graham Robinson', 'Average', 'LW', 54),
        ('Ronaldo Wright', 'Average', 'RW', 53),
    ],
    "Central African Republic": [
        ('Goroh', 'Average', 'GK', 61),
        ('Moké', 'Defender', 'RB', 59),
        ('Ngaïssona', 'Defender', 'CB', 60),
        ('Kondogbia', 'Defender', 'CB', 59),
        ('Yagoura', 'Defender', 'LB', 58),
        ('Touré', 'Average', 'CM', 60),
        ('Dombia', 'Average', 'CM', 59),
        ('Saïdou', 'Average', 'LW', 59),
        ('Gouré', 'Average', 'ST', 61),
        ('Madjirimaké', 'Average', 'RW', 58),
        ('Bissmang', 'Average', 'ST', 60),
        ('Jonathan Doymond', 'Average', 'GK', 66),
        ('Thierry Bokoumou', 'Defender', 'CB', 67),
        ('Geoffrey Kondogbia', 'Defender', 'CB', 76),
        ('Flavien Boyomo', 'Defender', 'LB', 70),
        ('Chris Kiki', 'Defender', 'RB', 66),
        ('Thomas Ngimbi', 'Average', 'CM', 68),
        ('Ludovic Gbeto', 'Average', 'CM', 67),
        ('Moussa Limbélé', 'Average', 'CM', 66),
        ('Seydou Doumbia', 'Good Striker', 'ST', 73),
        ('Fodé Kourouma', 'Average', 'ST', 66),
        ('Louis Mafouta', 'Average', 'LW', 69),
        ('Samuel Nlend', 'Average', 'RW', 65),
    ],
    "Chad": [
        ('Hiver', 'Average', 'GK', 61),
        ('Naimbaye', 'Defender', 'RB', 59),
        ('Djim', 'Defender', 'CB', 60),
        ('Abdraman', 'Defender', 'CB', 59),
        ('Bechir', 'Defender', 'LB', 58),
        ('Armand', 'Average', 'CM', 60),
        ('Hissène', 'Average', 'CM', 59),
        ('Ngouyamba', 'Average', 'LW', 59),
        ('Mbangoustouna', 'Average', 'ST', 61),
        ('Abakar', 'Average', 'RW', 58),
        ('Mbarouk', 'Average', 'ST', 60),
        ('Hissein Souleymane', 'Average', 'GK', 65),
        ('Ahmed Amine Youssouf', 'Defender', 'CB', 66),
        ('Moundounga', 'Defender', 'CB', 65),
        ('Brahim Ndoungui', 'Defender', 'LB', 64),
        ('Ezechiel Nadjiram', 'Defender', 'RB', 65),
        ('Mazin Ahmat', 'Average', 'CM', 65),
        ('Abdraman', 'Average', 'CM', 64),
        ('Maroungar', 'Average', 'CM', 63),
        ('Cédric Bakambu', 'Good Striker', 'ST', 67),
        ('Mariou Amine', 'Average', 'ST', 64),
        ('Marouan Chaâpo', 'Average', 'LW', 63),
        ('Mahamat Agner', 'Average', 'RW', 62),
    ],
    "Chile": [
        ('Bravo', 'Average', 'GK', 79),
        ('Mena', 'Defender', 'LB', 76),
        ('Guerrero', 'Defender', 'CB', 75),
        ('Maripan', 'Defender', 'CB', 78),
        ('Isla', 'Defender', 'RB', 74),
        ('Aranguiz', 'Average', 'CM', 78),
        ('Pulgar', 'Average', 'CM', 76),
        ('Vidal', 'Average', 'CM', 77),
        ('Sanchez', 'Good Striker', 'LW', 79),
        ('Jimenez', 'Average', 'ST', 74),
        ('Davila', 'Average', 'RW', 73),
        ('Gabriel Arias', 'Average', 'GK', 74),
        ('Igor Lichnovsky', 'Defender', 'CB', 74),
        ('Benjamin Kuscevic', 'Defender', 'CB', 73),
        ('Matias Catalan', 'Defender', 'LB', 73),
        ('Thomas Galdames', 'Defender', 'RB', 72),
        ('Marcelino Nunez', 'Average', 'CM', 76),
        ('Esteban Pavez', 'Average', 'CM', 74),
        ('Cesar Perez', 'Average', 'CM', 72),
        ('Ben Brereton Diaz', 'Good Striker', 'ST', 80),
        ('Victor Davila', 'Average', 'ST', 74),
        ('Cristian Zavala', 'Average', 'LW', 72),
        ('Marcos Bolados', 'Average', 'RW', 73),
    ],
    "China": [
        ('Yan Junling', 'Average', 'GK', 71),
        ('Li Lei', 'Defender', 'LB', 69),
        ('Zhu Chenjie', 'Defender', 'CB', 70),
        ('Jiang Guangtai', 'Defender', 'CB', 70),
        ('Zhang Linpeng', 'Defender', 'RB', 69),
        ('Wu Xinghan', 'Average', 'CM', 70),
        ('Li Ke', 'Average', 'CM', 69),
        ('Wei Shihao', 'Average', 'LW', 71),
        ('Zhang Yuning', 'Average', 'ST', 71),
        ('Wu Lei', 'Average', 'RW', 71),
        ('Elkeson', 'Average', 'ST', 71),
        ('Liu Dianzuo', 'Average', 'GK', 70),
        ('Han Pengfei', 'Defender', 'CB', 68),
        ('Jiang Shenglong', 'Defender', 'CB', 69),
        ('Liu Yang', 'Defender', 'LB', 70),
        ('Wang Zhenao', 'Defender', 'RB', 69),
        ('Wang Shangyuan', 'Average', 'CM', 71),
        ('Huang Zhengyu', 'Average', 'CM', 69),
        ('Xie Wenneng', 'Average', 'CM', 70),
        ('Wang Ziming', 'Good Striker', 'ST', 70),
        ('Behram Abduweli', 'Good Striker', 'ST', 68),
        ('Wei Shihao', 'Average', 'LW', 71),
        ('Cao Yongjing', 'Average', 'RW', 70),
    ],
    "Chinese Taipei": [
        ('Pan Wen-chih', 'Average', 'GK', 65),
        ('Wang Chih-cheng', 'Defender', 'LB', 62),
        ('Huang Tien-mu', 'Defender', 'CB', 63),
        ('Chen Wei-chuan', 'Defender', 'CB', 62),
        ('Lee Hsiang-chi', 'Defender', 'RB', 61),
        ('Chen Po-liang', 'Average', 'CM', 64),
        ('Huang Hwei-ming', 'Average', 'CM', 63),
        ('Wu Chun-ching', 'Average', 'LW', 65),
        ('Chuang Wei-chuan', 'Average', 'ST', 65),
        ('Muti Albar', 'Average', 'RW', 64),
        ('Gao Wei-jie', 'Average', 'ST', 65),
        ('Pan Wen-chien', 'Average', 'GK', 63),
        ('Wang Ruei', 'Defender', 'CB', 64),
        ('Chen Wei-chuan', 'Defender', 'CB', 63),
        ('Lee Hsiang-chih', 'Defender', 'LB', 62),
        ('Tsou Yuu', 'Defender', 'RB', 63),
        ('Chen Hao-wei', 'Average', 'CM', 65),
        ('Lin Cheng-yi', 'Average', 'CM', 64),
        ('Bao Sheng-hung', 'Average', 'CM', 63),
        ('Chu En-le', 'Good Striker', 'ST', 66),
        ('Ngan Shun-kai', 'Good Striker', 'ST', 65),
        ('Wei Chih-hung', 'Average', 'LW', 63),
        ('Mao Li-je', 'Average', 'RW', 64),
    ],
    "Colombia": [
        ('Ospina', 'Average', 'GK', 80),
        ('Arias', 'Defender', 'RB', 79),
        ('Mina', 'Defender', 'CB', 82),
        ('Sanchez', 'Defender', 'CB', 80),
        ('Machado', 'Defender', 'LB', 77),
        ('Barrios', 'Average', 'CM', 78),
        ('Uribe', 'Average', 'CM', 79),
        ('James', 'Elite Midfielder', 'CM', 83),
        ('Diaz', 'Good Striker', 'LW', 85),
        ('Borre', 'Average', 'ST', 77),
        ('Cuadrado', 'Good Striker', 'RW', 81),
        ('Camilo Vargas', 'Average', 'GK', 76),
        ('Carlos Cuesta', 'Defender', 'CB', 78),
        ('Yerson Mosquera', 'Defender', 'CB', 78),
        ('Deiver Machado', 'Defender', 'LB', 76),
        ('Santiago Arias', 'Defender', 'RB', 76),
        ('Kevin Castano', 'Average', 'CM', 74),
        ('Juan Fernando Quintero', 'Average', 'CM', 78),
        ('Yaser Asprilla', 'Average', 'CM', 76),
        ('Jhon Cordoba', 'Good Striker', 'ST', 80),
        ('Miguel Borja', 'Good Striker', 'ST', 80),
        ('Luis Sinisterra', 'Good Striker', 'LW', 81),
        ('Jorge Carrascal', 'Average', 'RW', 76),
    ],
    "Comoros": [
        ('Ahamada', 'Average', 'GK', 66),
        ('Youssouf', 'Defender', 'RB', 64),
        ('Abdallah', 'Defender', 'CB', 65),
        ('Bakari', 'Defender', 'CB', 64),
        ("M'Dahoma", 'Defender', 'LB', 63),
        ('Mouchine', 'Average', 'CM', 65),
        ('Raoul', 'Average', 'CM', 64),
        ('Bourhane', 'Average', 'LW', 65),
        ('Moumouni', 'Average', 'ST', 66),
        ('Ben Nasser', 'Average', 'RW', 63),
        ('Maël', 'Average', 'ST', 65),
        ('Salim Ben Boina', 'Average', 'GK', 70),
        ('Ahmed Soilihi', 'Defender', 'CB', 71),
        ('Abdel-Hakim Abdallah', 'Defender', 'CB', 70),
        ('Yannis Kari', 'Defender', 'LB', 68),
        ('Ismaël Boura', 'Defender', 'RB', 69),
        ('Iyad Mohamed', 'Average', 'CM', 71),
        ("Youssef M'Changama", 'Average', 'CM', 73),
        ('Rémy Vita', 'Average', 'CM', 68),
        ('Rafiki Saïd', 'Good Striker', 'ST', 72),
        ('Aboubacar Ali', 'Average', 'ST', 67),
        ('Faïz Selemani', 'Good Striker', 'LW', 73),
        ('Aymeric Ahmed', 'Average', 'RW', 68),
    ],
    "Congo": [
        ('Londji', 'Average', 'GK', 66),
        ('Baudry', 'Defender', 'RB', 64),
        ('Kakou', 'Defender', 'CB', 65),
        ('Andouin', 'Defender', 'CB', 64),
        ('Diané', 'Defender', 'LB', 63),
        ('Malburet', 'Average', 'CM', 65),
        ('Bissiki', 'Average', 'CM', 64),
        ('Ganavou', 'Average', 'LW', 64),
        ('Ibara', 'Average', 'ST', 66),
        ('Ngoka', 'Average', 'RW', 63),
        ('Bakoua', 'Average', 'ST', 65),
        ('Christoffer Mafoumbi', 'Average', 'GK', 69),
        ('Marcel Tisserand', 'Defender', 'CB', 73),
        ('Bruno Ecuele Manga', 'Defender', 'CB', 74),
        ('Daniels Adjei', 'Defender', 'LB', 68),
        ('Bernard Itoua', 'Defender', 'RB', 69),
        ('Cabalaku Mbiyavanga', 'Average', 'CM', 69),
        ('Herve Dennis', 'Average', 'CM', 70),
        ('Cherif Ncube', 'Average', 'CM', 67),
        ('Cédric Bakambu', 'Good Striker', 'ST', 76),
        ('Preston Ndala', 'Average', 'ST', 68),
        ('Silvère Ganvoula', 'Average', 'LW', 71),
        ('Thierry Alevon', 'Average', 'RW', 67),
    ],
    "Cook Islands": [
        ('Mike Saunders', 'Average', 'GK', 49),
        ('Lee Harmony', 'Defender', 'LB', 46),
        ('Tony Jamieson', 'Defender', 'CB', 47),
        ('Paavo Korhonen', 'Defender', 'CB', 46),
        ('Nathan Tissam', 'Defender', 'RB', 45),
        ('Tala Iosefo', 'Average', 'CM', 48),
        ('Emiel Hall', 'Average', 'CM', 47),
        ('Paul Tuaivi', 'Average', 'LW', 49),
        ('Harmon Haruru', 'Average', 'ST', 49),
        ('Mark Short', 'Average', 'RW', 48),
        ('Marion Harmon', 'Average', 'ST', 49),
        ('Josh Karika', 'Average', 'GK', 50),
        ('Paul Vakalepu', 'Defender', 'CB', 49),
        ('Tahuia Ngatokorua', 'Defender', 'CB', 48),
        ('Avi Pukoku', 'Defender', 'LB', 47),
        ('Tony Samuela', 'Defender', 'RB', 48),
        ('Nathan Tisam', 'Average', 'CM', 49),
        ('Mii Joseph', 'Average', 'CM', 48),
        ('Dwayne Tiputoa', 'Average', 'CM', 47),
        ('Dalroy Sayles', 'Average', 'ST', 50),
        ('Paora Motu', 'Average', 'ST', 49),
        ('Maro Bonsu-Maro', 'Average', 'LW', 48),
        ('Tepaali Rasmussen', 'Average', 'RW', 47),
    ],
    "Costa Rica": [
        ('Keylor Navas', 'Average', 'GK', 73),
        ('Francisco Calvo', 'Defender', 'LB', 70),
        ('Oscar Duarte', 'Defender', 'CB', 71),
        ('Keysher Fuller', 'Defender', 'CB', 70),
        ('Carlos Martínez', 'Defender', 'RB', 69),
        ('Celso Borges', 'Average', 'CM', 72),
        ('Yeltsin Tejeda', 'Average', 'CM', 71),
        ('Joel Campbell', 'Average', 'LW', 73),
        ('Anthony Contreras', 'Average', 'ST', 72),
        ('Manfred Ugalde', 'Average', 'RW', 71),
        ('Johan Venegas', 'Average', 'ST', 73),
        ('Patrick Sequeira', 'Average', 'GK', 70),
        ('Francisco Calvo', 'Defender', 'CB', 74),
        ('Juan Pablo Vargas', 'Defender', 'CB', 72),
        ('Joseph Mora', 'Defender', 'LB', 71),
        ('Santiago van der Putten', 'Defender', 'RB', 68),
        ('Orlando Galo', 'Average', 'CM', 71),
        ('Jefferson Brenes', 'Average', 'CM', 70),
        ('Alejandro Bran', 'Average', 'CM', 69),
        ('Manfred Ugalde', 'Good Striker', 'ST', 73),
        ('Warren Madrigal', 'Average', 'ST', 69),
        ('Andy Rojas', 'Average', 'LW', 67),
        ('Kenneth Vargas', 'Average', 'RW', 70),
    ],
    "Croatia": [
        ('Livaković', 'Average', 'GK', 83),
        ('Sosa', 'Defender', 'LB', 80),
        ('Gvardiol', 'Defender', 'CB', 86),
        ('Šutalo', 'Defender', 'CB', 81),
        ('Juranović', 'Defender', 'RB', 80),
        ('Modrić', 'Elite Midfielder', 'CM', 86),
        ('Kovačić', 'Elite Midfielder', 'CM', 84),
        ('Perišić', 'Good Striker', 'LW', 82),
        ('Kramarić', 'Good Striker', 'ST', 82),
        ('Pašalić', 'Average', 'RW', 81),
        ('Budimir', 'Average', 'ST', 80),
        ('Ivor Pandur', 'GK', 'GK', 76),
        ('Duje Ćaleta-Car', 'Defender', 'CB', 80),
        ('Josip Šutalo', 'Defender', 'CB', 81),
        ('Marin Pongračić', 'Defender', 'LB', 80),
        ('Josip Stanišić', 'Defender', 'RB', 81),
        ('Nikola Vlašić', 'Elite Midfielder', 'CM', 82),
        ('Mario Pašalić', 'Average', 'CM', 81),
        ('Nikola Moro', 'Average', 'CM', 79),
        ('Ante Budimir', 'Good Striker', 'ST', 81),
        ('Petar Musa', 'Average', 'ST', 78),
        ('Marco Pašalić', 'Average', 'LW', 76),
        ('Igor Matanović', 'Average', 'RW', 75),
    ],
    "Cuba": [
        ('Sandy Sánchez', 'Average', 'GK', 60),
        ('Dácil Torrez', 'Defender', 'LB', 57),
        ('Yosel Piedra', 'Defender', 'CB', 58),
        ('Yordan Santa Cruz', 'Defender', 'CB', 57),
        ('Karel Espino', 'Defender', 'RB', 56),
        ('Néstor Rondón', 'Average', 'CM', 59),
        ('Onel Hernández', 'Average', 'CM', 58),
        ('Maikel Reyes', 'Average', 'LW', 60),
        ('Luís Paradela', 'Average', 'ST', 60),
        ('Maykel Reyes', 'Average', 'RW', 59),
        ('Daniel Benítez', 'Average', 'ST', 60),
        ('Sandy Sánchez', 'Average', 'GK', 63),
        ('Yosel Piedra', 'Defender', 'CB', 62),
        ('David Ramírez', 'Defender', 'CB', 61),
        ('Modesto Mendez', 'Defender', 'LB', 60),
        ('Andy Najar', 'Defender', 'RB', 65),
        ('Luís Paradela', 'Average', 'CM', 64),
        ('Yordan Santa Cruz', 'Average', 'CM', 62),
        ('Onel Hernández', 'Average', 'CM', 67),
        ('Maikel Reyes', 'Average', 'ST', 63),
        ('Maykel Reyes', 'Average', 'ST', 64),
        ('Dairon Blanco', 'Average', 'LW', 65),
        ('César Abadía', 'Average', 'RW', 61),
    ],
    "Curacao": [
        ('Eloy Room', 'Average', 'GK', 67),
        ('Aurelien Rigters', 'Defender', 'LB', 64),
        ('Darryl Lachman', 'Defender', 'CB', 65),
        ('Cuco Martina', 'Defender', 'CB', 64),
        ('Ronald Plat', 'Defender', 'RB', 63),
        ('Leandro Bacuna', 'Average', 'CM', 66),
        ('Lutsen Goudmijn', 'Average', 'CM', 65),
        ('Gervane Kastaneer', 'Average', 'LW', 67),
        ('Jarchinio Antonia', 'Average', 'ST', 67),
        ('Vurnon Anita', 'Average', 'RW', 66),
        ('Rangelo Janga', 'Average', 'ST', 67),
        ('Eloy Room', 'Average', 'GK', 70),
        ('Darryl Lachman', 'Defender', 'CB', 70),
        ('Jurich Carolina', 'Defender', 'CB', 67),
        ('Shermar Martina', 'Defender', 'LB', 65),
        ('Cuco Martina', 'Defender', 'RB', 68),
        ('Leandro Bacuna', 'Average', 'CM', 70),
        ('Jaïro Riedewald', 'Average', 'CM', 72),
        ('Vurnon Anita', 'Average', 'CM', 68),
        ('Garry Rodrigues', 'Good Striker', 'ST', 72),
        ('Jafar Arias', 'Average', 'ST', 66),
        ('Juninho Bacuna', 'Average', 'LW', 69),
        ('Rangelo Janga', 'Average', 'RW', 67),
    ],
    "Cyprus": [
        ('Panagi', 'Average', 'GK', 60),
        ('Ioannou', 'Defender', 'LB', 61),
        ('Sotiriou', 'Defender', 'CB', 62),
        ('Gounaris', 'Defender', 'CB', 60),
        ('Kyriakou', 'Defender', 'RB', 59),
        ('Kastanos', 'Average', 'CM', 62),
        ('Makris', 'Average', 'CM', 60),
        ('Pittas', 'Average', 'LW', 61),
        ('Artymatas', 'Average', 'ST', 63),
        ('Tziambouris', 'Average', 'RW', 60),
        ('Papastylianos', 'Average', 'ST', 59),
        ('Neofytos Michael', 'Average', 'GK', 65),
        ('Dimitris Hrisostomou', 'Defender', 'CB', 67),
        ('Nicholas Ioannou', 'Defender', 'CB', 66),
        ('Andreas Avraam', 'Defender', 'LB', 65),
        ('Marios Ilia', 'Defender', 'RB', 64),
        ('Kostakis Artymatas', 'Average', 'CM', 66),
        ('Dimitris Theodorou', 'Average', 'CM', 65),
        ('Grigoris Kastanos', 'Average', 'CM', 68),
        ('Marinos Tzionis', 'Average', 'ST', 66),
        ('Iasonas Pierias', 'Average', 'ST', 65),
        ('Charalambos Kyriakou', 'Average', 'LW', 64),
        ('Onisiforos Roushias', 'Average', 'RW', 63),
    ],
    "Czech Republic": [
        ('Kovář', 'Average', 'GK', 74),
        ('Zima', 'Defender', 'LB', 74),
        ('Brabec', 'Defender', 'CB', 75),
        ('Holeš', 'Defender', 'CB', 74),
        ('Coufal', 'Defender', 'RB', 78),
        ('Souček', 'Average', 'CM', 78),
        ('Ševčík', 'Average', 'CM', 74),
        ('Provod', 'Average', 'LW', 76),
        ('Chytil', 'Average', 'ST', 76),
        ('Sadílek', 'Average', 'RW', 74),
        ('Kuchta', 'Average', 'ST', 75),
        ('Jiří Letáček', 'GK', 'GK', 77),
        ('David Zima', 'Defender', 'CB', 79),
        ('Tomáš Kalas', 'Defender', 'CB', 80),
        ('Tomáš Holeš', 'Defender', 'LB', 79),
        ('Pavel Kadeřábek', 'Defender', 'RB', 79),
        ('Tomáš Souček', 'Elite Midfielder', 'CM', 84),
        ('Alex Král', 'Average', 'CM', 80),
        ('Lukáš Červ', 'Average', 'CM', 77),
        ('Patrik Schick', 'Elite Midfielder', 'ST', 83),
        ('Tomáš Chorý', 'Good Striker', 'ST', 80),
        ('Antonín Barák', 'Good Striker', 'LW', 81),
        ('Jakub Pešek', 'Average', 'RW', 78),
    ],
    "DR Congo": [
        ('Mpasi', 'Average', 'GK', 74),
        ('Kalulu', 'Defender', 'RB', 73),
        ('Makusu', 'Defender', 'CB', 72),
        ('Mbemba', 'Defender', 'CB', 74),
        ('Tisserand', 'Defender', 'LB', 73),
        ('Mputu', 'Average', 'CM', 72),
        ('Luyindama', 'Average', 'CM', 73),
        ('Bakambu', 'Good Striker', 'LW', 76),
        ('Mbokani', 'Average', 'ST', 74),
        ('Wissa', 'Average', 'RW', 73),
        ('Meschack', 'Average', 'ST', 72),
        ('Timothy Fayulu', 'Average', 'GK', 72),
        ('Rocky Bushiri', 'Defender', 'CB', 73),
        ('Steve Kapuadi', 'Defender', 'CB', 72),
        ('Arthur Masuaku', 'Defender', 'LB', 75),
        ('Gedeon Kalulu', 'Defender', 'RB', 74),
        ('Noah Sadiki', 'Average', 'CM', 74),
        ('Samuel Moutoussamy', 'Average', 'CM', 72),
        ('Brian Cipenga', 'Average', 'CM', 70),
        ('Cedric Bakambu', 'Good Striker', 'ST', 76),
        ('Samuel Essende', 'Average', 'ST', 72),
        ('Theo Bongonda', 'Average', 'LW', 74),
        ('Nathanael Mbuku', 'Average', 'RW', 73),
    ],
    "Denmark": [
        ('Schmeichel', 'Average', 'GK', 78),
        ('Maehle', 'Defender', 'LB', 77),
        ('Christensen', 'Defender', 'CB', 81),
        ('Andersen', 'Defender', 'CB', 79),
        ('Kristensen', 'Defender', 'RB', 76),
        ('Hjulmand', 'Average', 'CM', 78),
        ('Eriksen', 'Average', 'CM', 79),
        ('Lindstrøm', 'Average', 'LW', 78),
        ('Højlund', 'Good Striker', 'ST', 81),
        ('Skov Olsen', 'Average', 'RW', 77),
        ('Dolberg', 'Average', 'ST', 78),
        ('Filip Jørgensen', 'GK', 'GK', 79),
        ('Jannik Vestergaard', 'Defender', 'CB', 80),
        ('Joachim Andersen', 'Defender', 'CB', 82),
        ('Victor Kristiansen', 'Defender', 'LB', 79),
        ('Rasmus Kristensen', 'Defender', 'RB', 78),
        ('Pierre-Emile Højbjerg', 'Elite Midfielder', 'CM', 84),
        ('Christian Eriksen', 'Elite Midfielder', 'CM', 83),
        ('Morten Hjulmand', 'Average', 'CM', 80),
        ('Rasmus Højlund', 'Good Striker', 'ST', 83),
        ('Kasper Dolberg', 'Good Striker', 'ST', 80),
        ('Mikkel Damsgaard', 'Good Striker', 'LW', 81),
        ('Anders Dreyer', 'Good Striker', 'RW', 79),
    ],
    "Djibouti": [
        ('Daher', 'Average', 'GK', 60),
        ('Abdourahman', 'Defender', 'RB', 58),
        ('Ibrahim', 'Defender', 'CB', 59),
        ('Wais', 'Defender', 'CB', 58),
        ('Farah', 'Defender', 'LB', 57),
        ('Hamadi', 'Average', 'CM', 59),
        ('Hassan', 'Average', 'CM', 58),
        ('Moussa', 'Average', 'LW', 58),
        ('Daoud', 'Average', 'ST', 60),
        ('Aden', 'Average', 'RW', 57),
        ('Mahamoud', 'Average', 'ST', 59),
        ('Houssein Aden', 'Average', 'GK', 63),
        ('Daoud Waberi', 'Defender', 'CB', 64),
        ('Hassan Mokhtar', 'Defender', 'CB', 63),
        ('Mahamoud Liban', 'Defender', 'LB', 62),
        ('Ahmed Djibril', 'Defender', 'RB', 63),
        ('Farhia Aboubakar', 'Average', 'CM', 63),
        ('Ismail Hassan', 'Average', 'CM', 62),
        ('Youssouf Ahmed', 'Average', 'CM', 61),
        ('Aboubaker Issa', 'Average', 'ST', 64),
        ('Moussa Ahmed', 'Average', 'ST', 62),
        ('Mahdi Houssein', 'Average', 'LW', 61),
        ('Mahdi Abdillahi', 'Average', 'RW', 62),
    ],
    "Dominica": [
        ('Glenson Prince', 'Average', 'GK', 60),
        ('Randell Benjamin', 'Defender', 'LB', 57),
        ('Chad Bertrand', 'Defender', 'CB', 58),
        ('Julien Wade', 'Defender', 'CB', 57),
        ('Eustace Marshall', 'Defender', 'RB', 56),
        ('Jake Rousseau', 'Average', 'CM', 59),
        ('Bryan Belasse', 'Average', 'CM', 58),
        ('Travis Joseph', 'Average', 'LW', 60),
        ('Börivaldo Bryce', 'Average', 'ST', 60),
        ('Anfernee Frederick', 'Average', 'RW', 59),
        ('Kareem Joseph', 'Average', 'ST', 60),
        ('Glenson Prince', 'Average', 'GK', 57),
        ('Chad Bertrand', 'Defender', 'CB', 56),
        ('Maurice Johnson', 'Defender', 'CB', 55),
        ('Erin George', 'Defender', 'LB', 54),
        ('Julian Wade', 'Defender', 'RB', 56),
        ('Briel Thomas', 'Average', 'CM', 57),
        ('Ashley Vigilance', 'Average', 'CM', 56),
        ('Kurt Frederick', 'Average', 'CM', 58),
        ('Brylon Henry', 'Average', 'ST', 57),
        ('Anfernee Frederick', 'Average', 'ST', 56),
        ('Shaquan Moses', 'Average', 'LW', 55),
        ('Jason Joseph', 'Average', 'RW', 54),
    ],
    "Dominican Republic": [
        ('Xavier Valdez', 'Average', 'GK', 58),
        ('César Díaz', 'Defender', 'LB', 55),
        ('Habib Gómez', 'Defender', 'CB', 56),
        ('Nelson Benítez', 'Defender', 'CB', 55),
        ('Wesly Clérino', 'Defender', 'RB', 54),
        ('Daniel Bautista', 'Average', 'CM', 57),
        ('Rony Martínez', 'Average', 'CM', 56),
        ('Edison Azcona', 'Average', 'LW', 58),
        ('Dorny Romero', 'Average', 'ST', 58),
        ('Jean Carlos López', 'Average', 'RW', 57),
        ('Peter González', 'Average', 'ST', 58),
        ('Xavier Valdez', 'Average', 'GK', 65),
        ('Luiyi de Lucas', 'Defender', 'CB', 66),
        ('Noah Dollenmayer', 'Defender', 'CB', 64),
        ('Junior Firpo', 'Defender', 'LB', 72),
        ('Michael Sambataro', 'Defender', 'RB', 63),
        ('Pablo Rosario', 'Average', 'CM', 70),
        ('Jean Carlos López', 'Average', 'CM', 67),
        ('Heinz Mörschel', 'Average', 'CM', 68),
        ('Mariano Díaz', 'Good Striker', 'ST', 72),
        ('Dorny Romero', 'Good Striker', 'ST', 70),
        ('Rafael Núñez', 'Average', 'LW', 66),
        ('Peter González', 'Average', 'RW', 67),
    ],
    "Ecuador": [
        ('Galindez', 'Average', 'GK', 76),
        ('Preciado', 'Defender', 'RB', 75),
        ('Torres', 'Defender', 'CB', 77),
        ('Arboleda', 'Defender', 'CB', 76),
        ('Paez', 'Defender', 'LB', 74),
        ('Caicedo', 'Good Striker', 'ST', 79),
        ('Gruezo', 'Average', 'CM', 76),
        ('Mena', 'Average', 'LW', 74),
        ('Plata', 'Average', 'RW', 75),
        ('Valencia', 'Average', 'ST', 75),
        ('Estrada', 'Average', 'ST', 73),
        ('Alexander Dominguez', 'Average', 'GK', 73),
        ('Willian Pacho', 'Defender', 'CB', 78),
        ('Robert Arboleda', 'Defender', 'CB', 75),
        ('Andres Micolta', 'Defender', 'LB', 72),
        ('Jose Hurtado', 'Defender', 'RB', 72),
        ('Jose Cifuentes', 'Average', 'CM', 74),
        ('Alan Franco', 'Average', 'CM', 74),
        ('Kendry Paez', 'Average', 'CM', 73),
        ('Jordy Caicedo', 'Average', 'ST', 75),
        ('Kevin Rodriguez', 'Average', 'ST', 73),
        ('Angel Mena', 'Average', 'LW', 76),
        ('John Yeboah', 'Average', 'RW', 74),
    ],
    "Egypt": [
        ('El-Shenawy', 'Average', 'GK', 78),
        ('Hegazi', 'Defender', 'RB', 76),
        ('Abdelmonem', 'Defender', 'CB', 75),
        ('Gaber', 'Defender', 'CB', 74),
        ('Fatouh', 'Defender', 'LB', 73),
        ('Elneny', 'Average', 'CM', 78),
        ('Trézéguet', 'Average', 'CM', 77),
        ('Mostafa Fathi', 'Average', 'LW', 74),
        ('Mohamed', 'Average', 'ST', 76),
        ('Salah', 'World Class', 'RW', 88),
        ('Kahraba', 'Average', 'ST', 75),
        ('Mostafa Shobeir', 'Average', 'GK', 70),
        ('Hossam Abdelmaguid', 'Defender', 'CB', 71),
        ('Yasser Ibrahim', 'Defender', 'CB', 73),
        ('Ahmed Fatouh', 'Defender', 'LB', 72),
        ('Mohamed Hany', 'Defender', 'RB', 73),
        ('Hamdi Fathi', 'Average', 'CM', 73),
        ('Marwan Attia', 'Average', 'CM', 71),
        ('Mahmoud Saber', 'Average', 'CM', 69),
        ('Mostafa Mohamed', 'Good Striker', 'ST', 76),
        ('Salah Mohsen', 'Average', 'ST', 68),
        ('Mostafa Fathi', 'Average', 'LW', 72),
        ('Osama Faisal', 'Average', 'RW', 67),
    ],
    "El Salvador": [
        ('Kevin Carabantes', 'Average', 'GK', 69),
        ('Roberto Domínguez', 'Defender', 'LB', 66),
        ('Iván Mancía', 'Defender', 'CB', 67),
        ('Eriq Zavaleta', 'Defender', 'CB', 66),
        ('Alexander Larín', 'Defender', 'RB', 65),
        ('Darwin Cerén', 'Average', 'CM', 68),
        ('Marvin Monterrosa', 'Average', 'CM', 67),
        ('Enrico Dueñas', 'Average', 'LW', 69),
        ('José Opito', 'Average', 'ST', 69),
        ('Nelson Bonilla', 'Average', 'RW', 68),
        ('Eric Rivera', 'Average', 'ST', 69),
        ('Mario Gonzalez', 'Average', 'GK', 65),
        ('Roberto Domínguez', 'Defender', 'CB', 64),
        ('Julio Sibrián', 'Defender', 'CB', 63),
        ('Diego Flores', 'Defender', 'LB', 62),
        ('Jorge Cruz', 'Defender', 'RB', 63),
        ('Darwin Cerén', 'Average', 'CM', 66),
        ('Brayan Landaverde', 'Average', 'CM', 64),
        ('Santos Ortiz', 'Average', 'CM', 63),
        ('Enrico Dueñas', 'Average', 'ST', 65),
        ('Joaquín Rivas', 'Average', 'ST', 63),
        ('Brayan Gil', 'Average', 'LW', 64),
        ('Josué Rivera', 'Average', 'RW', 62),
    ],
    "England": [
        ('Pickford', 'World Class', 'GK', 86),
        ('Shaw', 'Defender', 'LB', 82),
        ('Stones', 'Defender', 'CB', 85),
        ('Guehi', 'Defender', 'CB', 83),
        ('Alexander-Arnold', 'Defender', 'RB', 86),
        ('Rice', 'Elite Midfielder', 'CM', 87),
        ('Bellingham', 'Elite Midfielder', 'CM', 90),
        ('Rashford', 'Good Striker', 'LW', 83),
        ('Kane', 'Good Striker', 'ST', 92),
        ('Saka', 'Good Striker', 'RW', 87),
        ('Palmer', 'Good Striker', 'ST', 85),
        ('Dean Henderson', 'GK', 'GK', 80),
        ('Marc Guéhi', 'Defender', 'CB', 84),
        ('Ezri Konsa', 'Defender', 'CB', 83),
        ('Djed Spence', 'Defender', 'LB', 79),
        ('Tino Livramento', 'Defender', 'RB', 81),
        ('Elliot Anderson', 'Average', 'CM', 80),
        ('Morgan Rogers', 'Average', 'CM', 80),
        ('Adam Wharton', 'Average', 'CM', 81),
        ('Ivan Toney', 'Good Striker', 'ST', 82),
        ('Ollie Watkins', 'Good Striker', 'ST', 84),
        ('Anthony Gordon', 'Elite Midfielder', 'LW', 84),
        ('Jarrod Bowen', 'Good Striker', 'RW', 83),
    ],
    "Equatorial Guinea": [
        ('Saro', 'Average', 'GK', 66),
        ('Bikoro', 'Defender', 'RB', 64),
        ("Evan N'Dicka", 'Defender', 'CB', 70),
        ('Obiang', 'Defender', 'CB', 65),
        ('Akapo', 'Defender', 'LB', 63),
        ('Coco', 'Average', 'CM', 66),
        ('Miranda', 'Average', 'CM', 65),
        ('Emilio', 'Average', 'LW', 64),
        ('Salvador', 'Average', 'ST', 66),
        ('Pedro Obiang', 'Average', 'RW', 65),
        ('Nlavo', 'Average', 'ST', 64),
        ('Jesus Owono', 'Average', 'GK', 69),
        ('Saul Coco', 'Defender', 'CB', 72),
        ('Carlos Akapo', 'Defender', 'CB', 71),
        ('Basilio Ndong', 'Defender', 'LB', 70),
        ('Charles Ondo', 'Defender', 'RB', 68),
        ('Jannick Buyla', 'Average', 'CM', 69),
        ('Pedro Obiang', 'Average', 'CM', 73),
        ('Nestor Senra', 'Average', 'CM', 67),
        ('Emilio Nsue', 'Good Striker', 'ST', 74),
        ('Ivan Salvador', 'Average', 'ST', 70),
        ('Dorian Junior', 'Average', 'LW', 68),
        ('Rubén Belima', 'Average', 'RW', 67),
    ],
    "Eritrea": [
        ('Berhe', 'Average', 'GK', 54),
        ('Kabada', 'Defender', 'RB', 52),
        ('Fessahaye', 'Defender', 'CB', 53),
        ('Gebremedhin', 'Defender', 'CB', 52),
        ('Negassi', 'Defender', 'LB', 51),
        ('Gebremichael', 'Average', 'CM', 53),
        ('Tekle', 'Average', 'CM', 52),
        ('Debessai', 'Average', 'LW', 52),
        ('Girmai', 'Average', 'ST', 54),
        ('Solomon', 'Average', 'RW', 51),
        ('Abreha', 'Average', 'ST', 53),
        ('Johannes Gebremedhin', 'Average', 'GK', 62),
        ('Robel Habte', 'Defender', 'CB', 63),
        ('Henok Goitom', 'Defender', 'CB', 65),
        ('Yonas Girmai', 'Defender', 'LB', 61),
        ('Kibrom Temam', 'Defender', 'RB', 62),
        ('Filmon Weldegebriel', 'Average', 'CM', 62),
        ('Samuel Tesfay', 'Average', 'CM', 61),
        ('Biniam Hailu', 'Average', 'CM', 60),
        ('Daniel Teklehaymanot', 'Good Striker', 'ST', 68),
        ('Merhawi Kudus', 'Average', 'ST', 66),
        ('Meron Berhe', 'Average', 'LW', 61),
        ('Tsegay Berhe', 'Average', 'RW', 60),
    ],
    "Estonia": [
        ('Hein', 'Average', 'GK', 61),
        ('Pikk', 'Defender', 'LB', 61),
        ('Mets', 'Defender', 'CB', 63),
        ('Kuusk', 'Defender', 'CB', 61),
        ('Tünn', 'Defender', 'RB', 60),
        ('Väinaste', 'Average', 'CM', 61),
        ('Poom', 'Average', 'CM', 62),
        ('Sappinen', 'Average', 'LW', 63),
        ('Anier', 'Average', 'ST', 62),
        ('Zenjov', 'Average', 'RW', 61),
        ('Tamm', 'Average', 'ST', 60),
        ('Matvei Igonen', 'Average', 'GK', 64),
        ('Nikita Baranov', 'Defender', 'CB', 66),
        ('Joonas Tamm', 'Defender', 'CB', 67),
        ('Artjom Artjunin', 'Defender', 'LB', 65),
        ('Sergei Terehhov', 'Defender', 'RB', 64),
        ('Konstantin Vassiljev', 'Average', 'CM', 70),
        ('Mattias Käit', 'Average', 'CM', 67),
        ('Ilja Antonov', 'Average', 'CM', 66),
        ('Henri Anier', 'Average', 'ST', 68),
        ('Sergei Zenjov', 'Average', 'ST', 69),
        ('Bogdan Vaštšuk', 'Average', 'LW', 66),
        ('Karl Mööl', 'Average', 'RW', 64),
    ],
    "Eswatini": [
        ('Mamba', 'Average', 'GK', 62),
        ('Dlamini S', 'Defender', 'RB', 60),
        ('Mkhontfo', 'Defender', 'CB', 61),
        ('Matsebula', 'Defender', 'CB', 60),
        ('Nkambule', 'Defender', 'LB', 59),
        ('Gamedze', 'Average', 'CM', 61),
        ('Dlamini M', 'Average', 'CM', 60),
        ('Thwala', 'Average', 'LW', 60),
        ('Badenhorst', 'Average', 'ST', 62),
        ('Shabangu', 'Average', 'RW', 59),
        ('Hlatjwako', 'Average', 'ST', 61),
        ('Dumsani Mamba', 'Average', 'GK', 65),
        ('Civonics Mavuso', 'Defender', 'CB', 67),
        ('Sibonginkosi Gamedze', 'Defender', 'CB', 66),
        ('Lwazi Maziya', 'Defender', 'LB', 65),
        ('Thabiso Mokenela', 'Defender', 'RB', 66),
        ('Felix Badenhorst', 'Average', 'CM', 68),
        ('Njabulo Ndlovu', 'Average', 'CM', 67),
        ('Bongwa Matsebula', 'Average', 'CM', 65),
        ('Wonder Ngobe', 'Average', 'ST', 67),
        ('Sifiso Matsebula', 'Average', 'ST', 66),
        ('Thabiso Ncube', 'Average', 'LW', 65),
        ('Siyabonga Bhandula', 'Average', 'RW', 66),
    ],
    "Ethiopia": [
        ('Tassew', 'Average', 'GK', 63),
        ('Hamid', 'Defender', 'RB', 61),
        ('Yesuf', 'Defender', 'CB', 62),
        ('Baye', 'Defender', 'CB', 61),
        ('Tarekegn', 'Defender', 'LB', 60),
        ('Dagnachew', 'Average', 'CM', 62),
        ('Alemayehu', 'Average', 'CM', 61),
        ('Solomon', 'Average', 'LW', 61),
        ('Getaneh', 'Average', 'ST', 63),
        ('Abebe', 'Average', 'RW', 60),
        ('Bekele', 'Average', 'ST', 62),
        ('Abel Mamo', 'Average', 'GK', 67),
        ('Yared Bayeh', 'Defender', 'CB', 68),
        ('Dawit Fikadu', 'Defender', 'CB', 67),
        ('Mesfin Girma', 'Defender', 'LB', 66),
        ('Yonathan Kebede', 'Defender', 'RB', 67),
        ('Muktar Abdi', 'Average', 'CM', 68),
        ('Hailu Gebremariam', 'Average', 'CM', 67),
        ('Surafel Dagnachew', 'Average', 'CM', 66),
        ('Aboubakar Nasir', 'Good Striker', 'ST', 70),
        ('Getaneh Kebede', 'Average', 'ST', 69),
        ('Girma Bekele', 'Average', 'LW', 67),
        ('Dawa Urgesse', 'Average', 'RW', 66),
    ],
    "Faroe Islands": [
        ('Rónaldsson', 'Average', 'GK', 58),
        ('Davidsen', 'Defender', 'LB', 57),
        ('Færø', 'Defender', 'CB', 58),
        ('Thorsteinsson', 'Defender', 'CB', 57),
        ('Hansen', 'Defender', 'RB', 56),
        ('Bjartalíð', 'Average', 'CM', 59),
        ('Holst', 'Average', 'CM', 57),
        ('Andreasen', 'Average', 'LW', 58),
        ('Klaemintsson', 'Average', 'ST', 59),
        ('Olsen', 'Average', 'RW', 57),
        ('Johannesen', 'Average', 'ST', 56),
        ('Teitur Gestsson', 'Average', 'GK', 64),
        ('Atli Gregersen', 'Defender', 'CB', 67),
        ('Einar Tviberg', 'Defender', 'CB', 66),
        ('Gunnar Vatnhamar', 'Defender', 'LB', 65),
        ('Jóannes Bjartalíð', 'Defender', 'RB', 64),
        ('Sølvi Vatnhamar', 'Average', 'CM', 67),
        ('Hallur Hansson', 'Average', 'CM', 68),
        ('René Joensen', 'Average', 'CM', 66),
        ('Klæmint Olsen', 'Average', 'ST', 66),
        ('Árni Frederiksberg', 'Average', 'ST', 67),
        ('Hannes Agnarsson', 'Average', 'LW', 65),
        ('Samuel Chukwudi', 'Average', 'RW', 64),
    ],
    "Fiji": [
        ('Akuila Matevaga', 'Average', 'GK', 59),
        ('Laisenia Raura', 'Defender', 'LB', 56),
        ('Malakai Tiwa', 'Defender', 'CB', 57),
        ('Scott Wara', 'Defender', 'CB', 56),
        ('Filipe Baravilala', 'Defender', 'RB', 55),
        ('Asaeli Tuibula', 'Average', 'CM', 58),
        ('Tony Tuivuna', 'Average', 'CM', 57),
        ('Roy Krishna', 'Average', 'LW', 59),
        ('Maika Tui', 'Average', 'ST', 59),
        ('Dave Radrigai', 'Average', 'RW', 58),
        ('Sairusi Nalaubu', 'Average', 'ST', 59),
        ('Isikeli Sevanaia', 'Average', 'GK', 57),
        ('Gabriele Matanisiga', 'Defender', 'CB', 58),
        ('Sterling Vasconcellos', 'Defender', 'CB', 56),
        ('Kavaia Rawaqa', 'Defender', 'LB', 57),
        ('Filipe Baravilala', 'Defender', 'RB', 56),
        ('Setareki Hughes', 'Average', 'CM', 58),
        ('Patrick Joseph', 'Average', 'CM', 56),
        ('Ivan Kumar', 'Average', 'CM', 57),
        ('Roy Krishna', 'Good Striker', 'ST', 62),
        ('Sairusi Nalaubu', 'Average', 'ST', 58),
        ('Rusiate Matarerega', 'Average', 'LW', 57),
        ('Ratu Waranaivalu', 'Average', 'RW', 56),
    ],
    "Finland": [
        ('Hrádecký', 'Average', 'GK', 72),
        ('Uronen', 'Defender', 'LB', 71),
        ('Pikkujämsä', 'Defender', 'CB', 70),
        ('Ivanov', 'Defender', 'CB', 70),
        ('Toivio', 'Defender', 'RB', 71),
        ('Kamara', 'Average', 'CM', 73),
        ('Lod', 'Average', 'CM', 72),
        ('Källman', 'Average', 'LW', 70),
        ('Pukki', 'Average', 'ST', 74),
        ('Soiri', 'Average', 'RW', 69),
        ('Jensen', 'Average', 'ST', 69),
        ('Lukas Hradecky', 'GK', 'GK', 81),
        ('Richard Jensen', 'Defender', 'CB', 77),
        ('Robert Ivanov', 'Defender', 'CB', 76),
        ('Jere Uronen', 'Defender', 'LB', 79),
        ('Glen Kamara', 'Average', 'RB', 80),
        ('Robin Lod', 'Average', 'CM', 79),
        ('Jonas Kukkonen', 'Average', 'CM', 76),
        ('Rasmus Schüller', 'Average', 'CM', 78),
        ('Teemu Pukki', 'Good Striker', 'ST', 80),
        ('Joel Pohjanpalo', 'Good Striker', 'ST', 79),
        ('Olga Ahtinen', 'Average', 'LW', 77),
        ('Marcus Forss', 'Average', 'RW', 78),
    ],
    "France": [
        ('Maignan', 'World Class', 'GK', 89),
        ('Theo Hernandez', 'Defender', 'LB', 86),
        ('Saliba', 'Defender', 'CB', 88),
        ('Konaté', 'Defender', 'CB', 85),
        ('Koundé', 'Defender', 'RB', 86),
        ('Tchouaméni', 'Elite Midfielder', 'CM', 85),
        ('Camavinga', 'Elite Midfielder', 'CM', 84),
        ('Mbappé', 'Good Striker', 'LW', 94),
        ('Thuram', 'Good Striker', 'ST', 83),
        ('Dembélé', 'Good Striker', 'RW', 85),
        ('Kolo Muani', 'Good Striker', 'ST', 82),
        ('Brice Samba', 'GK', 'GK', 82),
        ('Maxence Lacroix', 'Defender', 'CB', 80),
        ('Ibrahima Konaté', 'Defender', 'CB', 84),
        ('Lucas Digne', 'Defender', 'LB', 80),
        ('Malo Gusto', 'Defender', 'RB', 82),
        ('Adrien Rabiot', 'Elite Midfielder', 'CM', 83),
        ('Manu Koné', 'Elite Midfielder', 'CM', 84),
        ('Warren Zaïre-Emery', 'Elite Midfielder', 'CM', 83),
        ('Jean-Philippe Mateta', 'Good Striker', 'ST', 82),
        ('Marcus Thuram', 'Elite Midfielder', 'ST', 85),
        ('Maghnes Akliouche', 'Average', 'LW', 78),
        ('Rayan Cherki', 'Average', 'RW', 79),
    ],
    "Gabon": [
        ('Amonome', 'Average', 'GK', 70),
        ('Méyé', 'Defender', 'RB', 68),
        ('Obissa', 'Defender', 'CB', 69),
        ('Amboulou', 'Defender', 'CB', 68),
        ('Appindangoyé', 'Defender', 'LB', 67),
        ('Mingas', 'Average', 'CM', 69),
        ('Kangou', 'Average', 'CM', 68),
        ('Moussounda', 'Average', 'LW', 68),
        ('Aubameyang', 'World Class', 'ST', 86),
        ('Allevinah', 'Average', 'RW', 69),
        ('Boupendza', 'Average', 'ST', 71),
        ('Didier Nothace', 'Average', 'GK', 69),
        ('Bruno Ecuele Manga', 'Defender', 'CB', 74),
        ('Aaron Appindangoye', 'Defender', 'CB', 73),
        ('Joseph Ochoula', 'Defender', 'LB', 68),
        ('Louis Autchanga', 'Defender', 'RB', 69),
        ('Urie Mboula', 'Average', 'CM', 70),
        ('Djibril Cissé Ndeunyema', 'Average', 'CM', 69),
        ('Shavy Babicka', 'Average', 'CM', 71),
        ('Aaron Boupendza', 'Good Striker', 'ST', 76),
        ('Lévy Madinda', 'Average', 'ST', 70),
        ('Allen Bouobza', 'Average', 'LW', 68),
        ('Jérémie Oubapina', 'Average', 'RW', 67),
    ],
    "Gambia": [
        ('Jarjou', 'Average', 'GK', 67),
        ('Tambou', 'Defender', 'RB', 65),
        ('Jatta', 'Defender', 'CB', 66),
        ('Mendy', 'Defender', 'CB', 65),
        ('Ceesay', 'Defender', 'LB', 64),
        ('Darboe', 'Average', 'CM', 67),
        ('Bob', 'Average', 'CM', 66),
        ('Barrow', 'Average', 'LW', 67),
        ('Colley', 'Average', 'ST', 66),
        ('Sowe', 'Average', 'RW', 65),
        ('Jammeh', 'Average', 'ST', 66),
        ('Omar Gaye', 'Average', 'GK', 68),
        ('Ebrima Colley', 'Defender', 'CB', 70),
        ('Bakary Jatta', 'Defender', 'CB', 69),
        ('Bubacarr Sanneh', 'Defender', 'LB', 71),
        ('Muhammed Badamasi', 'Defender', 'RB', 68),
        ('Dawda Ngum', 'Average', 'CM', 71),
        ('Sulayman Marreh', 'Average', 'CM', 72),
        ('Ebou Adams', 'Average', 'CM', 70),
        ('Assan Ceesay', 'Good Striker', 'ST', 74),
        ('Musaa Barrow', 'Average', 'ST', 71),
        ('Yankuba Minteh', 'Good Striker', 'LW', 73),
        ('Ablie Jallow', 'Average', 'RW', 72),
    ],
    "Georgia": [
        ('Mamardashvili', 'Average', 'GK', 74),
        ('Kakabadze', 'Defender', 'LB', 70),
        ('Kashia', 'Defender', 'CB', 72),
        ('Dvali', 'Defender', 'CB', 70),
        ('Kvirkvelia', 'Defender', 'RB', 69),
        ('Kvaradze', 'Average', 'CM', 70),
        ('Aburjania', 'Average', 'CM', 68),
        ('Kvaratskhelia', 'Good Striker', 'LW', 80),
        ('Mikautadze', 'Average', 'ST', 73),
        ('Chakvetadze', 'Average', 'RW', 71),
        ('Lobzhanidze', 'Average', 'ST', 69),
        ('Luka Gugeshashvili', 'Average', 'GK', 66),
        ('Guram Kashia', 'Defender', 'CB', 71),
        ('Lasha Dvali', 'Defender', 'CB', 70),
        ('Otar Kakabadze', 'Defender', 'LB', 70),
        ('Giorgi Gocholeishvili', 'Defender', 'RB', 68),
        ('Nika Kvekveskiri', 'Average', 'CM', 69),
        ('Jaba Kankava', 'Average', 'CM', 70),
        ('Levan Shengelia', 'Average', 'CM', 67),
        ('Georges Mikautadze', 'Average', 'ST', 74),
        ('Budu Zivzivadze', 'Average', 'ST', 68),
        ('Zuriko Davitashvili', 'Average', 'LW', 71),
        ('Levan Mchedlidze', 'Average', 'RW', 66),
    ],
    "Germany": [
        ('ter Stegen', 'World Class', 'GK', 86),
        ('Raum', 'Defender', 'LB', 79),
        ('Rüdiger', 'Defender', 'CB', 85),
        ('Tah', 'Defender', 'CB', 83),
        ('Kimmich', 'Defender', 'RB', 87),
        ('Gündogan', 'Elite Midfielder', 'CM', 85),
        ('Musiala', 'Elite Midfielder', 'CM', 88),
        ('Sané', 'Good Striker', 'LW', 83),
        ('Havertz', 'Good Striker', 'ST', 84),
        ('Wirtz', 'Good Striker', 'RW', 87),
        ('Füllkrug', 'Good Striker', 'ST', 82),
        ('Oliver Baumann', 'GK', 'GK', 82),
        ('Jonathan Tah', 'Defender', 'CB', 84),
        ('Waldemar Anton', 'Defender', 'CB', 83),
        ('Robin Koch', 'Defender', 'LB', 79),
        ('David Raum', 'Defender', 'RB', 82),
        ('Aleksandar Pavlović', 'Average', 'CM', 81),
        ('Pascal Groß', 'Average', 'CM', 82),
        ('Leon Goretzka', 'Elite Midfielder', 'CM', 84),
        ('Niclas Füllkrug', 'Good Striker', 'ST', 83),
        ('Deniz Undav', 'Good Striker', 'ST', 80),
        ('Serge Gnabry', 'Elite Midfielder', 'LW', 84),
        ('Karim Adeyemi', 'Elite Midfielder', 'RW', 84),
    ],
    "Ghana": [
        ('Ati-Zigi', 'Average', 'GK', 76),
        ('Seidu', 'Defender', 'RB', 75),
        ('Salisu', 'Defender', 'CB', 77),
        ('Djiku', 'Defender', 'CB', 76),
        ('Baba', 'Defender', 'LB', 74),
        ('Partey', 'Elite Midfielder', 'CM', 80),
        ('Kudus', 'Elite Midfielder', 'CM', 80),
        ('Sulemana', 'Average', 'LW', 77),
        ('Inaki Williams', 'Good Striker', 'ST', 76),
        ('Jankto', 'Average', 'RW', 74),
        ('Ayew', 'Good Striker', 'ST', 78),
        ('Jojo Wollacott', 'Average', 'GK', 71),
        ('Abdul Mumin', 'Defender', 'CB', 73),
        ('Jerome Opoku', 'Defender', 'CB', 72),
        ('Gideon Mensah', 'Defender', 'LB', 71),
        ('Tariq Lamptey', 'Defender', 'RB', 74),
        ('Abu Francis', 'Average', 'CM', 72),
        ('Elisha Owusu', 'Average', 'CM', 73),
        ('Ibrahim Sulemana', 'Average', 'CM', 71),
        ('Jordan Ayew', 'Good Striker', 'ST', 75),
        ('Ernest Nuamah', 'Average', 'LW', 72),
        ('Fatawu Issahaku', 'Average', 'RW', 73),
    ],
    "Gibraltar": [
        ('Banda', 'Average', 'GK', 52),
        ('Sergeant', 'Defender', 'LB', 51),
        ('Chipolina', 'Defender', 'CB', 53),
        ('Mouelhi', 'Defender', 'CB', 52),
        ('Valarino', 'Defender', 'RB', 51),
        ('Ronco', 'Average', 'CM', 52),
        ('Annesley', 'Average', 'CM', 51),
        ('J. Chipolina', 'Average', 'LW', 52),
        ('De Haro', 'Average', 'ST', 53),
        ('Goldwin', 'Average', 'RW', 51),
        ('Pons', 'Average', 'ST', 50),
        ('Jay Coleing', 'Average', 'GK', 58),
        ('Roy Chipolina', 'Defender', 'CB', 62),
        ('Joseph Chipolina', 'Defender', 'CB', 61),
        ('Scott Wiseman', 'Defender', 'LB', 63),
        ('Lyndon Fernandes', 'Defender', 'RB', 59),
        ('Aymen Mouelhi', 'Average', 'CM', 60),
        ('Adam Pastor', 'Average', 'CM', 59),
        ('Graeme Torrilla', 'Average', 'CM', 58),
        ('Lee Casciaro', 'Average', 'ST', 62),
        ('Kyle Goldwin', 'Average', 'ST', 60),
        ('Tjay De Barr', 'Average', 'LW', 57),
        ('Ethan Britto', 'Average', 'RW', 56),
    ],
    "Greece": [
        ('Vlachodimos', 'Average', 'GK', 74),
        ('Tsimikas', 'Defender', 'LB', 75),
        ('Mavropanos', 'Defender', 'CB', 74),
        ('Retsos', 'Defender', 'CB', 73),
        ('Kyriakopoulos', 'Defender', 'RB', 72),
        ('Bouchalakis', 'Average', 'CM', 73),
        ('Mantalos', 'Average', 'CM', 72),
        ('Masouras', 'Average', 'LW', 73),
        ('Pavlidis', 'Average', 'ST', 74),
        ('Bakasetas', 'Average', 'RW', 74),
        ('Giakoumakis', 'Average', 'ST', 74),
        ('Stefanos Kapino', 'Average', 'GK', 70),
        ('Sokratis Papastathopoulos', 'Defender', 'CB', 76),
        ('Konstantinos Mavropanos', 'Defender', 'CB', 74),
        ('Dimitris Giannoulis', 'Defender', 'LB', 73),
        ('George Baldock', 'Defender', 'RB', 74),
        ('Andreas Bouchalakis', 'Average', 'CM', 72),
        ('Dimitris Kourbelis', 'Average', 'CM', 70),
        ('Manolis Siopis', 'Average', 'CM', 71),
        ('Anastasios Douvikas', 'Average', 'ST', 72),
        ('Giorgos Masouras', 'Average', 'ST', 71),
        ('Konstantinos Fortounis', 'Average', 'LW', 74),
        ('Tasos Bakasetas', 'Average', 'RW', 73),
    ],
    "Grenada": [
        ('Jason Belfon', 'Average', 'GK', 62),
        ('Ollie Clarence', 'Defender', 'LB', 59),
        ('Oscar Lewis', 'Defender', 'CB', 60),
        ('Ridel Stanislaus', 'Defender', 'CB', 59),
        ('Saydrel Lewis', 'Defender', 'RB', 58),
        ('Kai Murray', 'Average', 'CM', 61),
        ('Lemone Francis', 'Average', 'CM', 60),
        ('Romar Frank', 'Average', 'LW', 62),
        ('Reggie John-Baptiste', 'Average', 'ST', 62),
        ('Josh Charles', 'Average', 'RW', 61),
        ('Kwazim Theodore', 'Average', 'ST', 62),
        ('Beron Samuel', 'Average', 'GK', 60),
        ('Anthony Modeste', 'Defender', 'CB', 61),
        ('Rheuben Mitchell', 'Defender', 'CB', 60),
        ('Kwayne Charles', 'Defender', 'LB', 59),
        ('Ollie Thomas', 'Defender', 'RB', 58),
        ('Reginald Johnson', 'Average', 'CM', 60),
        ('Saydrel Lewis', 'Average', 'CM', 61),
        ('Benjamin Ettienne', 'Average', 'CM', 59),
        ('Steffon Abraham', 'Average', 'ST', 62),
        ('Myles Hippolyte', 'Average', 'ST', 64),
        ('Shavon John-Brown', 'Average', 'LW', 61),
        ('Deon McQueen', 'Average', 'RW', 59),
    ],
    "Guam": [
        ('Alexander Stough', 'Average', 'GK', 55),
        ('Isaiah Lagutang', 'Defender', 'LB', 52),
        ('Marcus Lopez', 'Defender', 'CB', 53),
        ('Evan Concepcion', 'Defender', 'CB', 52),
        ('Nathan Sablan', 'Defender', 'RB', 51),
        ('Jason Cunliffe', 'Average', 'CM', 54),
        ('Ethan Sablan', 'Average', 'CM', 53),
        ('Aarón Madriaga', 'Average', 'LW', 55),
        ('Jonathan Wan', 'Average', 'ST', 55),
        ('Shane Malonzo', 'Average', 'RW', 54),
        ('Spencer Shinyama', 'Average', 'ST', 55),
        ('Sean Evans', 'Average', 'GK', 61),
        ('Marcus Lopez', 'Defender', 'CB', 61),
        ('Evan Concepcion', 'Defender', 'CB', 60),
        ('Nathan Sablan', 'Defender', 'LB', 60),
        ('Aaron Wilkinson', 'Defender', 'RB', 61),
        ('Jason Cunliffe', 'Average', 'CM', 63),
        ('Isaiah Lagguana', 'Average', 'CM', 61),
        ('Mateo Sablan', 'Average', 'CM', 60),
        ('Shane Malloy', 'Good Striker', 'ST', 62),
        ('Jonahan Romero', 'Good Striker', 'ST', 64),
        ('Dylan Naputi', 'Average', 'LW', 61),
        ('Travis Nicklaw', 'Average', 'RW', 62),
    ],
    "Guatemala": [
        ('Nicholas Hagen', 'Average', 'GK', 62),
        ('José Pinto', 'Defender', 'LB', 59),
        ('Nicolás Samayoa', 'Defender', 'CB', 60),
        ('Erik Moreira', 'Defender', 'CB', 59),
        ('Santiago Gómez', 'Defender', 'RB', 58),
        ('Rodolfo Galande', 'Average', 'CM', 61),
        ('Marvin Ceballos', 'Average', 'CM', 60),
        ('Jairo Monzón', 'Average', 'LW', 62),
        ('Rubio Rubín', 'Average', 'ST', 62),
        ('Cris Martínez', 'Average', 'RW', 61),
        ('Carlos Aguilar', 'Average', 'ST', 62),
        ('Nicholas Hagen', 'Average', 'GK', 68),
        ('José Ardon', 'Defender', 'CB', 65),
        ('Nicolas Samayoa', 'Defender', 'CB', 64),
        ('Santiago Pino', 'Defender', 'LB', 63),
        ('Dustin Coreas', 'Defender', 'RB', 64),
        ('Rodrigo Saravia', 'Average', 'CM', 66),
        ('José Rosales', 'Average', 'CM', 65),
        ('Alejandro Galindo', 'Average', 'CM', 64),
        ('Darwin Lom', 'Good Striker', 'ST', 67),
        ('Óscar Santis', 'Average', 'ST', 65),
        ('Marvin Ceballos', 'Average', 'LW', 63),
        ('Rubio Rubín', 'Average', 'RW', 66),
    ],
    "Guinea": [
        ('Kone', 'Average', 'GK', 73),
        ('Sylla', 'Defender', 'RB', 72),
        ('Conte', 'Defender', 'CB', 73),
        ('Dramé', 'Defender', 'CB', 71),
        ('Wagué', 'Defender', 'LB', 72),
        ('Diawara', 'Average', 'CM', 74),
        ('Keita', 'Average', 'CM', 73),
        ('Camara S', 'Average', 'LW', 72),
        ('Cissé', 'Average', 'ST', 73),
        ('Bayo', 'Good Striker', 'RW', 75),
        ('Guilavogui', 'Average', 'ST', 71),
        ('Soumaila Sylla', 'Average', 'GK', 70),
        ('Mouctar Diakhaby', 'Defender', 'CB', 75),
        ('Ibrahim Diakité', 'Defender', 'CB', 72),
        ('Antoine Conte', 'Defender', 'LB', 73),
        ('Issiaga Sylla', 'Defender', 'RB', 74),
        ('Abdoulaye Toure', 'Average', 'CM', 73),
        ('Ilaix Moriba', 'Average', 'CM', 72),
        ('Mohamed Mady Camara', 'Average', 'CM', 74),
        ('Mohamed Bayo', 'Good Striker', 'ST', 75),
        ('Aliou Balde', 'Average', 'ST', 71),
        ('Yadaly Diaby', 'Average', 'LW', 70),
        ('Kandet Diawara', 'Average', 'RW', 69),
    ],
    "Guinea-Bissau": [
        ('Mendes', 'Average', 'GK', 61),
        ('Cassamá', 'Defender', 'RB', 59),
        ('Djaló', 'Defender', 'CB', 60),
        ('Sangaté', 'Defender', 'CB', 59),
        ('Nogueira', 'Defender', 'LB', 58),
        ('Pires', 'Average', 'CM', 60),
        ('Semedo', 'Average', 'CM', 59),
        ('Jorginho', 'Average', 'LW', 59),
        ('Embalo', 'Average', 'ST', 61),
        ('Balde', 'Average', 'RW', 58),
        ('Nanú', 'Average', 'ST', 60),
        ('Moussa Camara', 'Average', 'GK', 67),
        ('Sori Mané', 'Defender', 'CB', 69),
        ('Nanu', 'Defender', 'CB', 71),
        ('Mamadu Cande', 'Defender', 'LB', 68),
        ('Jefferson Encada', 'Defender', 'RB', 67),
        ('Alfa Semedo', 'Average', 'CM', 71),
        ('Bura Nogueira', 'Average', 'CM', 70),
        ('Samba Balde', 'Average', 'CM', 68),
        ('Piqueti', 'Good Striker', 'ST', 72),
        ('Oumar Sissoko', 'Average', 'ST', 68),
        ('Jorginho', 'Average', 'LW', 70),
        ('Djibril Djalo', 'Average', 'RW', 67),
    ],
    "Guyana": [
        ('Akini Frederick', 'Average', 'GK', 67),
        ('Kevin Layne', 'Defender', 'LB', 64),
        ('Marcus Forss', 'Defender', 'CB', 65),
        ('John Roger Daniels', 'Defender', 'CB', 64),
        ('Cory Burfield', 'Defender', 'RB', 63),
        ('Trayon Bobb', 'Average', 'CM', 66),
        ('Walter Moore', 'Average', 'CM', 65),
        ('Emery Welshman', 'Average', 'LW', 67),
        ('Keanu Marsh-Brown', 'Average', 'ST', 67),
        ('Omari Glasgow', 'Average', 'RW', 66),
        ('Neil Danns', 'Average', 'ST', 67),
        ('Akel Clarke', 'Average', 'GK', 62),
        ('Kevin Layne', 'Defender', 'CB', 61),
        ('John Rogers', 'Defender', 'CB', 60),
        ('Samuel Cox', 'Defender', 'LB', 59),
        ('Mauricio Norton', 'Defender', 'RB', 60),
        ('Nathaniel Ward', 'Average', 'CM', 61),
        ('Stephen Duke-McKenna', 'Average', 'CM', 63),
        ('Daniel Wilson', 'Average', 'CM', 60),
        ('Emory Welshman', 'Good Striker', 'ST', 65),
        ('Kellon Flowers', 'Average', 'ST', 61),
        ('Pela', 'Average', 'LW', 60),
        ('Osa Guesser', 'Average', 'RW', 59),
    ],
    "Haiti": [
        ('Josué Duverger', 'Average', 'GK', 60),
        ('Djimy Alexis', 'Defender', 'LB', 57),
        ('Steevens Joseph', 'Defender', 'CB', 58),
        ('Carlens Arcus', 'Defender', 'CB', 57),
        ('Randy Pierre', 'Defender', 'RB', 56),
        ('Zé Tech', 'Average', 'CM', 59),
        ('Danley Jean Jacques', 'Average', 'CM', 58),
        ('Duckens Nazon', 'Average', 'LW', 60),
        ('Frantzly Robert', 'Average', 'ST', 60),
        ('Steevens Saba', 'Average', 'RW', 59),
        ('Jonel Désiré', 'Average', 'ST', 60),
        ('Josué Duverger', 'Average', 'GK', 64),
        ('Steevens Joseph', 'Defender', 'CB', 65),
        ('Duke Lacroix', 'Defender', 'CB', 63),
        ('Alex Christian', 'Defender', 'LB', 62),
        ('Jude Bonamy', 'Defender', 'RB', 61),
        ('Dany Jean', 'Average', 'CM', 64),
        ('Derrick Etienne', 'Average', 'CM', 66),
        ('Lootimir Joseph', 'Average', 'CM', 62),
        ('Frantzly Robert', 'Average', 'ST', 65),
        ('Duckens Nazon', 'Good Striker', 'ST', 68),
        ('Carnejy Antoine', 'Average', 'LW', 64),
        ('Steevens Sainvilus', 'Average', 'RW', 61),
    ],
    "Honduras": [
        ('Luis López', 'Average', 'GK', 73),
        ('Maynor Figueroa', 'Defender', 'LB', 70),
        ('Henry Figueroa', 'Defender', 'CB', 71),
        ('Johnny Palacios', 'Defender', 'CB', 70),
        ('Juan Pablo Montes', 'Defender', 'RB', 69),
        ('Dexter Moncada', 'Average', 'CM', 72),
        ('Alfredo Mejía', 'Average', 'CM', 71),
        ('Anthony Lozano', 'Average', 'LW', 73),
        ('Romell Quioto', 'Average', 'ST', 72),
        ('Roger Rojas', 'Average', 'RW', 71),
        ('Rubilio Castillo', 'Average', 'ST', 73),
        ('Edrick Menjívar', 'Average', 'GK', 67),
        ('Denil Maldonado', 'Defender', 'CB', 68),
        ('Cristopher Melendez', 'Defender', 'CB', 66),
        ('Joseph Rosales', 'Defender', 'LB', 67),
        ('Luis Santamaria', 'Defender', 'RB', 65),
        ('Kervin Arriaga', 'Average', 'CM', 69),
        ('Jose Pinto', 'Average', 'CM', 67),
        ('Luis Vega', 'Average', 'CM', 66),
        ('Alberth Elis', 'Good Striker', 'ST', 73),
        ('Rigoberto Rivas', 'Average', 'ST', 68),
        ('Jerry Bengtson', 'Good Striker', 'ST', 70),
        ('Romell Quioto', 'Average', 'LW', 69),
    ],
    "Hong Kong": [
        ('Yip Hung Fai', 'Average', 'GK', 60),
        ('Cheng Siu Kwan', 'Defender', 'LB', 57),
        ('Helio Sousa', 'Defender', 'CB', 59),
        ('Liu Chun Fai', 'Defender', 'CB', 58),
        ('Chin Lok', 'Defender', 'RB', 56),
        ('Xu Deshuai', 'Average', 'CM', 59),
        ('Liang Zicheng', 'Average', 'CM', 58),
        ('Sham Kwok Keung', 'Average', 'LW', 60),
        ('Dejan Damjanovic', 'Average', 'ST', 60),
        ('Wong Wai', 'Average', 'RW', 59),
        ('Godfred Karikari', 'Average', 'ST', 60),
        ('Yapp Hung Fai', 'Average', 'GK', 67),
        ('Helio', 'Defender', 'CB', 68),
        ('Dani Cancela', 'Defender', 'CB', 69),
        ('Fernando Recio', 'Defender', 'LB', 68),
        ('Li Ngai Hoi', 'Defender', 'RB', 67),
        ('Sham Kwok Keung', 'Average', 'CM', 68),
        ('Huang Yang', 'Average', 'CM', 69),
        ('Xu Deshuai', 'Average', 'CM', 70),
        ('Diego Forlan', 'Good Striker', 'ST', 72),
        ('Dejan Damjanovic', 'Good Striker', 'ST', 73),
        ('Chan Siu Ki', 'Average', 'LW', 69),
        ('Lee Wai Lim', 'Average', 'RW', 68),
    ],
    "Hungary": [
        ('Gulácsi', 'Average', 'GK', 75),
        ('Zs. Nagy', 'Defender', 'LB', 73),
        ('Orbán', 'Defender', 'CB', 77),
        ('Szalai', 'Defender', 'CB', 74),
        ('Lang', 'Defender', 'RB', 73),
        ('Á. Nagy', 'Average', 'CM', 74),
        ('Schäfer', 'Average', 'CM', 76),
        ('Sallai', 'Average', 'LW', 77),
        ('Szoboszlai', 'Average', 'ST', 78),
        ('Gazdag', 'Average', 'RW', 75),
        ('Varga', 'Average', 'ST', 74),
        ('Péter Szappanos', 'GK', 'GK', 78),
        ('Willi Orbán', 'Defender', 'CB', 80),
        ('Attila Szalai', 'Defender', 'CB', 81),
        ('Zsolt Nagy', 'Average', 'LB', 77),
        ('Loic Négo', 'Average', 'RB', 78),
        ('Roland Sallai', 'Good Striker', 'CM', 80),
        ('László Bénes', 'Average', 'CM', 79),
        ('Dániel Gazdag', 'Average', 'CM', 80),
        ('Barnabás Varga', 'Good Striker', 'ST', 80),
        ('Martin Ádám', 'Average', 'ST', 78),
        ('Dominik Szoboszlai', 'Elite Midfielder', 'LW', 86),
        ('Sallói Dániel', 'Average', 'RW', 79),
    ],
    "Iceland": [
        ('Rúnarsson', 'Average', 'GK', 72),
        ('Sigurðsson', 'Defender', 'LB', 72),
        ('Árnason', 'Defender', 'CB', 74),
        ('Egilsson', 'Defender', 'CB', 73),
        ('Kristinsson', 'Defender', 'RB', 71),
        ('Bjarnason', 'Average', 'CM', 74),
        ('Sigurjónsson', 'Average', 'CM', 72),
        ('Guðmundsson', 'Average', 'LW', 77),
        ('Finnbogason', 'Average', 'ST', 74),
        ('Þorsteinsson', 'Average', 'RW', 72),
        ('Guðjohnsen', 'Average', 'ST', 76),
        ('Rúnar Alex Rúnarsson', 'GK', 'GK', 76),
        ('Sverrir Ingi Ingason', 'Defender', 'CB', 79),
        ('Kari Arnason', 'Defender', 'CB', 78),
        ('Hörður Magnússon', 'Average', 'LB', 76),
        ('Birkir Már Sævarsson', 'Average', 'RB', 76),
        ('Aron Einar Gunnarsson', 'Average', 'CM', 77),
        ('Gylfi Sigurðsson', 'Average', 'CM', 79),
        ('Jón Dagur Þorsteinsson', 'Average', 'CM', 78),
        ('Albert Guðmundsson', 'Good Striker', 'ST', 81),
        ('Björn Sigurðarson', 'Average', 'ST', 77),
        ('Jón Böðvarsson', 'Average', 'LW', 77),
        ('Alfreð Finnbogason', 'Good Striker', 'RW', 79),
    ],
    "India": [
        ('Gurpreet Singh Sandhu', 'Average', 'GK', 67),
        ('Subhasish Bose', 'Defender', 'LB', 64),
        ('Sandesh Jhingan', 'Defender', 'CB', 66),
        ('Anwar Ali', 'Defender', 'CB', 65),
        ('Rahul Bheke', 'Defender', 'RB', 63),
        ('Anirudh Thapa', 'Average', 'CM', 66),
        ('Glan Martins', 'Average', 'CM', 65),
        ('Udanta Singh', 'Average', 'LW', 67),
        ('Sunil Chhetri', 'Average', 'ST', 67),
        ('Manvir Singh', 'Average', 'RW', 66),
        ('Brandon Fernandes', 'Average', 'ST', 67),
        ('Amrinder Singh', 'Average', 'GK', 68),
        ('Rahul Bheke', 'Defender', 'CB', 69),
        ('Anwar Ali', 'Defender', 'CB', 70),
        ('Subhasish Bose', 'Defender', 'LB', 69),
        ('Nikhil Poojary', 'Defender', 'RB', 68),
        ('Lalengmawia', 'Average', 'CM', 70),
        ('Suresh Wangjam', 'Average', 'CM', 68),
        ('Brandon Fernandes', 'Average', 'CM', 71),
        ('Manvir Singh', 'Good Striker', 'ST', 71),
        ('Vikram Partap Singh', 'Good Striker', 'ST', 70),
        ('Liston Colaco', 'Average', 'LW', 72),
        ('Lallianzuala Chhangte', 'Average', 'RW', 73),
    ],
    "Indonesia": [
        ('Nadeo Argawinata', 'Average', 'GK', 66),
        ('Pratama Arhan', 'Defender', 'LB', 63),
        ('Jordi Amat', 'Defender', 'CB', 65),
        ('Rizky Ridho', 'Defender', 'CB', 64),
        ('Asnawi Mangkualam', 'Defender', 'RB', 62),
        ('Marc Klok', 'Average', 'CM', 66),
        ('Evan Dimas', 'Average', 'CM', 65),
        ('Witan Sulaeman', 'Average', 'LW', 66),
        ('Dimas Drajad', 'Average', 'ST', 66),
        ('Saddil Ramdani', 'Average', 'RW', 65),
        ('Muhammad Rafli', 'Average', 'ST', 66),
        ('Muhammad Ridho', 'Average', 'GK', 69),
        ('Rizky Ridho', 'Defender', 'CB', 71),
        ('Elkan Baggott', 'Defender', 'CB', 70),
        ('Pratama Arhan', 'Defender', 'LB', 71),
        ('Asnawi Mangkualam', 'Defender', 'RB', 70),
        ('Marc Klok', 'Average', 'CM', 72),
        ('Syahrian Abimanyu', 'Average', 'CM', 69),
        ('Ivar Jenner', 'Average', 'CM', 71),
        ('Rafael Struick', 'Good Striker', 'ST', 73),
        ('Dimas Drajad', 'Good Striker', 'ST', 70),
        ('Egy Maulana', 'Average', 'LW', 71),
        ('Witan Sulaeman', 'Average', 'RW', 72),
    ],
    "Iran": [
        ('Alireza Beiranvand', 'Average', 'GK', 79),
        ('Milad Mohammadi', 'Defender', 'LB', 73),
        ('Morteza Pouraliganji', 'Defender', 'CB', 75),
        ('Shojae Khalilzadeh', 'Defender', 'CB', 74),
        ('Saman Ghoddos', 'Defender', 'RB', 72),
        ('Saeid Ezatolahi', 'Average', 'CM', 76),
        ('Ahmad Nourollahi', 'Average', 'CM', 74),
        ('Alireza Jahanbakhsh', 'Average', 'LW', 77),
        ('Karim Ansarifard', 'Average', 'ST', 78),
        ('Sardar Azmoun', 'Average', 'RW', 80),
        ('Mehdi Taremi', 'Average', 'ST', 80),
        ('Payam Niazmand', 'Average', 'GK', 72),
        ('Ali Nemati', 'Defender', 'CB', 70),
        ('Aref Aghasi', 'Defender', 'CB', 71),
        ('Milad Mohammadi', 'Defender', 'LB', 73),
        ('Saleh Hardani', 'Defender', 'RB', 72),
        ('Omid Noorafkan', 'Average', 'CM', 73),
        ('Mohammad Karimi', 'Average', 'CM', 72),
        ('Rouzbeh Cheshmi', 'Average', 'CM', 74),
        ('Mehdi Hashemnejad', 'Good Striker', 'ST', 70),
        ('Shahriar Moghanlou', 'Good Striker', 'ST', 73),
        ('Amirhossein Hosseinzadeh', 'Average', 'LW', 72),
        ('Ali Gholizadeh', 'Average', 'RW', 74),
    ],
    "Iraq": [
        ('Jalal Hassan', 'Average', 'GK', 72),
        ('Dhulfiqar Youssef', 'Defender', 'LB', 70),
        ('Ali Faez', 'Defender', 'CB', 71),
        ('Ahmed Ibrahim', 'Defender', 'CB', 70),
        ('Alaa Ali Mhawi', 'Defender', 'RB', 69),
        ('Amjad Attwan', 'Average', 'CM', 71),
        ('Safaa Hadi', 'Average', 'CM', 70),
        ('Ahmed Yasin', 'Average', 'LW', 72),
        ('Mohammed Qasim', 'Average', 'ST', 71),
        ('Ali Al-Hamadi', 'Average', 'RW', 70),
        ('Aymen Hussein', 'Average', 'ST', 72),
        ('Fahad Talib', 'Average', 'GK', 71),
        ('Zaid Tahseen', 'Defender', 'CB', 72),
        ('Manaf Younis', 'Defender', 'CB', 71),
        ('Merchas Doski', 'Defender', 'LB', 73),
        ('Mustafa Saadoon', 'Defender', 'RB', 70),
        ('Amir Al-Ammari', 'Average', 'CM', 74),
        ('Amjad Attwan', 'Average', 'CM', 73),
        ('Lucas Shlimon', 'Average', 'CM', 70),
        ('Mohanad Ali', 'Good Striker', 'ST', 76),
        ('Ali Yousif', 'Good Striker', 'ST', 71),
        ('Marko Farji', 'Average', 'LW', 72),
        ('Peter Gwargis', 'Average', 'RW', 71),
    ],
    "Ireland": [
        ('Kelleher', 'Average', 'GK', 74),
        ('Manning', 'Defender', 'LB', 72),
        ('Collins', 'Defender', 'CB', 76),
        ("O'Shea", 'Defender', 'CB', 73),
        ('Coleman', 'Defender', 'RB', 75),
        ('Cullen', 'Average', 'CM', 73),
        ('Molumby', 'Average', 'CM', 73),
        ('Ogbene', 'Average', 'LW', 73),
        ('Ferguson', 'Average', 'ST', 77),
        ('Brady', 'Average', 'RW', 72),
        ('Parrott', 'Average', 'ST', 73),
        ('Mark Travers', 'GK', 'GK', 79),
        ('Nathan Collins', 'Defender', 'CB', 81),
        ("Dara O'Shea", 'Defender', 'CB', 80),
        ('Ryan Manning', 'Defender', 'LB', 78),
        ('Seamus Coleman', 'Defender', 'RB', 80),
        ('Jayson Molumby', 'Average', 'CM', 78),
        ('Josh Cullen', 'Average', 'CM', 78),
        ('Jack Taylor', 'Average', 'CM', 78),
        ('Evan Ferguson', 'Good Striker', 'ST', 81),
        ('Adam Idah', 'Good Striker', 'ST', 80),
        ('Mikey Johnston', 'Average', 'LW', 78),
        ('Chiedozie Ogbene', 'Good Striker', 'RW', 80),
    ],
    "Israel": [
        ('Glazer', 'Average', 'GK', 71),
        ('Tzedek', 'Defender', 'LB', 70),
        ('Bitton', 'Defender', 'CB', 73),
        ('Turgeman', 'Defender', 'CB', 71),
        ('Dasa', 'Defender', 'RB', 70),
        ('Peretz', 'Average', 'CM', 71),
        ('Gloukh', 'Average', 'CM', 72),
        ('Solomon', 'Average', 'LW', 73),
        ('Dabbur', 'Average', 'ST', 72),
        ('Cohen', 'Average', 'RW', 70),
        ('Weissman', 'Average', 'ST', 71),
        ('Omri Glazer', 'Average', 'GK', 69),
        ('Idan Nachmias', 'Defender', 'CB', 68),
        ('Stav Lemkin', 'Defender', 'CB', 67),
        ('Roy Revivo', 'Defender', 'LB', 69),
        ('Guy Mizrahi', 'Defender', 'RB', 67),
        ('Gabi Kanichowsky', 'Average', 'CM', 72),
        ('Eliel Peretz', 'Average', 'CM', 69),
        ('Neta Lavi', 'Average', 'CM', 68),
        ('Tai Baribo', 'Average', 'ST', 71),
        ('Dor Turgeman', 'Average', 'ST', 67),
        ('Manor Solomon', 'Average', 'LW', 75),
        ('Stav Turiel', 'Average', 'RW', 66),
    ],
    "Italy": [
        ('Donnarumma', 'World Class', 'GK', 87),
        ('Dimarco', 'Defender', 'LB', 84),
        ('Bastoni', 'Defender', 'CB', 86),
        ('Buongiorno', 'Defender', 'CB', 82),
        ('Di Lorenzo', 'Defender', 'RB', 83),
        ('Barella', 'Elite Midfielder', 'CM', 86),
        ('Tonali', 'Elite Midfielder', 'CM', 83),
        ('Zaccagni', 'Good Striker', 'LW', 82),
        ('Retegui', 'Average', 'ST', 81),
        ('Chiesa', 'Good Striker', 'RW', 84),
        ('Raspadori', 'Average', 'ST', 80),
        ('Marco Carnesecchi', 'GK', 'GK', 83),
        ('Gianluca Mancini', 'Defender', 'CB', 82),
        ('Federico Gatti', 'Defender', 'CB', 83),
        ('Federico Dimarco', 'Defender', 'LB', 85),
        ('Andrea Cambiaso', 'Defender', 'RB', 83),
        ('Nicolò Barella', 'Elite Midfielder', 'CM', 87),
        ('Sandro Tonali', 'Elite Midfielder', 'CM', 85),
        ('Davide Frattesi', 'Good Striker', 'CM', 82),
        ('Mateo Retegui', 'Good Striker', 'ST', 83),
        ('Moise Kean', 'Good Striker', 'ST', 82),
        ('Federico Chiesa', 'Elite Midfielder', 'LW', 84),
        ('Matteo Politano', 'Good Striker', 'RW', 82),
    ],
    "Ivory Coast": [
        ('Fofana', 'Average', 'GK', 75),
        ('Aurier', 'Defender', 'RB', 76),
        ('Bailly', 'Defender', 'CB', 76),
        ('Koné', 'Defender', 'CB', 74),
        ('Kossounou', 'Defender', 'LB', 76),
        ('Sangaré', 'Elite Midfielder', 'CM', 78),
        ('Fofana Y', 'Average', 'CM', 76),
        ('Gradel', 'Average', 'LW', 76),
        ('Hallér', 'Good Striker', 'ST', 78),
        ('Pepé', 'Good Striker', 'RW', 77),
        ('Boga', 'Average', 'ST', 75),
        ('Alban Lafont', 'Average', 'GK', 73),
        ('Emmanuel Agbadou', 'Defender', 'CB', 75),
        ('Ousmane Diomande', 'Defender', 'CB', 78),
        ('Christopher Operi', 'Defender', 'LB', 73),
        ('Guéla Doué', 'Defender', 'RB', 74),
        ('Jean-Michael Seri', 'Average', 'CM', 73),
        ('Seko Fofana', 'Average', 'CM', 76),
        ('Ibrahim Sangaré', 'Elite Midfielder', 'CM', 78),
        ('Sébastien Haller', 'Good Striker', 'ST', 75),
        ('Vakoun Bayo', 'Average', 'ST', 72),
        ('Nicolas Pépé', 'Average', 'LW', 73),
        ('Evann Guessand', 'Good Striker', 'RW', 76),
    ],
    "Jamaica": [
        ('Andre Blake', 'Average', 'GK', 70),
        ('Leon Bailey', 'Defender', 'LB', 70),
        ('Damion Lowe', 'Defender', 'CB', 67),
        ('Ethan Pinnock', 'Defender', 'CB', 67),
        ('Dexter Lembikisa', 'Defender', 'RB', 66),
        ('Bobby Reid', 'Average', 'CM', 69),
        ('Daniel Johnson', 'Average', 'CM', 68),
        ('Mihailo', 'Average', 'LW', 70),
        ('Michail Antonio', 'Average', 'ST', 70),
        ('Shamar Nicholson', 'Average', 'RW', 69),
        ('Cameron Antwi', 'Average', 'ST', 70),
        ('Amal Knight', 'Average', 'GK', 65),
        ('Adrian Mariappa', 'Defender', 'CB', 68),
        ('Damion Lowe', 'Defender', 'CB', 67),
        ('Kemar Lawrence', 'Defender', 'LB', 69),
        ('Alvas Powell', 'Defender', 'RB', 68),
        ('Ravel Morrison', 'Average', 'CM', 72),
        ('Kevon Lambert', 'Average', 'CM', 66),
        ('Kevin Stewart', 'Average', 'CM', 67),
        ('Cory Burke', 'Good Striker', 'ST', 70),
        ('Jamal Lowe', 'Good Striker', 'ST', 71),
        ('Tyreece Campbell', 'Average', 'LW', 68),
        ('Renaldo Cephas', 'Average', 'RW', 66),
    ],
    "Japan": [
        ('Zion Suzuki', 'World Class', 'GK', 85),
        ('Ko Itakura', 'Defender', 'LB', 78),
        ('Hiroki Sakai', 'Defender', 'CB', 77),
        ('Maya Yoshida', 'Defender', 'CB', 78),
        ('Miki Yamane', 'Defender', 'RB', 76),
        ('Wataru Endo', 'Elite Midfielder', 'CM', 82),
        ('Hidemasa Morita', 'Average', 'CM', 79),
        ('Ritsu Doan', 'Average', 'LW', 78),
        ('Takumi Minamino', 'Good Striker', 'ST', 83),
        ('Takefusa Kubo', 'Good Striker', 'RW', 84),
        ('Kaoru Mitoma', 'Good Striker', 'ST', 84),
        ('Keisuke Osako', 'Average', 'GK', 74),
        ('Koki Machida', 'Defender', 'CB', 76),
        ('Yuta Nakayama', 'Defender', 'CB', 74),
        ('Henry Mochizuki', 'Defender', 'LB', 70),
        ('Kota Takai', 'Defender', 'RB', 68),
        ('Koki Ogawa', 'Average', 'CM', 74),
        ('Reo Hatate', 'Elite Midfielder', 'CM', 77),
        ('Keito Nakamura', 'Average', 'CM', 76),
        ('Mao Hosoya', 'Good Striker', 'ST', 73),
        ('Takuma Asano', 'Good Striker', 'ST', 76),
        ('Yukinari Sugawara', 'Average', 'LW', 76),
        ('Ritsu Doan', 'Average', 'RW', 77),
    ],
    "Jordan": [
        ('Yazid Abu Layla', 'Average', 'GK', 71),
        ('Mohannad Mahmoud', 'Defender', 'LB', 69),
        ('Yasen Al-Bakhit', 'Defender', 'CB', 70),
        ('Anas Bani Yaseen', 'Defender', 'CB', 69),
        ('Samir Raja', 'Defender', 'RB', 68),
        ('Nour Al-Rawabdeh', 'Average', 'CM', 70),
        ('Ahmad Samir', 'Average', 'CM', 69),
        ('Hamza Al-Dardour', 'Average', 'LW', 71),
        ('Yousef Al-Rawashdeh', 'Average', 'ST', 71),
        ('Musab Al-Ghamdi', 'Average', 'RW', 70),
        ('Baha Faisal', 'Average', 'ST', 71),
        ('Abdallah Al-Fakhouri', 'Average', 'GK', 70),
        ('Abdallah Nasib', 'Defender', 'CB', 72),
        ('Husam Abu Dahab', 'Defender', 'CB', 71),
        ('Saleem Obaid', 'Defender', 'LB', 70),
        ('Adham Al-Quraishi', 'Defender', 'RB', 69),
        ('Rajaei Ayed', 'Average', 'CM', 73),
        ('Ibrahim Saadeh', 'Average', 'CM', 72),
        ('Nizar Al-Rashdan', 'Average', 'CM', 71),
        ('Ibrahim Sabra', 'Good Striker', 'ST', 70),
        ('Ali Azaizeh', 'Good Striker', 'ST', 71),
        ('Mahmoud Al-Mardi', 'Average', 'LW', 72),
        ('Mohannad Abu Taha', 'Average', 'RW', 70),
    ],
    "Kazakhstan": [
        ('Shomko', 'Average', 'GK', 63),
        ('Marochkin', 'Defender', 'LB', 63),
        ('Alip', 'Defender', 'CB', 65),
        ('Suyumbaev', 'Defender', 'CB', 63),
        ('Malyi', 'Defender', 'RB', 62),
        ('Tagybergen', 'Average', 'CM', 65),
        ('Islamkhan', 'Average', 'CM', 67),
        ('Omirbayev', 'Average', 'LW', 64),
        ('Zaynutdinov', 'Average', 'ST', 66),
        ('Astanov', 'Average', 'RW', 63),
        ('Kenzhebek', 'Average', 'ST', 62),
        ('Stas Pokatilov', 'Average', 'GK', 67),
        ('Nuraly Alip', 'Defender', 'CB', 68),
        ('Ruslan Valiullin', 'Defender', 'CB', 66),
        ('Gafurzhan Suyumbayev', 'Defender', 'LB', 67),
        ('Timur Dosmagambetov', 'Defender', 'RB', 66),
        ('Askhat Tagybergen', 'Average', 'CM', 70),
        ('Bauyrzhan Islamkhan', 'Average', 'CM', 71),
        ('Ramazan Orazov', 'Average', 'CM', 68),
        ('Aleksey Shkhodko', 'Average', 'ST', 65),
        ('Vyacheslav Shvyrev', 'Average', 'ST', 64),
        ('Elkhan Mamedov', 'Average', 'LW', 63),
        ('Baktiyor Zaynutdinov', 'Average', 'RW', 67),
    ],
    "Kenya": [
        ('Otieno', 'Average', 'GK', 67),
        ('Ochieng', 'Defender', 'RB', 65),
        ('Odongo', 'Defender', 'CB', 66),
        ('Mwinyi', 'Defender', 'CB', 64),
        ('Ngesa', 'Defender', 'LB', 63),
        ('Wanyama', 'Average', 'CM', 70),
        ('Mukhtar', 'Average', 'CM', 66),
        ('Juma', 'Average', 'LW', 65),
        ('Omalla', 'Average', 'ST', 66),
        ('Eliya', 'Average', 'RW', 64),
        ('Masoud', 'Average', 'ST', 65),
        ('Ian Otieno', 'Average', 'GK', 68),
        ('Aboud Omar', 'Defender', 'CB', 70),
        ('Daniel Anyembe', 'Defender', 'CB', 71),
        ('Johnstone Omurwa', 'Defender', 'LB', 70),
        ('Eugene Asike', 'Defender', 'RB', 71),
        ('Kenneth Muguna', 'Average', 'CM', 72),
        ('Victor Wanyama', 'Average', 'CM', 74),
        ('Anthony Akumu', 'Average', 'CM', 72),
        ('Michael Olunga', 'Good Striker', 'ST', 77),
        ('Abyssinia Haguma', 'Average', 'ST', 70),
        ('Cliff Nyakeya', 'Average', 'LW', 71),
        ('David Owino', 'Average', 'RW', 69),
    ],
    "Kiribati": [
        ('Roma Hirio', 'Average', 'GK', 45),
        ('Finau Maeloua', 'Defender', 'LB', 42),
        ('Bakeua Ruria', 'Defender', 'CB', 43),
        ('Iokimi Mapa', 'Defender', 'CB', 42),
        ('Nabarangi Batiri', 'Defender', 'RB', 41),
        ('Ruben Katoaia', 'Average', 'CM', 44),
        ('Kiata Tamuera', 'Average', 'CM', 43),
        ('Eoin Kano', 'Average', 'LW', 45),
        ('Akiri Kaintikuaba', 'Average', 'ST', 45),
        ('Laisa Kaintikuaba', 'Average', 'RW', 44),
        ('Tirai Katea', 'Average', 'ST', 45),
        ('Bench Player 1', 'Average', 'GK', 38),
        ('Bench Player 2', 'Defender', 'CB', 39),
        ('Bench Player 3', 'Defender', 'CB', 42),
        ('Bench Player 4', 'Defender', 'LB', 39),
        ('Bench Player 5', 'Defender', 'RB', 38),
        ('Bench Player 6', 'Average', 'CM', 37),
        ('Bench Player 7', 'Average', 'CM', 36),
        ('Bench Player 8', 'Elite Midfielder', 'CM', 38),
        ('Bench Player 9', 'Good Striker', 'ST', 37),
        ('Bench Player 10', 'Good Striker', 'ST', 41),
        ('Bench Player 11', 'Average', 'LW', 37),
        ('Bench Player 12', 'Average', 'RW', 40),
    ],
    "Kosovo": [
        ('Ujkani', 'Average', 'GK', 68),
        ('Paçarada', 'Defender', 'LB', 68),
        ('Rrahmani', 'Defender', 'CB', 72),
        ('Aliti', 'Defender', 'CB', 69),
        ('Vojvoda', 'Defender', 'RB', 70),
        ('Fazliji', 'Average', 'CM', 69),
        ('Berisha', 'Average', 'CM', 70),
        ('Rashica', 'Average', 'LW', 72),
        ('Muriqi', 'Average', 'ST', 73),
        ('Zhegrova', 'Average', 'RW', 73),
        ('Kololli', 'Average', 'ST', 70),
        ('Arijanet Muric', 'Average', 'GK', 68),
        ('Amir Rrahmani', 'Defender', 'CB', 75),
        ('Mërgim Vojvoda', 'Defender', 'CB', 70),
        ('Leart Paqarada', 'Defender', 'LB', 68),
        ('Florent Hadërgjonaj', 'Defender', 'RB', 67),
        ('Heron Çelaj', 'Average', 'CM', 65),
        ('Betim Fazliji', 'Average', 'CM', 66),
        ('Lirim Kastrati', 'Average', 'CM', 64),
        ('Vedat Muriqi', 'Average', 'ST', 76),
        ('Elbasan Rashani', 'Average', 'ST', 70),
        ('Milot Rashica', 'Average', 'LW', 73),
        ('Edon Zhegrova', 'Average', 'RW', 73),
    ],
    "Kuwait": [
        ('Abdullah Al-Maiouf', 'Average', 'GK', 65),
        ('Fahad Al-Ebrahim', 'Defender', 'LB', 62),
        ('Hussein Fayez', 'Defender', 'CB', 63),
        ('Khalid El Ebrahim', 'Defender', 'CB', 62),
        ('Sultan Al-Enezi', 'Defender', 'RB', 61),
        ('Abdullah Al-Baloushi', 'Average', 'CM', 64),
        ('Ahmad Al-Dhafiri', 'Average', 'CM', 63),
        ('Bader Al-Mutawa', 'Average', 'LW', 65),
        ('Yousef Al-Sulaiman', 'Average', 'ST', 65),
        ('Fahad Al-Rashidi', 'Average', 'RW', 64),
        ('Faisal Ajab Al-Azemi', 'Average', 'ST', 65),
        ('Khaled Al-Rashidi', 'Average', 'GK', 70),
        ('Fahad Hajeri', 'Defender', 'CB', 71),
        ('Sultan Al-Enezi', 'Defender', 'CB', 70),
        ('Hussain Al-Mousawi', 'Defender', 'LB', 69),
        ('Rashed Al-Dosari', 'Defender', 'RB', 70),
        ('Abdulrahman Al-Fadhli', 'Average', 'CM', 71),
        ('Mubarak Al-Faneeni', 'Average', 'CM', 70),
        ('Sami Al-Sanea', 'Average', 'CM', 69),
        ('Yousef Nasser', 'Good Striker', 'ST', 72),
        ('Faisal Zayed', 'Good Striker', 'ST', 71),
        ('Bandar Boreslli', 'Average', 'LW', 70),
        ('Ali Khalaf', 'Average', 'RW', 69),
    ],
    "Kyrgyzstan": [
        ('Erzhan Tokosunov', 'Average', 'GK', 60),
        ('Kairat Zhyrgalbek', 'Defender', 'LB', 57),
        ('Tamirlan Kozubaev', 'Defender', 'CB', 58),
        ('Aizar Akmatov', 'Defender', 'CB', 57),
        ('Nuridin Toktosunov', 'Defender', 'RB', 56),
        ('Bekzhan Sagynbaev', 'Average', 'CM', 58),
        ('Odiljon Abdurakhmanov', 'Average', 'CM', 57),
        ('Mirlan Murzaev', 'Average', 'LW', 59),
        ('Anton Zemlianukhin', 'Average', 'ST', 59),
        ('Farkhat Musabekov', 'Average', 'RW', 58),
        ('Alimardon Shukurov', 'Average', 'ST', 60),
        ('Erzhan Tokotayev', 'Average', 'GK', 66),
        ('Aizar Akmatov', 'Defender', 'CB', 67),
        ('Kimi Merk', 'Defender', 'CB', 65),
        ('Valery Kichin', 'Defender', 'LB', 68),
        ('Dilshat Kadyrov', 'Defender', 'RB', 66),
        ('Azizbek Abdugafarov', 'Average', 'CM', 67),
        ('Bekzhan Sagynbaev', 'Average', 'CM', 69),
        ('Sergei Miagkiy', 'Average', 'CM', 66),
        ('Mirlan Murzayev', 'Good Striker', 'ST', 70),
        ('Gulzhigit Alykulov', 'Good Striker', 'ST', 68),
        ('Ernist Batyrkanov', 'Average', 'LW', 67),
        ('Alimardon Shukurov', 'Average', 'RW', 69),
    ],
    "Laos": [
        ('Vilaysack Xaysavath', 'Average', 'GK', 63),
        ('Phetsone Phimmasone', 'Defender', 'LB', 60),
        ('Kittisak Phomvongsa', 'Defender', 'CB', 61),
        ('Thinnakone Vongsa', 'Defender', 'CB', 60),
        ('Bounphachan Bounkong', 'Defender', 'RB', 59),
        ('Soukaphone Vongchiengkham', 'Average', 'CM', 62),
        ('Phathack Phommathat', 'Average', 'CM', 61),
        ('Khamphanh Sonevue', 'Average', 'LW', 63),
        ('Somxai Vongsouvanh', 'Average', 'ST', 63),
        ('Billy Ketkeophomphone', 'Average', 'RW', 62),
        ('Khonesavanh Sihavong', 'Average', 'ST', 63),
        ('Keo Souvannasangso', 'Average', 'GK', 60),
        ('Sengdaovy Hanthavong', 'Defender', 'CB', 61),
        ('Phoumsanid Somsanid', 'Defender', 'CB', 60),
        ('Aekkaphob Siphongphan', 'Defender', 'LB', 61),
        ('Phithack Sangvilay', 'Defender', 'RB', 60),
        ('Phetsouthy Phommasane', 'Average', 'CM', 62),
        ('Dongphachanh Thongkhamsavath', 'Average', 'CM', 61),
        ('Chanthamone Khounthoumphone', 'Average', 'CM', 60),
        ('Bounphachan Bounkong', 'Good Striker', 'ST', 64),
        ('Phoutthavong Phanthavong', 'Good Striker', 'ST', 63),
        ('Anousone Xaypanya', 'Average', 'LW', 62),
        ('Sonevilay Lueanthala', 'Average', 'RW', 61),
    ],
    "Latvia": [
        ('Vaņins', 'Average', 'GK', 62),
        ('Jurkovskis', 'Defender', 'LB', 61),
        ('Ošs', 'Defender', 'CB', 62),
        ('Gorbunovs', 'Defender', 'CB', 60),
        ('Saveļjevs', 'Defender', 'RB', 60),
        ('Cigaņiks', 'Average', 'CM', 62),
        ('Emsis', 'Average', 'CM', 61),
        ('Ikaunieks', 'Average', 'LW', 62),
        ('Uldriķis', 'Average', 'ST', 64),
        ('Gutkovskis', 'Average', 'RW', 61),
        ('Kārkliņš', 'Average', 'ST', 60),
        ('Andris Vaņins', 'Average', 'GK', 67),
        ('Kaspars Gorkšs', 'Defender', 'CB', 69),
        ('Vladislavs Gabovs', 'Defender', 'CB', 66),
        ('Antonijs Černomordijs', 'Defender', 'LB', 65),
        ('Mārtiņš Ķigurs', 'Defender', 'RB', 64),
        ('Jānis Ikaunieks', 'Average', 'CM', 68),
        ('Davids Klēmēns', 'Average', 'CM', 66),
        ('Egons Timofejevs', 'Average', 'CM', 65),
        ('Roberts Uldriķis', 'Average', 'ST', 67),
        ('Denis Rakels', 'Average', 'ST', 68),
        ('Vladimirs Kamešs', 'Average', 'LW', 66),
        ('Ritvars Rogovskis', 'Average', 'RW', 64),
    ],
    "Lebanon": [
        ('Mostafa Matar', 'Average', 'GK', 70),
        ('Mohamed Kdouh', 'Defender', 'LB', 68),
        ('Hassan Chaitou', 'Defender', 'CB', 69),
        ('Kassem El Zein', 'Defender', 'CB', 68),
        ('Nour Mansour', 'Defender', 'RB', 67),
        ('Mahdi Zein', 'Average', 'CM', 69),
        ('Nader Matar', 'Average', 'CM', 68),
        ('Rabih Ataya', 'Average', 'LW', 70),
        ('Hilal El-Helwe', 'Average', 'ST', 70),
        ('Mohamed Khouki', 'Average', 'RW', 69),
        ('Faisal Melki', 'Average', 'ST', 70),
        ('Mostafa Matar', 'Average', 'GK', 68),
        ('Nur Hassan', 'Defender', 'CB', 67),
        ('Kassem El Zein', 'Defender', 'CB', 69),
        ('George Melki', 'Defender', 'LB', 68),
        ('Hassan Chaitou', 'Defender', 'RB', 67),
        ('Mehdi Khalil', 'Average', 'CM', 69),
        ('Nader Matar', 'Average', 'CM', 68),
        ('Bassel Jradi', 'Average', 'CM', 71),
        ('Hilal El-Helwe', 'Good Striker', 'ST', 70),
        ('Mohamed Kdouh', 'Good Striker', 'ST', 69),
        ('Mohamad Saad', 'Average', 'LW', 67),
        ('Gabriel Bokhtiar', 'Average', 'RW', 68),
    ],
    "Lesotho": [
        ('Lekuloane', 'Average', 'GK', 62),
        ('Mothoana', 'Defender', 'RB', 60),
        ('Mokhachane', 'Defender', 'CB', 61),
        ('Rabiula', 'Defender', 'CB', 60),
        ('Lerotholi', 'Defender', 'LB', 59),
        ('Leketesoa', 'Average', 'CM', 61),
        ('Fothoane', 'Average', 'CM', 60),
        ('Mokhali', 'Average', 'LW', 60),
        ('Marema', 'Average', 'ST', 62),
        ('Mabeoana', 'Average', 'RW', 59),
        ('Kalake', 'Average', 'ST', 61),
        ('Mokhosi Kalake', 'Average', 'GK', 66),
        ('Nkau Lerotholi', 'Defender', 'CB', 70),
        ('Sephula Masibe', 'Defender', 'CB', 67),
        ('Basia Makepe', 'Defender', 'LB', 66),
        ('Thabo Masualle', 'Defender', 'RB', 67),
        ('Lisema Lebokollane', 'Average', 'CM', 68),
        ('Sera Motebang', 'Average', 'CM', 67),
        ('Jane Thabantšo', 'Average', 'CM', 66),
        ('Tumelo Khutlang', 'Good Striker', 'ST', 71),
        ('Mabuti Potloane', 'Average', 'ST', 67),
        ('Thabang Rabi', 'Average', 'LW', 66),
        ('Neo Makama', 'Average', 'RW', 65),
    ],
    "Liberia": [
        ('Songo', 'Average', 'GK', 63),
        ('Balde', 'Defender', 'RB', 61),
        ('Gibson', 'Defender', 'CB', 62),
        ('Johnson', 'Defender', 'CB', 61),
        ('Sackor', 'Defender', 'LB', 60),
        ('Keita', 'Average', 'CM', 62),
        ('Doe', 'Average', 'CM', 61),
        ('Nimely', 'Average', 'LW', 61),
        ('Tisdell', 'Average', 'ST', 63),
        ('Wilson', 'Average', 'RW', 60),
        ('Kamara', 'Average', 'ST', 62),
        ('Wilmont', 'Average', 'GK', 67),
        ('Devon Williams', 'Defender', 'CB', 70),
        ('Prince Doe', 'Defender', 'CB', 68),
        ('Mark Yeanay', 'Defender', 'LB', 66),
        ('Spencer', 'Defender', 'RB', 67),
        ('Darlington', 'Average', 'CM', 68),
        ('Anthony Laffor', 'Average', 'CM', 70),
        ('Samuel Johnson', 'Average', 'CM', 67),
        ('William Jebor', 'Good Striker', 'ST', 73),
        ('Murphy Dorley', 'Average', 'ST', 68),
        ('Kemoh Kamara', 'Average', 'LW', 67),
        ('Terrence Tisdell', 'Average', 'RW', 66),
    ],
    "Libya": [
        ('Abdulsalam', 'Average', 'GK', 69),
        ('Al-Mehdi', 'Defender', 'RB', 67),
        ('Al-Abdi', 'Defender', 'CB', 68),
        ('El-Maghrabi', 'Defender', 'CB', 67),
        ('Al-Shadi', 'Defender', 'LB', 66),
        ('Taher', 'Average', 'CM', 68),
        ('Al-Sharif', 'Average', 'CM', 67),
        ('Khairi', 'Average', 'LW', 67),
        ('Al-Mabrouk', 'Average', 'ST', 69),
        ('El-Hout', 'Average', 'RW', 66),
        ('Al-Badri', 'Average', 'ST', 68),
        ('Mohamed Nashnoush', 'Average', 'GK', 69),
        ('Muaid Shafshuf', 'Defender', 'CB', 70),
        ('Salem Aberrou', 'Defender', 'CB', 68),
        ('Tareg Ahmed', 'Defender', 'LB', 67),
        ('Ali Salama', 'Defender', 'RB', 71),
        ('Abdelrahman Khalleefah', 'Average', 'CM', 70),
        ('Muaid Ashour', 'Average', 'CM', 69),
        ('Anas Sassi', 'Average', 'CM', 71),
        ('Mohamed Anis Sassi', 'Good Striker', 'ST', 73),
        ('Muaid Elhaj', 'Average', 'ST', 68),
        ('Saddam Al Hadi', 'Average', 'LW', 69),
        ('Ahmed Krawaa', 'Average', 'RW', 68),
    ],
    "Liechtenstein": [
        ('Büchel', 'Average', 'GK', 50),
        ('Rechsteiner', 'Defender', 'LB', 50),
        ('Göppel', 'Defender', 'CB', 51),
        ('Kaufmann', 'Defender', 'CB', 50),
        ('Frick', 'Defender', 'RB', 49),
        ('Hasler', 'Average', 'CM', 52),
        ('Y. Frick', 'Average', 'CM', 50),
        ('Sele', 'Average', 'LW', 51),
        ('Salanović', 'Average', 'ST', 52),
        ('N. Frick', 'Average', 'RW', 49),
        ('Wolfinger', 'Average', 'ST', 49),
        ('Benjamin Büchel', 'Average', 'GK', 61),
        ('Andreas Malin', 'Defender', 'CB', 60),
        ('Sandro Wieser', 'Defender', 'CB', 62),
        ('Niklas Beck', 'Defender', 'LB', 59),
        ('Daniel Kaufmann', 'Defender', 'RB', 60),
        ('Martin Büchel', 'Average', 'CM', 63),
        ('Martin Rechsteiner', 'Average', 'CM', 60),
        ('Niklas Hasler', 'Average', 'CM', 61),
        ('Sandro Wolfinger', 'Average', 'ST', 62),
        ('Noah Frick', 'Average', 'ST', 59),
        ('Yanik Frick', 'Average', 'LW', 58),
        ('Fabio Notaro', 'Average', 'RW', 57),
    ],
    "Lithuania": [
        ('Šetkus', 'Average', 'GK', 61),
        ('Slavickas', 'Defender', 'LB', 61),
        ('Klimavičius', 'Defender', 'CB', 62),
        ('Girdvainis', 'Defender', 'CB', 60),
        ('Barauskas', 'Defender', 'RB', 60),
        ('Novikovas', 'Average', 'CM', 64),
        ('Žulpa', 'Average', 'CM', 62),
        ('Černych', 'Average', 'LW', 63),
        ('Lasickas', 'Average', 'ST', 62),
        ('Miškinis', 'Average', 'RW', 60),
        ('Dolnikov', 'Average', 'ST', 60),
        ('Ernestas Šetkus', 'Average', 'GK', 66),
        ('Rolandas Baravykas', 'Defender', 'CB', 67),
        ('Edvinas Girdvainis', 'Defender', 'CB', 66),
        ('Justinas Januševskij', 'Defender', 'LB', 65),
        ('Vaidas Slavickas', 'Defender', 'RB', 66),
        ('Ovidijus Verbickas', 'Average', 'CM', 67),
        ('Domantas Šimkus', 'Average', 'CM', 66),
        ('Linas Klimavičius', 'Average', 'CM', 65),
        ('Karolis Laukžemis', 'Average', 'ST', 67),
        ('Fedor Černych', 'Average', 'ST', 69),
        ('Arvydas Novikovas', 'Average', 'LW', 68),
        ('Paulius Golubickas', 'Average', 'RW', 65),
    ],
    "Luxembourg": [
        ('Moris', 'Average', 'GK', 56),
        ('Jans', 'Defender', 'LB', 55),
        ('Gerson', 'Defender', 'CB', 56),
        ('Pinto', 'Defender', 'CB', 55),
        ('Carlson', 'Defender', 'RB', 54),
        ('Thill', 'Average', 'CM', 58),
        ('Barreiro', 'Average', 'CM', 57),
        ('Rodrigues', 'Average', 'LW', 57),
        ('Guri', 'Average', 'ST', 55),
        ('Sinani', 'Average', 'RW', 56),
        ('Turpel', 'Average', 'ST', 55),
        ('Ralph Schon', 'Average', 'GK', 63),
        ('Maxime Chanot', 'Defender', 'CB', 69),
        ('Dirk Carlson', 'Defender', 'CB', 67),
        ('Maurice Deville', 'Defender', 'LB', 65),
        ('Enes Mahmutovic', 'Defender', 'RB', 64),
        ('Leandro Barreiro', 'Average', 'CM', 69),
        ('Olivier Thill', 'Average', 'CM', 67),
        ('Gerson Rodrigues', 'Average', 'CM', 71),
        ('Gilles Diony', 'Average', 'ST', 68),
        ('Danel Sinani', 'Average', 'ST', 67),
        ('Yvandro Borges Sanches', 'Average', 'LW', 65),
        ('Dave Turpel', 'Average', 'RW', 66),
    ],
    "Macau": [
        ('Ho Man Fai', 'Average', 'GK', 60),
        ('Chao Wai Hong', 'Defender', 'LB', 57),
        ('Chan Man', 'Defender', 'CB', 58),
        ('Li Zhe', 'Defender', 'CB', 57),
        ('Lam Ka Seng', 'Defender', 'RB', 56),
        ('Nuno Pereira', 'Average', 'CM', 59),
        ('Chin Ka Chun', 'Average', 'CM', 58),
        ('Ezequiel Pavone', 'Average', 'LW', 60),
        ('Niki Torrão', 'Average', 'ST', 60),
        ('Leong Ka Hang', 'Average', 'RW', 59),
        ('Lo Chi Fong', 'Average', 'ST', 60),
        ('Ho Man Fai', 'Average', 'GK', 58),
        ('Leong Lap San', 'Defender', 'CB', 58),
        ('Zhang Enchao', 'Defender', 'CB', 57),
        ('Ho Seng Hong', 'Defender', 'LB', 57),
        ('Chan Ka Seng', 'Defender', 'RB', 58),
        ('Lei Ka Him', 'Average', 'CM', 59),
        ('Wang Zengxiang', 'Average', 'CM', 58),
        ('Ho Man Tou', 'Average', 'CM', 57),
        ('Du Wei', 'Good Striker', 'ST', 60),
        ('Nicholas Torrao', 'Good Striker', 'ST', 59),
        ('Nuno Pereira', 'Average', 'LW', 58),
        ('Carlos Leonel', 'Average', 'RW', 57),
    ],
    "Madagascar": [
        ('Melinas', 'Average', 'GK', 66),
        ('Metanire', 'Defender', 'RB', 65),
        ('Rakotoharimalala', 'Defender', 'CB', 66),
        ('Ramananahary', 'Defender', 'CB', 64),
        ('Dorard', 'Defender', 'LB', 63),
        ('Ilaimaharitra', 'Average', 'CM', 66),
        ('Ampy', 'Average', 'CM', 65),
        ('Abraham', 'Average', 'LW', 64),
        ('Andria', 'Average', 'ST', 66),
        ('Voavy', 'Average', 'RW', 63),
        ('Nomenjanahary', 'Average', 'ST', 65),
        ('Ibrahima Drame', 'Average', 'GK', 67),
        ('Thomas Fontaine', 'Defender', 'CB', 72),
        ('Pascel Ratrimonondriambato', 'Defender', 'CB', 68),
        ('Glorian', 'Defender', 'LB', 67),
        ('Romain Metanire', 'Defender', 'RB', 74),
        ('Aina Arimbato', 'Average', 'CM', 69),
        ('Bemahefa Andrianarimanana', 'Average', 'CM', 70),
        ('Anicet Abel', 'Average', 'CM', 71),
        ('Faneva Ima Andriatsima', 'Good Striker', 'ST', 72),
        ('William Grocott', 'Average', 'ST', 70),
        ('Lalaina Nomenjanahary', 'Average', 'LW', 73),
        ('Paulin Voavy', 'Average', 'RW', 72),
    ],
    "Malawi": [
        ('Chikumba', 'Average', 'GK', 64),
        ('Luhanga', 'Defender', 'RB', 62),
        ('Nyambwe', 'Defender', 'CB', 63),
        ('Petterson', 'Defender', 'CB', 62),
        ('Mphungu', 'Defender', 'LB', 61),
        ('Nkhoma', 'Average', 'CM', 63),
        ('Mhango', 'Average', 'CM', 63),
        ('MADINGA', 'Average', 'LW', 62),
        ('Phiri', 'Average', 'ST', 64),
        ('Sailesi', 'Average', 'RW', 61),
        ('Mwakasungula', 'Average', 'ST', 63),
        ('Charles Thom', 'Average', 'GK', 67),
        ('Chembezi Denis', 'Defender', 'CB', 70),
        ('Gomezgani Chirwa', 'Defender', 'CB', 69),
        ('Precious Sambani', 'Defender', 'LB', 68),
        ('McDonald Lameck', 'Defender', 'RB', 67),
        ('John Banda', 'Average', 'CM', 71),
        ('Charles Petro', 'Average', 'CM', 72),
        ('Wongani Lungu', 'Average', 'CM', 68),
        ('Gabadinho Mhango', 'Good Striker', 'ST', 74),
        ('Richard Mbulu', 'Average', 'ST', 69),
        ('Lanjesi Nkhoma', 'Average', 'LW', 67),
        ('Chikumbutso Salima', 'Average', 'RW', 66),
    ],
    "Malaysia": [
        ('Syihan Hazmi', 'Average', 'GK', 62),
        ('Corbin Ong', 'Defender', 'LB', 59),
        ('Dion Cools', 'Defender', 'CB', 62),
        ('Shahrul Saad', 'Defender', 'CB', 60),
        ('Matthew Davies', 'Defender', 'RB', 59),
        ('Brendan Gan', 'Average', 'CM', 61),
        ('Natxo Insa', 'Average', 'CM', 60),
        ('Faisal Halim', 'Average', 'LW', 62),
        ('Darren Lok', 'Average', 'ST', 62),
        ('Safawi Rasid', 'Average', 'RW', 61),
        ('Sumareh', 'Average', 'ST', 62),
        ('Khairul Fahmi', 'Average', 'GK', 69),
        ('Matthew Davies', 'Defender', 'CB', 70),
        ('Shahrul Saad', 'Defender', 'CB', 71),
        ('Corbin Ong', 'Defender', 'LB', 71),
        ('Dominic Tan', 'Defender', 'RB', 70),
        ('Brendan Gan', 'Average', 'CM', 72),
        ('Akhyar Rashid', 'Average', 'CM', 71),
        ('Gary Steven Robbat', 'Average', 'CM', 70),
        ('Darren Lok', 'Good Striker', 'ST', 70),
        ('Shahrel Fikri', 'Good Striker', 'ST', 71),
        ('Safawi Rasid', 'Average', 'LW', 73),
        ('Faisal Halim', 'Average', 'RW', 72),
    ],
    "Maldives": [
        ('Mohamed Shafiu', 'Average', 'GK', 60),
        ('Hussain Nihan', 'Defender', 'LB', 57),
        ('Ahmed Numan', 'Defender', 'CB', 58),
        ('Mohamed Sifan', 'Defender', 'CB', 57),
        ('Samdhathu Zubair', 'Defender', 'RB', 56),
        ('Asadhulla Abdulla', 'Average', 'CM', 59),
        ('Mohamed Arif', 'Average', 'CM', 58),
        ('Ali Ashfaq', 'Average', 'LW', 60),
        ('Ibrahim Waheed Hassan', 'Average', 'ST', 60),
        ('Hamza Mohamed', 'Average', 'RW', 59),
        ('Ahmed Imaz', 'Average', 'ST', 60),
        ('Mohamed Faisal', 'Average', 'GK', 62),
        ('Hussain Nihan', 'Defender', 'CB', 63),
        ('Samdhooh Mohamed', 'Defender', 'CB', 62),
        ('Ahmed Nizam', 'Defender', 'LB', 61),
        ('Mohamed Naim', 'Defender', 'RB', 62),
        ('Asadhullah Abdulla', 'Average', 'CM', 64),
        ('Ahmed Nashid', 'Average', 'CM', 63),
        ('Mohamed Arif', 'Average', 'CM', 62),
        ('Ali Ashfaq', 'Good Striker', 'ST', 67),
        ('Mohamed Umair', 'Good Striker', 'ST', 64),
        ('Hamza Mohamed', 'Average', 'LW', 63),
        ('Ahmed Rizwan', 'Average', 'RW', 62),
    ],
    "Mali": [
        ('Diané', 'Average', 'GK', 74),
        ('Foulquier', 'Defender', 'RB', 74),
        ('Kouyaté', 'Defender', 'CB', 75),
        ('Djenepo', 'Defender', 'CB', 73),
        ('Traoré S', 'Defender', 'LB', 72),
        ('Kouyaté M', 'Average', 'CM', 75),
        ('Bissouma', 'Elite Midfielder', 'CM', 78),
        ('Traoré M', 'Average', 'LW', 74),
        ('Koita', 'Average', 'ST', 73),
        ('Camara', 'Average', 'RW', 72),
        ('Diaby', 'Average', 'ST', 74),
        ('Mamadou Samassa', 'Average', 'GK', 68),
        ('Fode Doucoure', 'Defender', 'CB', 71),
        ('Sikou Niakate', 'Defender', 'CB', 74),
        ('Hamari Traore', 'Defender', 'LB', 76),
        ('Ousmane Camara', 'Defender', 'RB', 70),
        ('Aliou Dieng', 'Average', 'CM', 74),
        ('Lassana Coulibaly', 'Average', 'CM', 73),
        ('Ibrahima Sissoko', 'Average', 'CM', 73),
        ('Lassine Sinayoko', 'Good Striker', 'ST', 75),
        ('Mamadou Doumbia', 'Average', 'ST', 71),
        ('Nene Dorgeles', 'Average', 'LW', 73),
        ('Gaoussou Diarra', 'Average', 'RW', 72),
    ],
    "Malta": [
        ('Bonello', 'Average', 'GK', 56),
        ('Camilleri', 'Defender', 'LB', 54),
        ('Pepe', 'Defender', 'CB', 55),
        ('Borg', 'Defender', 'CB', 54),
        ('Muscat', 'Defender', 'RB', 53),
        ('Kristensen', 'Average', 'CM', 55),
        ('Guillaumier', 'Average', 'CM', 56),
        ('Mbong', 'Average', 'LW', 55),
        ('Nwoko', 'Average', 'ST', 57),
        ('Gambin', 'Average', 'RW', 54),
        ('Farrugia', 'Average', 'ST', 53),
        ('Henry Bonello', 'Average', 'GK', 65),
        ('Andrei Agius', 'Defender', 'CB', 67),
        ('Jonathan Caruana', 'Defender', 'CB', 66),
        ('Steve Borg', 'Defender', 'LB', 65),
        ('Joseph Zerafa', 'Defender', 'RB', 64),
        ('Bjorn Kristensen', 'Average', 'CM', 66),
        ('Paul Fenech', 'Average', 'CM', 67),
        ('Rowen Muscat', 'Average', 'CM', 65),
        ('Andrew Cohen', 'Average', 'ST', 68),
        ('Michael Mifsud', 'Average', 'ST', 70),
        ('Kyrian Nwoko', 'Average', 'LW', 64),
        ('Juan Corbalan', 'Average', 'RW', 63),
    ],
    "Martinique": [
        ('Thierry Deuelmi', 'Average', 'GK', 62),
        ('José Réginald', 'Defender', 'LB', 59),
        ('Joris Marveaux', 'Defender', 'CB', 60),
        ('Fabrice Reuperné', 'Defender', 'CB', 59),
        ('Yann Thimon', 'Defender', 'RB', 58),
        ('Jean-Sylvain Babin', 'Average', 'CM', 61),
        ('Stéphane Abaul', 'Average', 'CM', 60),
        ('Cyrille Gloire', 'Average', 'LW', 62),
        ('Kévin Parsemain', 'Average', 'ST', 62),
        ('Daniel Hérelle', 'Average', 'RW', 61),
        ('Emmanuel Rivière', 'Average', 'ST', 62),
        ('Bench Player 1', 'Average', 'GK', 55),
        ('Bench Player 2', 'Defender', 'CB', 57),
        ('Bench Player 3', 'Defender', 'CB', 55),
        ('Bench Player 4', 'Defender', 'LB', 53),
        ('Bench Player 5', 'Defender', 'RB', 55),
        ('Bench Player 6', 'Average', 'CM', 56),
        ('Bench Player 7', 'Average', 'CM', 57),
        ('Bench Player 8', 'Elite Midfielder', 'CM', 57),
        ('Bench Player 9', 'Good Striker', 'ST', 51),
        ('Bench Player 10', 'Good Striker', 'ST', 54),
        ('Bench Player 11', 'Average', 'LW', 50),
        ('Bench Player 12', 'Average', 'RW', 51),
    ],
    "Mauritania": [
        ('Niang', 'Average', 'GK', 63),
        ('Ba', 'Defender', 'RB', 61),
        ('Khalifa', 'Defender', 'CB', 62),
        ('El Hacen', 'Defender', 'CB', 61),
        ('Belem', 'Defender', 'LB', 60),
        ('Guidileye', 'Average', 'CM', 62),
        ('Thiam', 'Average', 'CM', 61),
        ('Camara', 'Average', 'LW', 61),
        ('Dia', 'Average', 'ST', 63),
        ('Samba', 'Average', 'RW', 60),
        ("N'Diaye", 'Average', 'ST', 62),
        ('Moustapha Diop', 'Average', 'GK', 68),
        ('Lalyssa Diarra', 'Defender', 'CB', 69),
        ('Alassane Sy', 'Defender', 'CB', 67),
        ('Ibrahim Soumaré', 'Defender', 'LB', 66),
        ('Bouly Sambou', 'Defender', 'RB', 68),
        ('Mamadou Diop', 'Average', 'CM', 68),
        ('Adama Ba', 'Average', 'CM', 70),
        ('El Hacen El Ide', 'Average', 'CM', 69),
        ('Aboubakar Kamara', 'Good Striker', 'ST', 74),
        ('Ismaily Diakhite', 'Average', 'ST', 68),
        ('Hacen Idy', 'Average', 'LW', 67),
        ('Moussa Sow', 'Average', 'RW', 69),
    ],
    "Mauritius": [
        ('Vinobe', 'Average', 'GK', 54),
        ('Perle', 'Defender', 'RB', 52),
        ('Gaspard', 'Defender', 'CB', 53),
        ('Cousin', 'Defender', 'CB', 52),
        ('Patouville', 'Defender', 'LB', 51),
        ('Robinson', 'Average', 'CM', 53),
        ('Gobin', 'Average', 'CM', 52),
        ('Laval', 'Average', 'LW', 52),
        ('Bru', 'Average', 'ST', 54),
        ('Epie', 'Average', 'RW', 51),
        ('Rivière', 'Average', 'ST', 53),
        ('Jonathan Bibi', 'Average', 'GK', 63),
        ('Kervin Godon', 'Defender', 'CB', 64),
        ('Dylan Rousseau', 'Defender', 'CB', 63),
        ('Marc Maybach', 'Defender', 'LB', 62),
        ('Kerry Arnold', 'Defender', 'RB', 63),
        ('Jonathan Bru', 'Average', 'CM', 64),
        ('Dimitri Casimir', 'Average', 'CM', 63),
        ('Gilles Faure', 'Average', 'CM', 62),
        ('Kensyl Poon', 'Average', 'ST', 65),
        ('Louis Dorval', 'Average', 'ST', 63),
        ('Alexandre Antao', 'Average', 'LW', 62),
        ('Fabien Imbert', 'Average', 'RW', 61),
    ],
    "Mexico": [
        ('Guillermo Ochoa', 'Average', 'GK', 83),
        ('Jesús Gallardo', 'Defender', 'LB', 80),
        ('César Montes', 'Defender', 'CB', 79),
        ('Johan Vásquez', 'Defender', 'CB', 78),
        ('Jorge Sánchez', 'Defender', 'RB', 77),
        ('Edson Álvarez', 'Average', 'CM', 81),
        ('Luis Chávez', 'Average', 'CM', 79),
        ('Hirving Lozano', 'Good Striker', 'LW', 82),
        ('Raúl Jiménez', 'Average', 'ST', 80),
        ('Alexis Vega', 'Average', 'RW', 79),
        ('Santiago Giménez', 'Good Striker', 'ST', 83),
        ('Guillermo Ochoa', 'Average', 'GK', 75),
        ('César Montes', 'Defender', 'CB', 76),
        ('Johan Vásquez', 'Defender', 'CB', 75),
        ('Jesús Gallardo', 'Defender', 'LB', 76),
        ('Jorge Sánchez', 'Defender', 'RB', 76),
        ('Orbelín Pineda', 'Average', 'CM', 77),
        ('Carlos Rodríguez', 'Average', 'CM', 76),
        ('Luis Chávez', 'Average', 'CM', 75),
        ('Raúl Jiménez', 'Good Striker', 'ST', 79),
        ('Ángel Sepúlveda', 'Good Striker', 'ST', 74),
        ('Alexis Vega', 'Average', 'LW', 76),
        ('Julián Quiñones', 'Average', 'RW', 77),
    ],
    "Moldova": [
        ('Cojocaru', 'Average', 'GK', 67),
        ('Reabciuk', 'Defender', 'LB', 68),
        ('Posmac', 'Defender', 'CB', 69),
        ('Bolohan', 'Defender', 'CB', 67),
        ('Armaș', 'Defender', 'RB', 66),
        ('Caimacov', 'Average', 'CM', 68),
        ('Plătică', 'Average', 'CM', 66),
        ('Nicolaescu', 'Average', 'LW', 68),
        ('Revenco', 'Average', 'ST', 67),
        ('Damascan', 'Average', 'RW', 67),
        ('Stînă', 'Average', 'ST', 66),
        ('Dumitru Celeadnic', 'Average', 'GK', 63),
        ('Veaceslav Posmac', 'Defender', 'CB', 67),
        ('Ion Jardan', 'Defender', 'CB', 66),
        ('Artur Crăciun', 'Defender', 'LB', 65),
        ('Mihail Caimacov', 'Defender', 'RB', 64),
        ('Artur Ioniță', 'Average', 'CM', 69),
        ('Cristian Dros', 'Average', 'CM', 66),
        ('Sergiu Plătică', 'Average', 'CM', 65),
        ('Igor Bugaiov', 'Average', 'ST', 67),
        ('Radu Gînsari', 'Average', 'ST', 68),
        ('Iurie Iovu', 'Average', 'LW', 64),
        ('Nicolae Milinceanu', 'Average', 'RW', 65),
    ],
    "Mongolia": [
        ('Munkherdene Enkhbayar', 'Average', 'GK', 58),
        ('Tsend-Ayuushiin Naranbold', 'Defender', 'LB', 55),
        ('Altansukh Chimed', 'Defender', 'CB', 56),
        ('Davaajav Ganzorig', 'Defender', 'CB', 55),
        ('Bayasgalangiin Garidsüren', 'Defender', 'RB', 54),
        ('Tsedenbalyn Narmandakh', 'Average', 'CM', 57),
        ('Oyuunbatyn Bayasgalan', 'Average', 'CM', 56),
        ('Enerel Dölgön', 'Average', 'LW', 58),
        ('Ganbayar Enkhbayar', 'Average', 'ST', 58),
        ('Sükhbaataryn Batbold', 'Average', 'RW', 57),
        ('Namsraijavyn Mönkh Erdene', 'Average', 'ST', 58),
        ('Mungunshur Bat-Orgil', 'Average', 'GK', 60),
        ('Tserenbat Tserenbaatar', 'Defender', 'CB', 61),
        ('Oyundari Erdenebileg', 'Defender', 'CB', 60),
        ('Batmunkh Tserenbadam', 'Defender', 'LB', 59),
        ('Chinzorigt Batkhuyag', 'Defender', 'RB', 60),
        ('Tsedenbal Norjmoo', 'Average', 'CM', 61),
        ('Temuujin Altansukh', 'Average', 'CM', 60),
        ('Amgalanbat Nyam-Osor', 'Average', 'CM', 59),
        ('Naranbold Nyam-Osor', 'Good Striker', 'ST', 63),
        ('Bayasgalan Dashnyam', 'Good Striker', 'ST', 62),
        ('Garidmagnai Khulan', 'Average', 'LW', 60),
        ('Munkh Erdene Chuluun', 'Average', 'RW', 59),
    ],
    "Montenegro": [
        ('Mijatović', 'Average', 'GK', 68),
        ('Simić', 'Defender', 'LB', 68),
        ('Vukčević', 'Defender', 'CB', 70),
        ('Roganović', 'Defender', 'CB', 67),
        ('Vujčić', 'Defender', 'RB', 66),
        ('Jovović', 'Average', 'CM', 68),
        ('Savić', 'Average', 'CM', 71),
        ('Hakšabanović', 'Average', 'LW', 70),
        ('Jovetić', 'Average', 'ST', 72),
        ('Boljević', 'Average', 'RW', 68),
        ('Mugoša', 'Average', 'ST', 70),
        ('Danijel Petković', 'Average', 'GK', 64),
        ('Stefan Savić', 'Average', 'CB', 78),
        ('Igor Vujačić', 'Defender', 'CB', 70),
        ('Risto Radunović', 'Defender', 'LB', 66),
        ('Marko Vešović', 'Defender', 'RB', 70),
        ('Nikola Vukčević', 'Average', 'CM', 69),
        ('Marko Janković', 'Average', 'CM', 70),
        ('Stefan Lončar', 'Average', 'CM', 67),
        ('Nikola Krstović', 'Average', 'ST', 72),
        ('Stefan Mugoša', 'Average', 'ST', 70),
        ('Driton Camaj', 'Average', 'LW', 66),
        ('Sead Haksabanović', 'Average', 'RW', 68),
    ],
    "Montserrat": [
        ('Vincenzo Aponte', 'Average', 'GK', 55),
        ('Craig Broom', 'Defender', 'LB', 52),
        ('Dean Mason', 'Defender', 'CB', 53),
        ('Kynon Rock', 'Defender', 'CB', 52),
        ('Alex Willock', 'Defender', 'RB', 51),
        ('Brandon Comley', 'Average', 'CM', 54),
        ('Jamie Allen', 'Average', 'CM', 53),
        ('Lyle Taylor', 'Average', 'LW', 55),
        ('Bradley Woods-Garness', 'Average', 'ST', 55),
        ('Jadan Richardson', 'Average', 'RW', 54),
        ('Spencer Weir-Daley', 'Average', 'ST', 55),
        ('Liam Briercliffe', 'Average', 'GK', 58),
        ('Kieran Green', 'Defender', 'CB', 57),
        ('Nathan Millar', 'Defender', 'CB', 56),
        ('Craig Briercliffe', 'Defender', 'LB', 55),
        ('Alex Langan', 'Defender', 'RB', 56),
        ('Bradley Berridge', 'Average', 'CM', 58),
        ('Jake Leach', 'Average', 'CM', 57),
        ('Danny Roche', 'Average', 'CM', 56),
        ('James Clervil', 'Average', 'ST', 58),
        ('Lyle Taylor', 'Good Striker', 'ST', 65),
        ('Spencer Weir-Daley', 'Average', 'LW', 57),
        ('Corrin Brooks-Meade', 'Average', 'RW', 56),
    ],
    "Morocco": [
        ('Bono', 'World Class', 'GK', 86),
        ('Mazraoui', 'Defender', 'RB', 83),
        ('Aguerd', 'Defender', 'CB', 82),
        ('Saiss', 'Defender', 'CB', 80),
        ('Attal', 'Defender', 'LB', 78),
        ('Amrabat', 'Elite Midfielder', 'CM', 83),
        ('Ounahi', 'Elite Midfielder', 'CM', 82),
        ('Ziyech', 'Good Striker', 'LW', 84),
        ('En-Nesyri', 'Good Striker', 'ST', 82),
        ('Hakimi', 'Good Striker', 'RW', 85),
        ('Boufal', 'Good Striker', 'ST', 80),
        ('Munir El Kajoui', 'Average', 'GK', 72),
        ('Jawad El Yamiq', 'Defender', 'CB', 73),
        ('Abdelhamid Ait Boudlal', 'Defender', 'CB', 70),
        ('Adam Masina', 'Defender', 'LB', 74),
        ('Mohamed Chibi', 'Defender', 'RB', 71),
        ('Oussama Targhalline', 'Average', 'CM', 73),
        ('Bilal El Khannouss', 'Elite Midfielder', 'CM', 78),
        ('El Mehdi Al Harrar', 'Average', 'CM', 65),
        ('Ayoub El Kaabi', 'Good Striker', 'ST', 77),
        ('Ilias Akhomach', 'Average', 'ST', 72),
        ('Eliesse Ben Seghir', 'Good Striker', 'LW', 76),
        ('Abdessamad Ezzalzouli', 'Good Striker', 'RW', 76),
    ],
    "Mozambique": [
        ('Siluane', 'Average', 'GK', 68),
        ('Nanani', 'Defender', 'RB', 66),
        ('Mongalo', 'Defender', 'CB', 67),
        ('Chivambo', 'Defender', 'CB', 66),
        ('Cumbe', 'Defender', 'LB', 65),
        ('Witi', 'Average', 'CM', 68),
        ('Henzinho', 'Average', 'CM', 67),
        ('Geny', 'Average', 'LW', 67),
        ('Reinildo', 'Good Striker', 'ST', 71),
        ('Jone', 'Average', 'RW', 66),
        ('Catamo', 'Average', 'ST', 69),
        ('Eugenio Hanancio', 'Average', 'GK', 68),
        ('Bruno Langa', 'Defender', 'CB', 70),
        ('Edmilson Dove', 'Defender', 'CB', 71),
        ('Reinildo Mandava', 'Defender', 'LB', 75),
        ('Diogo Cabral', 'Defender', 'RB', 69),
        ('Joao Bonde', 'Average', 'CM', 68),
        ('Manuel Kambala', 'Average', 'CM', 67),
        ('Keyns Abdala', 'Average', 'CM', 69),
        ('Stanley Ratifo', 'Average', 'ST', 70),
        ('Elias Pelembe', 'Average', 'ST', 68),
        ('Geny Catamo', 'Good Striker', 'LW', 74),
        ('Witness Quembo', 'Average', 'RW', 68),
    ],
    "Myanmar": [
        ('Kyaw Zin Htet', 'Average', 'GK', 67),
        ('Zaw Min Tun', 'Defender', 'LB', 64),
        ('David Htan', 'Defender', 'CB', 65),
        ('Aung Zaw', 'Defender', 'CB', 64),
        ('Nyein Chan Aung', 'Defender', 'RB', 63),
        ('Hlaing Bo Bo', 'Average', 'CM', 66),
        ('Maung Maung Lwin', 'Average', 'CM', 65),
        ('Lwin Moe Aung', 'Average', 'LW', 67),
        ('Aung Thu', 'Average', 'ST', 67),
        ('Sithu Aung', 'Average', 'RW', 66),
        ('Win Naing Tun', 'Average', 'ST', 67),
        ('Myo Min Latt', 'Average', 'GK', 64),
        ('David Htan', 'Defender', 'CB', 65),
        ('Zaw Min Tun', 'Defender', 'CB', 66),
        ('Win Naing Tun', 'Defender', 'LB', 64),
        ('Hein Htet Aung', 'Defender', 'RB', 65),
        ('Maung Maung Lwin', 'Average', 'CM', 67),
        ('Lwin Moe Aung', 'Average', 'CM', 66),
        ('Myat Kaung Khant', 'Average', 'CM', 65),
        ('Aung Thu', 'Good Striker', 'ST', 68),
        ('Htet Phyo Wai', 'Good Striker', 'ST', 67),
        ('Soe Moe Kyaw', 'Average', 'LW', 65),
        ('Nyein Chan Aung', 'Average', 'RW', 64),
    ],
    "Namibia": [
        ('Loyland', 'Average', 'GK', 63),
        ('Hanamub', 'Defender', 'RB', 61),
        ('Hambira', 'Defender', 'CB', 62),
        ('Gebhardt', 'Defender', 'CB', 61),
        ('Petrus', 'Defender', 'LB', 60),
        ('Kamaijamba', 'Average', 'CM', 62),
        ('Limbondi', 'Average', 'CM', 61),
        ('Shitembi', 'Average', 'LW', 61),
        ('Shalulile', 'Good Striker', 'ST', 67),
        ('Helanga', 'Average', 'RW', 60),
        ('Kamatuka', 'Average', 'ST', 62),
        ('Loydt Kazapua', 'Average', 'GK', 69),
        ('Riaan Hanamub', 'Defender', 'CB', 71),
        ('Denzil Hoaseb', 'Defender', 'CB', 72),
        ('Charles Hambira', 'Defender', 'LB', 70),
        ('Ryan Hackett', 'Defender', 'RB', 69),
        ('Ludwig Mulunga', 'Average', 'CM', 70),
        ('Dynamo Fredericks', 'Average', 'CM', 71),
        ('Paulus Ambunda', 'Average', 'CM', 69),
        ('Peter Shalulile', 'Good Striker', 'ST', 75),
        ('Elmo Amunyela', 'Average', 'ST', 68),
        ('Deon Hotto', 'Good Striker', 'LW', 74),
        ('Absalom Iimbondi', 'Average', 'RW', 69),
    ],
    "Nepal": [
        ('Kiran Chemjong', 'Average', 'GK', 66),
        ('Rohit Chand', 'Defender', 'LB', 63),
        ('Ananta Tamang', 'Defender', 'CB', 64),
        ('Devendra Tamang', 'Defender', 'CB', 63),
        ('Sumit Shrestha', 'Defender', 'RB', 62),
        ('Sujal Shrestha', 'Average', 'CM', 65),
        ('Heman Gurung', 'Average', 'CM', 64),
        ('Nawayug Shrestha', 'Average', 'LW', 66),
        ('Bimal Gharti Magar', 'Average', 'ST', 66),
        ('Anjan Bista', 'Average', 'RW', 65),
        ('Kamal Thapa', 'Average', 'ST', 66),
        ('Kirat Limbu', 'Average', 'GK', 62),
        ('Rohit Chand', 'Defender', 'CB', 64),
        ('Ananta Tamang', 'Defender', 'CB', 63),
        ('Suman Aryal', 'Defender', 'LB', 62),
        ('Deepak Rai', 'Defender', 'RB', 62),
        ('Santosh Tamang', 'Average', 'CM', 63),
        ('Vijay Ghale', 'Average', 'CM', 62),
        ('Abishek Rijal', 'Average', 'CM', 63),
        ('Bimal Gharti Magar', 'Good Striker', 'ST', 65),
        ('Nawayug Shrestha', 'Good Striker', 'ST', 64),
        ('Sunil Bal', 'Average', 'LW', 63),
        ('Manish Dangi', 'Average', 'RW', 62),
    ],
    "Netherlands": [
        ('Verbruggen', 'Average', 'GK', 83),
        ('Aké', 'Defender', 'LB', 82),
        ('Van Dijk', 'Defender', 'CB', 88),
        ('De Ligt', 'Defender', 'CB', 84),
        ('Dumfries', 'Defender', 'RB', 82),
        ('De Jong', 'Elite Midfielder', 'CM', 85),
        ('Reijnders', 'Elite Midfielder', 'CM', 83),
        ('Gakpo', 'Good Striker', 'LW', 84),
        ('Memphis', 'Good Striker', 'ST', 83),
        ('Frimpong', 'Good Striker', 'RW', 83),
        ('Brobbey', 'Average', 'ST', 79),
        ('Robin Roefs', 'GK', 'GK', 76),
        ('Matthijs de Ligt', 'Defender', 'CB', 84),
        ('Stefan de Vrij', 'Defender', 'CB', 81),
        ('Nathan Aké', 'Defender', 'LB', 83),
        ('Denzel Dumfries', 'Defender', 'RB', 83),
        ('Frenkie de Jong', 'Elite Midfielder', 'CM', 87),
        ('Teun Koopmeiners', 'Elite Midfielder', 'CM', 85),
        ('Quinten Timber', 'Average', 'CM', 80),
        ('Wout Weghorst', 'Good Striker', 'ST', 80),
        ('Memphis Depay', 'Elite Midfielder', 'ST', 84),
        ('Noa Lang', 'Good Striker', 'LW', 81),
        ('Donyell Malen', 'Good Striker', 'RW', 82),
    ],
    "New Zealand": [
        ('Oliver Sail', 'Average', 'GK', 65),
        ('Liberato Cacace', 'Defender', 'LB', 62),
        ('Nando Pijnaker', 'Defender', 'CB', 63),
        ('Tommy Smith', 'Defender', 'CB', 62),
        ('Storm Roux', 'Defender', 'RB', 61),
        ('Joe Bell', 'Average', 'CM', 64),
        ('Marko Stamenic', 'Average', 'CM', 63),
        ('Chris Wood', 'Average', 'LW', 65),
        ('Max Mata', 'Average', 'ST', 63),
        ('Callum McCowatt', 'Average', 'RW', 62),
        ('Matthew Garbett', 'Average', 'ST', 65),
        ('Max Crocombe', 'Average', 'GK', 67),
        ('Michael Boxall', 'Defender', 'CB', 70),
        ('Tommy Smith', 'Defender', 'CB', 68),
        ('Liberato Cacace', 'Defender', 'LB', 72),
        ('Storm Roux', 'Defender', 'RB', 66),
        ('Joe Bell', 'Average', 'CM', 68),
        ('Alex Rufer', 'Average', 'CM', 65),
        ('Marko Stamenić', 'Average', 'CM', 70),
        ('Ben Waine', 'Good Striker', 'ST', 68),
        ('Callum McCowatt', 'Average', 'ST', 66),
        ('Kosta Barbarouses', 'Average', 'LW', 67),
        ('Logan Rogerson', 'Average', 'RW', 65),
    ],
    "Nicaragua": [
        ('Justo Lorente', 'Average', 'GK', 58),
        ('Carlos Alberto Gallegos', 'Defender', 'LB', 55),
        ('Manuel Rosas', 'Defender', 'CB', 56),
        ('Marlon López', 'Defender', 'CB', 55),
        ('Erik Téllez', 'Defender', 'RB', 54),
        ('Agenor Baez', 'Average', 'CM', 57),
        ('Frederick Rodríguez', 'Average', 'CM', 56),
        ('Daniel Cadena', 'Average', 'LW', 58),
        ('Juan Barrera', 'Average', 'ST', 58),
        ('Armando Gómez', 'Average', 'RW', 57),
        ('Jacobo Mendoza', 'Average', 'ST', 58),
        ('Henry Maradiaga', 'Average', 'GK', 62),
        ('Marlon López', 'Defender', 'CB', 61),
        ('Justing Cano', 'Defender', 'CB', 60),
        ('Luis Fernando Copete', 'Defender', 'LB', 59),
        ('Esdras Torrez', 'Defender', 'RB', 60),
        ('Frederick Rodriguez', 'Average', 'CM', 62),
        ('Jonathon Moncada', 'Average', 'CM', 61),
        ('Matias Moldskred', 'Average', 'CM', 60),
        ('Juan Barrera', 'Good Striker', 'ST', 64),
        ('Rudel Calero', 'Average', 'ST', 61),
        ('Ariel Aragon', 'Average', 'LW', 60),
        ('Daniel Cadena', 'Average', 'RW', 59),
    ],
    "Niger": [
        ('Moustapha', 'Average', 'GK', 66),
        ('Abdoul', 'Defender', 'RB', 64),
        ('Souleymane', 'Defender', 'CB', 65),
        ('Moussa', 'Defender', 'CB', 64),
        ('Oumarou', 'Defender', 'LB', 63),
        ('Oumarou B', 'Average', 'CM', 66),
        ('Ibrahim', 'Average', 'CM', 65),
        ('Boubacar', 'Average', 'LW', 65),
        ('Adebayor', 'Average', 'ST', 66),
        ('Bakji', 'Average', 'RW', 64),
        ('Daouda', 'Average', 'ST', 65),
        ('Mahamadou Tanja', 'Average', 'GK', 68),
        ('Oumar Sako', 'Defender', 'CB', 72),
        ('Yac Diori', 'Defender', 'CB', 70),
        ('Rahim Alhassane', 'Defender', 'LB', 73),
        ('Aboubacar Camara', 'Defender', 'RB', 69),
        ('Ali Mohamed', 'Average', 'CM', 75),
        ('Youssouf Oumarou', 'Average', 'CM', 71),
        ('Mamane Amadou Sabo', 'Average', 'CM', 70),
        ('Daniel Sosah', 'Good Striker', 'ST', 73),
        ('Victorien Adebayor', 'Average', 'ST', 69),
        ("Konan N'Dri", 'Average', 'LW', 71),
        ('Amadou Moutari', 'Average', 'RW', 72),
    ],
    "Nigeria": [
        ('Okoye', 'Average', 'GK', 77),
        ('Aina', 'Defender', 'RB', 77),
        ('Ekong', 'Defender', 'CB', 76),
        ('Ajayi', 'Defender', 'CB', 76),
        ('Bassey', 'Defender', 'LB', 77),
        ('Ndidi', 'Elite Midfielder', 'CM', 80),
        ('Aribo', 'Average', 'CM', 78),
        ('Chukwueze', 'Average', 'LW', 77),
        ('Osimhen', 'Good Striker', 'ST', 82),
        ('Lookman', 'Good Striker', 'RW', 78),
        ('Iheanacho', 'Average', 'ST', 76),
        ('Amas Obasogie', 'Average', 'GK', 68),
        ('Chidozie Awaziem', 'Defender', 'CB', 74),
        ('Benjamin Fredericks', 'Defender', 'CB', 69),
        ('Bruno Onyemaechi', 'Defender', 'LB', 72),
        ('Felix Agu', 'Defender', 'RB', 71),
        ('Frank Onyeka', 'Average', 'CM', 73),
        ('Christantus Uche', 'Average', 'CM', 70),
        ('Raphael Onyedika', 'Average', 'CM', 74),
        ('Terem Moffi', 'Good Striker', 'ST', 76),
        ('Sadiq Umar', 'Good Striker', 'ST', 75),
        ('Moses Simon', 'Average', 'LW', 73),
        ('Nathan Tella', 'Average', 'RW', 73),
    ],
    "North Korea": [
        ('Ju Song-il', 'Average', 'GK', 67),
        ('Ri Yong-chol', 'Defender', 'LB', 64),
        ('Jang Kuk-chol', 'Defender', 'CB', 65),
        ('Ri Thae-song', 'Defender', 'CB', 64),
        ('Kim Chol-bom', 'Defender', 'RB', 63),
        ('Yun Il-gwang', 'Average', 'CM', 66),
        ('Ri Hyong-song', 'Average', 'CM', 65),
        ('Pak Kwang-ryong', 'Average', 'LW', 67),
        ('Kang Kuk-chol', 'Average', 'ST', 67),
        ('Han Kwang-song', 'Average', 'RW', 66),
        ('Choe Ju-song', 'Average', 'ST', 67),
        ('Ju-hyok Kang', 'Average', 'GK', 66),
        ('Yu-song Kim', 'Defender', 'CB', 67),
        ('Kuk-chol Jang', 'Defender', 'CB', 68),
        ('Jong-chol Kim', 'Defender', 'LB', 66),
        ('Kyong-sok Kim', 'Defender', 'RB', 67),
        ('Kuk-chol Kang', 'Average', 'CM', 68),
        ('Kwang-nam Sin', 'Average', 'CM', 67),
        ('Tam Kye', 'Average', 'CM', 66),
        ('Il-gwan Jong', 'Good Striker', 'ST', 69),
        ('Kwang-song Han', 'Good Striker', 'ST', 71),
        ('Kuk-jin Kim', 'Average', 'LW', 67),
        ('Kwang-hun Pak', 'Average', 'RW', 66),
    ],
    "North Macedonia": [
        ('Dimitrievski', 'Average', 'GK', 72),
        ('Alioski', 'Defender', 'LB', 73),
        ('Musliu', 'Defender', 'CB', 71),
        ('Velkovski', 'Defender', 'CB', 70),
        ('Bejtulai', 'Defender', 'RB', 69),
        ('Ademi', 'Average', 'CM', 73),
        ('Bardhi', 'Average', 'CM', 73),
        ('Elmas', 'Average', 'LW', 74),
        ('Trajkovski', 'Average', 'ST', 72),
        ('Churlinov', 'Average', 'RW', 71),
        ('Ristovski', 'Average', 'ST', 70),
        ('Damjan Shishkovski', 'Average', 'GK', 64),
        ('Kire Ristevski', 'Defender', 'CB', 66),
        ('Visar Musliu', 'Defender', 'CB', 68),
        ('Ezgjan Alioski', 'Defender', 'LB', 72),
        ('Stefan Ristovski', 'Defender', 'RB', 70),
        ('Enis Bardhi', 'Average', 'CM', 73),
        ('Elif Elmas', 'Average', 'CM', 74),
        ('Boban Nikolov', 'Average', 'CM', 67),
        ('Bojan Miovski', 'Average', 'ST', 70),
        ('Aleksandar Trajkovski', 'Average', 'ST', 69),
        ('Darko Churlinov', 'Average', 'LW', 68),
        ('Ivan Nikolov', 'Average', 'RW', 65),
    ],
    "Northern Ireland": [
        ('Peacock-Farrell', 'Average', 'GK', 70),
        ('Lewis', 'Defender', 'LB', 71),
        ('McNair', 'Defender', 'CB', 73),
        ('Cathcart', 'Defender', 'CB', 72),
        ('Bradley', 'Defender', 'RB', 70),
        ('Davis', 'Average', 'CM', 72),
        ('Thompson', 'Average', 'CM', 70),
        ('Whyte', 'Average', 'LW', 70),
        ('Magennis', 'Average', 'ST', 71),
        ('Ballard', 'Average', 'RW', 70),
        ('Lavery', 'Average', 'ST', 70),
        ('Bailey Peacock-Farrell', 'GK', 'GK', 75),
        ('Daniel Ballard', 'Defender', 'CB', 79),
        ('Ciaron Brown', 'Defender', 'CB', 77),
        ('Jamal Lewis', 'Defender', 'LB', 78),
        ('Conor Bradley', 'Defender', 'RB', 81),
        ('Shea Charles', 'Average', 'CM', 78),
        ('George Saville', 'Average', 'CM', 77),
        ('Isaac Price', 'Average', 'CM', 78),
        ('Dion Charles', 'Good Striker', 'ST', 79),
        ('Josh Magennis', 'Average', 'ST', 77),
        ('Ross McCausland', 'Average', 'LW', 76),
        ('Paul Smyth', 'Average', 'RW', 76),
    ],
    "Norway": [
        ('Nyland', 'Average', 'GK', 75),
        ('Meling', 'Defender', 'LB', 73),
        ('Hanche-Olsen', 'Defender', 'CB', 76),
        ('Strandberg', 'Defender', 'CB', 74),
        ('Pedersen', 'Defender', 'RB', 74),
        ('Berge', 'Average', 'CM', 77),
        ('Ødegaard', 'Average', 'CM', 80),
        ('Sørloth', 'Average', 'LW', 78),
        ('Haaland', 'Good Striker', 'ST', 82),
        ('Hauge', 'Average', 'RW', 74),
        ('Holm', 'Average', 'ST', 73),
        ('Egil Selvik', 'GK', 'GK', 76),
        ('Leo Østigård', 'Defender', 'CB', 80),
        ('Kristoffer Ajer', 'Defender', 'CB', 80),
        ('David Møller Wolfe', 'Average', 'LB', 75),
        ('Julian Ryerson', 'Defender', 'RB', 81),
        ('Sander Berge', 'Elite Midfielder', 'CM', 82),
        ('Kristian Thorstvedt', 'Average', 'CM', 79),
        ('Morten Thorsby', 'Average', 'CM', 78),
        ('Alexander Sørloth', 'Good Striker', 'ST', 83),
        ('Jørgen Strand Larsen', 'Good Striker', 'ST', 80),
        ('Antonio Nusa', 'Average', 'LW', 77),
        ('Oscar Bobb', 'Average', 'RW', 78),
    ],
    "Oman": [
        ('Faiyz Al-Rashidi', 'Average', 'GK', 68),
        ('Jaber Al-Owaisi', 'Defender', 'LB', 66),
        ('Khalid Al-Braiki', 'Defender', 'CB', 67),
        ('Mohammed Al-Musalami', 'Defender', 'CB', 66),
        ('Ahmed Al-Khamisi', 'Defender', 'RB', 65),
        ('Ahmed Kano', 'Average', 'CM', 67),
        ('Sahib Al-Mashaikhi', 'Average', 'CM', 66),
        ('Muhsen Al-Ghassani', 'Average', 'LW', 68),
        ('Khalid Al-Hajri', 'Average', 'ST', 68),
        ('Rabia Al-Mandhari', 'Average', 'RW', 67),
        ('Issam Al-Sabhi', 'Average', 'ST', 68),
        ('Ibrahim Al-Rajhi', 'Average', 'GK', 69),
        ('Thani Al-Rushaidi', 'Defender', 'CB', 70),
        ('Ghanim Al-Habashi', 'Defender', 'CB', 69),
        ('Ahmed Al-Kaabi', 'Defender', 'LB', 70),
        ('Mahmood Mabrook', 'Defender', 'RB', 68),
        ('Harib Al-Saadi', 'Average', 'CM', 72),
        ('Salah Al-Yahyaei', 'Average', 'CM', 73),
        ('Zahir Al-Aghbari', 'Average', 'CM', 70),
        ('Muhsen Al-Ghassani', 'Good Striker', 'ST', 72),
        ('Nasser Al-Rawahi', 'Good Striker', 'ST', 71),
        ('Arshad Al-Alawi', 'Average', 'LW', 71),
        ('Musaab Al-Mamari', 'Average', 'RW', 69),
    ],
    "Pakistan": [
        ('Yousuf Butt', 'Average', 'GK', 65),
        ('Mohammad Umar', 'Defender', 'LB', 62),
        ('Hassan Bashir', 'Defender', 'CB', 63),
        ('Ali Khan Niazi', 'Defender', 'CB', 62),
        ('Sahibzada Muhammad', 'Defender', 'RB', 61),
        ('Abdullah Shah', 'Average', 'CM', 64),
        ('Haroon Hamid', 'Average', 'CM', 63),
        ('Sher Ali', 'Average', 'LW', 65),
        ('Muhammad Ali', 'Average', 'ST', 65),
        ('Abdul Qayyum', 'Average', 'RW', 64),
        ('Tayab Khan', 'Average', 'ST', 65),
        ('Yousuf Butt', 'Average', 'GK', 60),
        ('Rao Umer Hayat', 'Defender', 'CB', 60),
        ('Mamoon Moosa Khan', 'Defender', 'CB', 59),
        ('Muhammad Sadam', 'Defender', 'LB', 59),
        ('Abdullah Iqbal', 'Defender', 'RB', 60),
        ('Umair Ali', 'Average', 'CM', 61),
        ('Rahis Nabi', 'Average', 'CM', 60),
        ('Touqeer ul Hasan', 'Average', 'CM', 59),
        ('Otis Khan', 'Good Striker', 'ST', 64),
        ('Imran Kayani', 'Good Striker', 'ST', 62),
        ('Fareedullah', 'Average', 'LW', 61),
        ('McKeal Abdullah', 'Average', 'RW', 60),
    ],
    "Palestine": [
        ('Rami Hamadi', 'Average', 'GK', 69),
        ('Abdelatif Al-Bahdari', 'Defender', 'LB', 67),
        ('Hani Al-Qudua', 'Defender', 'CB', 68),
        ('Mohamed Saleh', 'Defender', 'CB', 67),
        ('Jaka Ihbeisheh', 'Defender', 'RB', 66),
        ('Mohammed Rashid', 'Average', 'CM', 68),
        ('Tamer Seyam', 'Average', 'CM', 67),
        ('Ahmad Abu Nahyeh', 'Average', 'LW', 69),
        ('Oday Dabbagh', 'Average', 'ST', 69),
        ('Yaser Islame', 'Average', 'RW', 68),
        ('Abdallah Jaber', 'Average', 'ST', 69),
        ('Rami Hamada', 'Average', 'GK', 68),
        ('Wajdi Nabhan', 'Defender', 'CB', 68),
        ('Yasser Hamad', 'Defender', 'CB', 67),
        ('Musab Al-Batat', 'Defender', 'LB', 69),
        ('Ahmed Taha', 'Defender', 'RB', 68),
        ('Uday Kharoub', 'Average', 'CM', 69),
        ('Hamed Hamdan', 'Average', 'CM', 68),
        ('Mustafa Zidan', 'Average', 'CM', 69),
        ('Tamer Siam', 'Good Striker', 'ST', 69),
        ('Uday Al-Dabbagh', 'Good Striker', 'ST', 70),
        ('Mahmoud Abu Warda', 'Average', 'LW', 69),
        ('Badr Mousa', 'Average', 'RW', 68),
    ],
    "Panama": [
        ('Luis Mejía', 'Average', 'GK', 70),
        ('Eric Davis', 'Defender', 'LB', 67),
        ('Román Torres', 'Defender', 'CB', 68),
        ('Fidel Escobar', 'Defender', 'CB', 67),
        ('Cummings', 'Defender', 'RB', 66),
        ('Cristian Martínez', 'Average', 'CM', 69),
        ('Aníbal Godoy', 'Average', 'CM', 68),
        ('Adalberto Carrasquilla', 'Average', 'LW', 70),
        ('José Fajardo', 'Average', 'ST', 69),
        ('Edgar Barcenas', 'Average', 'RW', 68),
        ('Abdiel Arroyo', 'Average', 'ST', 70),
        ('Luis Mejía', 'Average', 'GK', 69),
        ('Fidel Escobar', 'Defender', 'CB', 70),
        ('Eric Davis', 'Defender', 'CB', 68),
        ('Jiovani Ramos', 'Defender', 'LB', 66),
        ('César Blackman', 'Defender', 'RB', 69),
        ('Aníbal Godoy', 'Average', 'CM', 71),
        ('Cristian Martínez', 'Average', 'CM', 68),
        ('Carlos Harvey', 'Average', 'CM', 67),
        ('José Fajardo', 'Good Striker', 'ST', 72),
        ('Cecilio Waterman', 'Good Striker', 'ST', 70),
        ('Yoel Bárcenas', 'Average', 'LW', 69),
        ('Ismael Díaz', 'Average', 'RW', 68),
    ],
    "Papua New Guinea": [
        ('David Browne', 'Average', 'GK', 59),
        ('Alwin Komolong', 'Defender', 'LB', 56),
        ('Kema Jack', 'Defender', 'CB', 57),
        ('Daniel Joe', 'Defender', 'CB', 56),
        ('Joshua Talau', 'Defender', 'RB', 55),
        ('Raymond Gunemba', 'Average', 'CM', 58),
        ('Michael Foster', 'Average', 'CM', 57),
        ('Rex Naemu', 'Average', 'LW', 59),
        ('Nigel Dabingyaba', 'Average', 'ST', 59),
        ('Patrick Aisa', 'Average', 'RW', 58),
        ('Jeremy Yasasa', 'Average', 'ST', 59),
        ('Ronald Warisan', 'Average', 'GK', 55),
        ('Daniel Joe', 'Defender', 'CB', 56),
        ('Alwin Komolong', 'Defender', 'CB', 57),
        ('Shane Sakael', 'Defender', 'LB', 54),
        ('Godfrey Haro', 'Defender', 'RB', 55),
        ('Emmanuel Simon', 'Average', 'CM', 56),
        ('Pala Paul', 'Average', 'CM', 54),
        ('Bruce Tiampo', 'Average', 'CM', 53),
        ('Raymond Gunemba', 'Good Striker', 'ST', 58),
        ('Ati Kepo', 'Average', 'ST', 56),
        ('Tommy Semmy', 'Average', 'LW', 57),
        ('Nigel Dabinyaba', 'Average', 'RW', 55),
    ],
    "Paraguay": [
        ('Silva', 'Average', 'GK', 75),
        ('Villalba', 'Defender', 'RB', 73),
        ('Gimenez', 'Defender', 'CB', 74),
        ('Balbuena', 'Defender', 'CB', 75),
        ('Alonso', 'Defender', 'LB', 72),
        ('Almiron', 'Good Striker', 'CM', 80),
        ('Villasanti', 'Average', 'CM', 74),
        ('Kaku', 'Average', 'LW', 73),
        ('Sanchez', 'Average', 'ST', 72),
        ('Morales', 'Average', 'RW', 71),
        ('Cardozo', 'Average', 'ST', 73),
        ('Alfredo Aguilar', 'Average', 'GK', 68),
        ('Gustavo Velazquez', 'Defender', 'CB', 73),
        ('Nestor Gimenez', 'Defender', 'CB', 72),
        ('Matias Espinoza', 'Defender', 'LB', 71),
        ('Ivan Ramirez', 'Defender', 'RB', 72),
        ('Hernesto Caballero', 'Average', 'CM', 72),
        ('Fabrizio Peralta', 'Average', 'CM', 71),
        ('Damian Bobadilla', 'Average', 'CM', 74),
        ('Adam Bareiro', 'Average', 'ST', 75),
        ('Alex Arce', 'Average', 'ST', 73),
        ('Derlis Gonzalez', 'Average', 'LW', 74),
        ('Ramon Sosa', 'Average', 'RW', 76),
    ],
    "Peru": [
        ('Gallese', 'Average', 'GK', 77),
        ('Corzo', 'Defender', 'RB', 73),
        ('Santamaria', 'Defender', 'CB', 74),
        ('Abram', 'Defender', 'CB', 75),
        ('Trauco', 'Defender', 'LB', 74),
        ('Tapia', 'Average', 'CM', 76),
        ('Yotun', 'Average', 'CM', 75),
        ('Carrillo', 'Average', 'LW', 73),
        ('Lapadula', 'Good Striker', 'ST', 77),
        ('Flores', 'Average', 'RW', 72),
        ('Guerrero', 'Average', 'ST', 74),
        ('Carlos Caceda', 'Average', 'GK', 70),
        ('Alexander Callens', 'Defender', 'CB', 74),
        ('Carlos Zambrano', 'Defender', 'CB', 74),
        ('Oliver Sonne', 'Defender', 'LB', 70),
        ('Aldo Corzo', 'Defender', 'RB', 72),
        ('Wilder Cartagena', 'Average', 'CM', 74),
        ('Jesus Castillo', 'Average', 'CM', 73),
        ('Christian Cueva', 'Average', 'CM', 76),
        ('Paolo Guerrero', 'Average', 'ST', 74),
        ('Andy Polo', 'Average', 'ST', 73),
        ('Franco Zanelatto', 'Average', 'LW', 70),
        ('Andre Carrillo', 'Average', 'RW', 76),
    ],
    "Philippines": [
        ('Neil Etheridge', 'Average', 'GK', 66),
        ('Daisuke Sato', 'Defender', 'LB', 63),
        ('Alvaro Silva', 'Defender', 'CB', 65),
        ('Martin Steuble', 'Defender', 'CB', 64),
        ('Carli de Murga', 'Defender', 'RB', 62),
        ('Kevin Ingreso', 'Average', 'CM', 65),
        ('Mike Ott', 'Average', 'CM', 64),
        ('Patrick Reichelt', 'Average', 'LW', 66),
        ('FlixFernandes', 'Average', 'ST', 66),
        ('Stephan Schrock', 'Average', 'RW', 65),
        ('Bienve Maranon', 'Average', 'ST', 66),
        ('Neil Etheridge', 'Average', 'GK', 70),
        ('Amani Aguinaldo', 'Defender', 'CB', 69),
        ('Jesse Curran', 'Defender', 'CB', 68),
        ('Daisuke Sato', 'Defender', 'LB', 70),
        ('Sergio Agüero', 'Defender', 'RB', 67),
        ('Kevin Ingreso', 'Average', 'CM', 69),
        ('Mike Ott', 'Average', 'CM', 70),
        ('Iain Ramsay', 'Average', 'CM', 71),
        ('Patrick Reichelt', 'Good Striker', 'ST', 72),
        ('Bienve Maranon', 'Good Striker', 'ST', 73),
        ('Jarvey Gayoso', 'Average', 'LW', 70),
        ('Oscar Filipe', 'Average', 'RW', 68),
    ],
    "Poland": [
        ('Szczęsny', 'Average', 'GK', 79),
        ('Puchacz', 'Defender', 'LB', 74),
        ('Kiwior', 'Defender', 'CB', 78),
        ('Bednarek', 'Defender', 'CB', 76),
        ('Cash', 'Defender', 'RB', 77),
        ('Krychowiak', 'Average', 'CM', 76),
        ('Zieliński', 'Average', 'CM', 79),
        ('Zalewski', 'Average', 'LW', 75),
        ('Lewandowski', 'Good Striker', 'ST', 82),
        ('Frankowski', 'Average', 'RW', 75),
        ('Milik', 'Average', 'ST', 78),
        ('Łukasz Skorupski', 'GK', 'GK', 80),
        ('Jan Bednarek', 'Defender', 'CB', 80),
        ('Jakub Kiwior', 'Defender', 'CB', 80),
        ('Paweł Wszołek', 'Average', 'LB', 76),
        ('Matty Cash', 'Defender', 'RB', 81),
        ('Piotr Zieliński', 'Elite Midfielder', 'CM', 84),
        ('Sebastian Szymański', 'Average', 'CM', 81),
        ('Jakub Kamiński', 'Average', 'CM', 79),
        ('Krzysztof Piątek', 'Good Striker', 'ST', 80),
        ('Adam Buksa', 'Good Striker', 'ST', 79),
        ('Nicola Zalewski', 'Average', 'LW', 80),
        ('Kamil Grosicki', 'Average', 'RW', 78),
    ],
    "Portugal": [
        ('Diogo Costa', 'World Class', 'GK', 85),
        ('Nuno Mendes', 'Defender', 'LB', 83),
        ('Rúben Dias', 'Defender', 'CB', 87),
        ('A. Silva', 'Defender', 'CB', 82),
        ('Cancelo', 'Defender', 'RB', 85),
        ('Palhinha', 'Elite Midfielder', 'CM', 84),
        ('B. Silva', 'Elite Midfielder', 'CM', 86),
        ('Leão', 'Good Striker', 'LW', 84),
        ('Ronaldo', 'Good Striker', 'ST', 87),
        ('Jota', 'Good Striker', 'RW', 83),
        ('Ramos', 'Good Striker', 'ST', 83),
        ('Rui Silva', 'GK', 'GK', 82),
        ('António Silva', 'Defender', 'CB', 84),
        ('Renato Veiga', 'Average', 'CB', 80),
        ('Nuno Tavares', 'Defender', 'LB', 82),
        ('Nélson Semedo', 'Defender', 'RB', 82),
        ('Rúben Neves', 'Elite Midfielder', 'CM', 85),
        ('João Palhinha', 'Elite Midfielder', 'CM', 86),
        ('Matheus Nunes', 'Average', 'CM', 82),
        ('Gonçalo Ramos', 'Good Striker', 'ST', 84),
        ('Diogo Jota', 'Elite Midfielder', 'ST', 85),
        ('Pedro Neto', 'Good Striker', 'LW', 82),
        ('Francisco Conceição', 'Average', 'RW', 80),
    ],
    "Puerto Rico": [
        ('Cody Burbach', 'Average', 'GK', 61),
        ('Luis Alberto', 'Defender', 'LB', 58),
        ('Cristian Arrieta', 'Defender', 'CB', 59),
        ('Sharon Gomes', 'Defender', 'CB', 58),
        ('CJ Rivera', 'Defender', 'RB', 57),
        ('Sean Talavera', 'Average', 'CM', 60),
        ('Kevin Hernández', 'Average', 'CM', 59),
        ('Rodrigo López', 'Average', 'LW', 61),
        ('Ian Rivera', 'Average', 'ST', 61),
        ('Gonzalo Verón', 'Average', 'RW', 60),
        ('Ismael González', 'Average', 'ST', 61),
        ('Cody Laurendi', 'Average', 'GK', 63),
        ('Kevin Hernández', 'Defender', 'CB', 62),
        ('Josue Soto', 'Defender', 'CB', 61),
        ('José Gallego', 'Defender', 'LB', 60),
        ('Luis Fernández', 'Defender', 'RB', 61),
        ("Emmanuel D'Andrea", 'Average', 'CM', 62),
        ('Ian Sheridan', 'Average', 'CM', 61),
        ('Gadiel de León', 'Average', 'CM', 60),
        ('Ronaldinho Aquino', 'Average', 'ST', 63),
        ('Darwin Deno', 'Average', 'ST', 62),
        ("O'Brien Telesford", 'Average', 'LW', 61),
        ('Ziyad Faison', 'Average', 'RW', 60),
    ],
    "Qatar": [
        ('Meshaal Barsham', 'Average', 'GK', 72),
        ('Bassam Al-Rawi', 'Defender', 'LB', 70),
        ('Boualem Khoukhi', 'Defender', 'CB', 71),
        ('Musab Khoder', 'Defender', 'CB', 70),
        ('Tarek Salman', 'Defender', 'RB', 69),
        ('Abdulaziz Hatem', 'Average', 'CM', 71),
        ('Karim Boudiaf', 'Average', 'CM', 70),
        ('Akram Afif', 'Average', 'LW', 72),
        ('Almoez Ali', 'Average', 'ST', 72),
        ('Ahmed Alaaeldin', 'Average', 'RW', 70),
        ('Hasan Al-Haydos', 'Average', 'ST', 71),
        ('Salah Zakaria', 'Average', 'GK', 70),
        ('Tarek Salman', 'Defender', 'CB', 72),
        ('Lucas Mendes', 'Defender', 'CB', 73),
        ('Homam Ahmed', 'Defender', 'LB', 72),
        ('Sultan Al-Brake', 'Defender', 'RB', 70),
        ('Ahmed Fathi', 'Average', 'CM', 73),
        ('Assim Madibo', 'Average', 'CM', 72),
        ('Mostafa Mashaal', 'Average', 'CM', 71),
        ('Mohammed Muntari', 'Good Striker', 'ST', 73),
        ('Ahmed Alaaeldin', 'Good Striker', 'ST', 72),
        ('Yusuf Abdurisag', 'Average', 'LW', 71),
        ('Ahmed Al-Ganehi', 'Average', 'RW', 72),
    ],
    "Romania": [
        ('Radu', 'Average', 'GK', 74),
        ('Bancu', 'Defender', 'LB', 75),
        ('Drăgușin', 'Defender', 'CB', 78),
        ('Burcă', 'Defender', 'CB', 74),
        ('Rațiu', 'Defender', 'RB', 75),
        ('R. Marin', 'Average', 'CM', 77),
        ('Stanciu', 'Average', 'CM', 78),
        ('Coman', 'Average', 'LW', 77),
        ('Pușcaș', 'Average', 'ST', 74),
        ('Hagi', 'Average', 'RW', 76),
        ('Alibec', 'Average', 'ST', 75),
        ('Horațiu Moldovan', 'GK', 'GK', 77),
        ('Andrei Burcă', 'Defender', 'CB', 79),
        ('Vlad Chiricheș', 'Defender', 'CB', 78),
        ('Nicușor Bancu', 'Average', 'LB', 78),
        ('Andrei Rațiu', 'Defender', 'RB', 79),
        ('Răzvan Marin', 'Elite Midfielder', 'CM', 83),
        ('Darius Olaru', 'Average', 'CM', 79),
        ('Nicolae Stanciu', 'Average', 'CM', 80),
        ('Denis Drăguș', 'Good Striker', 'ST', 79),
        ('Daniel Bîrligea', 'Average', 'ST', 77),
        ('Valentin Mihăilă', 'Good Striker', 'LW', 78),
        ('Dennis Man', 'Good Striker', 'RW', 80),
    ],
    "Russia": [
        ('Safonov', 'Average', 'GK', 74),
        ('Kudryashov', 'Defender', 'LB', 73),
        ('Diveev', 'Defender', 'CB', 74),
        ('Barinov', 'Defender', 'CB', 73),
        ('Karavayev', 'Defender', 'RB', 72),
        ('Ozdoev', 'Average', 'CM', 73),
        ('Golovin', 'Average', 'CM', 77),
        ('Miranchuk', 'Average', 'LW', 76),
        ('Smolov', 'Average', 'ST', 74),
        ('Bakaev', 'Average', 'RW', 73),
        ('Sobolev', 'Average', 'ST', 73),
        ('Andrey Lunyov', 'Average', 'GK', 74),
        ('Ruslan Kambolov', 'Defender', 'CB', 71),
        ('Georgy Dzhikiya', 'Defender', 'CB', 73),
        ('Yuri Zhirkov', 'Defender', 'LB', 75),
        ('Mário Fernandes', 'Defender', 'RB', 76),
        ('Rifat Zhemaletdinov', 'Average', 'CM', 72),
        ('Danil Glebov', 'Average', 'CM', 70),
        ('Aleksey Miranchuk', 'Average', 'CM', 75),
        ('Fyodor Smolov', 'Average', 'ST', 74),
        ('Artem Dzyuba', 'Average', 'ST', 76),
        ('Aleksandr Golovin', 'Average', 'LW', 77),
        ('Aleksey Ionov', 'Average', 'RW', 72),
    ],
    "Rwanda": [
        ('Ndayishimiye', 'Average', 'GK', 66),
        ('Mugisha', 'Defender', 'RB', 64),
        ('Bizenyimana', 'Defender', 'CB', 65),
        ('Manzi', 'Defender', 'CB', 64),
        ('Nsengiyumva', 'Defender', 'LB', 63),
        ('Shabani', 'Average', 'CM', 66),
        ('Muhire', 'Average', 'CM', 65),
        ('Mukoko', 'Average', 'LW', 65),
        ('Bizimana', 'Average', 'ST', 66),
        ('Niyonzima', 'Average', 'RW', 64),
        ('Rwatubyaye', 'Average', 'ST', 65),
        ('Emery Nshimiye', 'Average', 'GK', 67),
        ('Abdul Rwatubyaye', 'Defender', 'CB', 70),
        ('Fiston Nsengiyumva', 'Defender', 'CB', 68),
        ('Irakoze Claude', 'Defender', 'LB', 66),
        ('Michel Rusheshangoga', 'Defender', 'RB', 69),
        ('Haruna Niyonzima', 'Average', 'CM', 71),
        ('Yannick Mukunzi', 'Average', 'CM', 69),
        ('Jean Claude Iradukunda', 'Average', 'CM', 67),
        ('Ernest Sugira', 'Good Striker', 'ST', 72),
        ('Meddie Kagere', 'Average', 'ST', 70),
        ('Justin Mico', 'Average', 'LW', 68),
        ('Djuma Niyongabo', 'Average', 'RW', 67),
    ],
    "Saint Kitts and Nevis": [
        ('Jay Lloyd', 'Average', 'GK', 62),
        ('Germaine Hughes', 'Defender', 'LB', 59),
        ('Vinceroy Nelson', 'Defender', 'CB', 60),
        ('Loide Hanslip', 'Defender', 'CB', 59),
        ('Jhan James', 'Defender', 'RB', 58),
        ('Yohannes Mitchum', 'Average', 'CM', 61),
        ('Omari Sterling', 'Average', 'CM', 60),
        ('Rivaldo Clarke', 'Average', 'LW', 62),
        ('Tahir Hanley', 'Average', 'ST', 62),
        ('Javez Ambrose', 'Average', 'RW', 61),
        ('Shaquan Sterling', 'Average', 'ST', 62),
        ('Julani Archibald', 'Average', 'GK', 62),
        ('Jordan Bowery', 'Defender', 'CB', 64),
        ('Lois Maynard', 'Defender', 'CB', 63),
        ('Ethan Bristow', 'Defender', 'LB', 65),
        ('Malique Roberts', 'Defender', 'RB', 60),
        ('Romaine Sawyers', 'Average', 'CM', 66),
        ('Theo Wharton', 'Average', 'CM', 63),
        ('Yohannes Mitchum', 'Average', 'CM', 61),
        ('Harry Panayiotou', 'Good Striker', 'ST', 65),
        ('Tyrese Shade', 'Average', 'ST', 64),
        ('Tiquanny Williams', 'Average', 'LW', 61),
        ('Savi-K Morton', 'Average', 'RW', 58),
    ],
    "Saint Lucia": [
        ('Vincent Alexander', 'Average', 'GK', 57),
        ('Larsen Robinson', 'Defender', 'LB', 54),
        ('André Vest', 'Defender', 'CB', 55),
        ('Emmanuel John', 'Defender', 'CB', 54),
        ('Aaron Gustave', 'Defender', 'RB', 53),
        ('Alvin Thomas', 'Average', 'CM', 56),
        ('Julius James', 'Average', 'CM', 55),
        ('Kendal Leon', 'Average', 'LW', 57),
        ('Steffan John', 'Average', 'ST', 57),
        ('Curtis Williams', 'Average', 'RW', 56),
        ('Owen Jones', 'Average', 'ST', 57),
        ('Blye Giddeon', 'Average', 'GK', 58),
        ('Piers Francis', 'Defender', 'CB', 59),
        ('Zachary Gustave', 'Defender', 'CB', 58),
        ('Emmanuel Joseph', 'Defender', 'LB', 57),
        ('Terell Thomas', 'Defender', 'RB', 63),
        ('Lanoville Emmanuel', 'Average', 'CM', 59),
        ('Othneil Saintil', 'Average', 'CM', 58),
        ('Andrus Remy', 'Average', 'CM', 57),
        ('Karl Vitet', 'Average', 'ST', 60),
        ('Jade National', 'Average', 'ST', 59),
        ('Jason Jean', 'Average', 'LW', 58),
        ('Leon Bapiste', 'Average', 'RW', 57),
    ],
    "Saint Vincent and the Grenadines": [
        ('Kesron Peters', 'Average', 'GK', 56),
        ('Kendall Velox', 'Defender', 'LB', 53),
        ('Donovan James', 'Defender', 'CB', 54),
        ('Garvin Browne', 'Defender', 'CB', 53),
        ('Reginald Richardson', 'Defender', 'RB', 52),
        ('Adrian Forbes', 'Average', 'CM', 55),
        ('Cleon John', 'Average', 'CM', 54),
        ('Darren Hamlet', 'Average', 'LW', 56),
        ('Oalex Anderson', 'Average', 'ST', 56),
        ('Shem Trimming', 'Average', 'RW', 55),
        ('Bob James', 'Average', 'ST', 56),
        ('Kimmarde Squire', 'Average', 'GK', 57),
        ('Dwayne Sandy', 'Defender', 'CB', 58),
        ('Reginald Richards', 'Defender', 'CB', 57),
        ('Kenlyn Leo', 'Defender', 'LB', 56),
        ('Oalex Anderson', 'Defender', 'RB', 59),
        ('Darren Hamlett', 'Average', 'CM', 58),
        ('Adrian Butters', 'Average', 'CM', 57),
        ('Kyle Edwards', 'Average', 'CM', 60),
        ('Gavin James', 'Average', 'ST', 59),
        ('Orick McGee', 'Average', 'ST', 58),
        ('Asanti Hinds', 'Average', 'LW', 57),
        ('Bijaí Murr', 'Average', 'RW', 56),
    ],
    "Samoa": [
        ('Joey Taualii', 'Average', 'GK', 57),
        ('Andrew Setefano', 'Defender', 'LB', 54),
        ('Tino Gutiérrez', 'Defender', 'CB', 55),
        ('Jarrell Sale', 'Defender', 'CB', 54),
        ('Luke Salisbury', 'Defender', 'RB', 53),
        ('Reid Drake', 'Average', 'CM', 56),
        ('Nicky Taalili', 'Average', 'CM', 55),
        ('Lamar Nealon', 'Average', 'LW', 57),
        ('Dilo Faamoana', 'Average', 'ST', 57),
        ('Kai Borthwick', 'Average', 'RW', 56),
        ('Phoenix Paterson', 'Average', 'ST', 57),
        ('Joel Keil', 'Average', 'GK', 52),
        ('Andrew Setefano', 'Defender', 'CB', 53),
        ('Marcus Alimonti', 'Defender', 'CB', 52),
        ('Jarrell Sale', 'Defender', 'LB', 51),
        ('Daunte Edmonds', 'Defender', 'RB', 52),
        ('Diamond Iosefa', 'Average', 'CM', 53),
        ('Nicky Salapu', 'Average', 'CM', 54),
        ('Dallas Olde', 'Average', 'CM', 52),
        ('Dilo Taualai', 'Average', 'ST', 53),
        ('Andy Faamatau', 'Average', 'ST', 52),
        ('Philip Tuioti', 'Average', 'LW', 51),
        ('Ryan Castles', 'Average', 'RW', 50),
    ],
    "San Marino": [
        ('Benedettini', 'Average', 'GK', 39),
        ('Brolli', 'Defender', 'LB', 38),
        ('Rossi', 'Defender', 'CB', 39),
        ("D'Addazio", 'Defender', 'CB', 37),
        ('Golinucci', 'Defender', 'RB', 36),
        ('Lunadei', 'Average', 'CM', 38),
        ('Giaroli', 'Average', 'CM', 37),
        ('Nanni', 'Average', 'LW', 38),
        ('Hirsch', 'Average', 'ST', 39),
        ('Lazzarini', 'Average', 'RW', 37),
        ('Tomassini', 'Average', 'ST', 36),
        ('Elia Benedettini', 'Average', 'GK', 59),
        ('Filippo Fabbri', 'Defender', 'CB', 61),
        ('Cristian Brolli', 'Defender', 'CB', 60),
        ('Luca Censoni', 'Defender', 'LB', 58),
        ('Fabio Vitaioli', 'Defender', 'RB', 59),
        ('Luca Lunadei', 'Average', 'CM', 58),
        ('Giacomo Conti', 'Average', 'CM', 57),
        ('Michael Battistini', 'Average', 'CM', 59),
        ('Filippo Berardi', 'Average', 'ST', 60),
        ('Lorenzo Lazzari', 'Average', 'ST', 58),
        ('Samuel Pancucci', 'Average', 'LW', 57),
        ('Nicola Nanni', 'Average', 'RW', 56),
    ],
    "Sao Tome and Principe": [
        ('Ramos', 'Average', 'GK', 55),
        ('Vieira', 'Defender', 'RB', 52),
        ('Carvalho', 'Defender', 'CB', 53),
        ('Neves', 'Defender', 'CB', 52),
        ('Costa', 'Defender', 'LB', 51),
        ('Leal', 'Average', 'CM', 53),
        ('da Silva', 'Average', 'CM', 52),
        ('Rodrigues', 'Average', 'LW', 52),
        ('Hilario', 'Average', 'ST', 54),
        ('Tavares', 'Average', 'RW', 51),
        ('Jorge', 'Average', 'ST', 53),
        ('Luís Leal', 'Average', 'GK', 63),
        ('João Carlos Silva', 'Defender', 'CB', 64),
        ('Djamilson Bernardo', 'Defender', 'CB', 63),
        ('Roberto Neto', 'Defender', 'LB', 62),
        ('Romário Batalha', 'Defender', 'RB', 63),
        ('Dixão', 'Average', 'CM', 64),
        ('Elvis Seidi', 'Average', 'CM', 63),
        ('Marciano Silva', 'Average', 'CM', 62),
        ('Djeison Gomes', 'Average', 'ST', 65),
        ('Admiro Camara', 'Average', 'ST', 63),
        ('Rivaldo Branco', 'Average', 'LW', 62),
        ('Luís Manuel', 'Average', 'RW', 61),
    ],
    "Saudi Arabia": [
        ('Mohammed Al-Owais', 'Average', 'GK', 72),
        ('Yasser Al-Shahrani', 'Defender', 'LB', 70),
        ('Ali Al-Bulaihi', 'Defender', 'CB', 71),
        ('Abdullah Madu', 'Defender', 'CB', 69),
        ('Sultan Al-Ghanam', 'Defender', 'RB', 70),
        ('Abdullah Otayf', 'Average', 'CM', 71),
        ('Sami Al-Najei', 'Average', 'CM', 70),
        ('Fahad Al-Muwallad', 'Average', 'LW', 72),
        ('Saleh Al-Shehri', 'Average', 'ST', 71),
        ('Nasser Al-Dawsari', 'Average', 'RW', 70),
        ('Abdulrahman Ghareeb', 'Average', 'ST', 72),
        ('Ahmed Al-Kassar', 'Average', 'GK', 72),
        ('Ali Lajami', 'Defender', 'CB', 73),
        ('Muhannad Al-Shanqeeti', 'Defender', 'CB', 72),
        ('Ali Majrashi', 'Defender', 'LB', 71),
        ('Nawaf Boushal', 'Defender', 'RB', 73),
        ('Nasser Al-Dawsari', 'Average', 'CM', 74),
        ('Faisal Al-Ghamdi', 'Average', 'CM', 73),
        ('Musab Al-Juwayr', 'Average', 'CM', 72),
        ('Abdullah Al-Salem', 'Good Striker', 'ST', 72),
        ('Turki Al-Ammar', 'Good Striker', 'ST', 73),
        ('Marwan Al-Sahafi', 'Average', 'LW', 71),
        ('Muhannad Al-Saad', 'Average', 'RW', 70),
    ],
    "Scotland": [
        ('Gunn', 'Average', 'GK', 75),
        ('Robertson', 'Defender', 'LB', 80),
        ('Hanley', 'Defender', 'CB', 75),
        ('Souttar', 'Defender', 'CB', 74),
        ('Patterson', 'Defender', 'RB', 75),
        ('McTominay', 'Average', 'CM', 79),
        ('McGinn', 'Average', 'CM', 80),
        ('Forrest', 'Average', 'LW', 75),
        ('Adams', 'Average', 'ST', 77),
        ('Christie', 'Average', 'RW', 76),
        ('Dykes', 'Average', 'ST', 75),
        ('Liam Kelly', 'GK', 'GK', 76),
        ('John Souttar', 'Defender', 'CB', 78),
        ('Scott McKenna', 'Defender', 'CB', 78),
        ('Aaron Hickey', 'Defender', 'LB', 80),
        ('Anthony Ralston', 'Average', 'RB', 76),
        ('Billy Gilmour', 'Average', 'CM', 80),
        ('John McGinn', 'Elite Midfielder', 'CM', 83),
        ('Lewis Ferguson', 'Average', 'CM', 80),
        ('Che Adams', 'Good Striker', 'ST', 80),
        ('Lawrence Shankland', 'Good Striker', 'ST', 79),
        ('Ben Gannon-Doak', 'Average', 'LW', 78),
        ('Ryan Christie', 'Average', 'RW', 79),
    ],
    "Senegal": [
        ('Edouard Mendy', 'World Class', 'GK', 85),
        ('Sarr', 'Defender', 'RB', 80),
        ('Koulibaly', 'Defender', 'CB', 83),
        ('Kouyate', 'Defender', 'CB', 80),
        ('Cisse', 'Defender', 'LB', 77),
        ('Gueye', 'Elite Midfielder', 'CM', 82),
        ('Koulibaly M', 'Average', 'CM', 78),
        ('Sarr I', 'Average', 'LW', 79),
        ('Dia', 'Good Striker', 'ST', 80),
        ('Mane', 'Good Striker', 'RW', 83),
        ('Ndiaye', 'Average', 'ST', 79),
        ('Mory Diaw', 'Average', 'GK', 72),
        ('Abdoulaye Seck', 'Defender', 'CB', 74),
        ('Mamadou Sarr', 'Defender', 'CB', 72),
        ('Ismail Jakobs', 'Defender', 'LB', 75),
        ('El Hadji Malick Diouf', 'Defender', 'RB', 73),
        ('Pathe Ciss', 'Average', 'CM', 73),
        ('Lamine Camara', 'Elite Midfielder', 'CM', 78),
        ('Habib Diarra', 'Average', 'CM', 73),
        ('Habib Diallo', 'Good Striker', 'ST', 76),
        ('Cherif Ndiaye', 'Good Striker', 'ST', 75),
        ('Cheikh Sabaly', 'Average', 'LW', 72),
        ('Ibrahim Mbaye', 'Average', 'RW', 71),
    ],
    "Serbia": [
        ('Rajković', 'Average', 'GK', 77),
        ('Kostić', 'Defender', 'LB', 78),
        ('Milenković', 'Defender', 'CB', 80),
        ('Pavlović', 'Defender', 'CB', 79),
        ('Veljković', 'Defender', 'RB', 76),
        ('Gudelj', 'Average', 'CM', 77),
        ('Ilić', 'Average', 'CM', 75),
        ('Živković', 'Average', 'LW', 76),
        ('Vlahović', 'Good Striker', 'ST', 81),
        ('Đuričić', 'Average', 'RW', 77),
        ('Jović', 'Average', 'ST', 78),
        ('Predrag Rajković', 'GK', 'GK', 79),
        ('Nikola Milenković', 'Defender', 'CB', 83),
        ('Miloš Veljković', 'Defender', 'CB', 80),
        ('Aleksa Terzić', 'Average', 'LB', 78),
        ('Kosta Nedeljković', 'Average', 'RB', 77),
        ('Saša Lukić', 'Average', 'CM', 80),
        ('Ivan Ilić', 'Average', 'CM', 79),
        ('Lazar Samardžić', 'Average', 'CM', 80),
        ('Dušan Vlahović', 'Elite Midfielder', 'ST', 85),
        ('Luka Jović', 'Good Striker', 'ST', 80),
        ('Andrija Živković', 'Average', 'LW', 79),
        ('Filip Kostić', 'Elite Midfielder', 'RW', 82),
    ],
    "Seychelles": [
        ('Morel', 'Average', 'GK', 54),
        ('Mané', 'Defender', 'RB', 52),
        ('Estico', 'Defender', 'CB', 53),
        ('Hoareau', 'Defender', 'CB', 52),
        ('Barry', 'Defender', 'LB', 51),
        ('Médina', 'Average', 'CM', 53),
        ('Rose', 'Average', 'CM', 52),
        ('Payet', 'Average', 'LW', 52),
        ('Soren', 'Average', 'ST', 55),
        ('Belle', 'Average', 'RW', 51),
        ('Hue', 'Average', 'ST', 53),
        ('Bimbo Freddy', 'Average', 'GK', 62),
        ('Ronny Philo', 'Defender', 'CB', 63),
        ('Nelson Sopha', 'Defender', 'CB', 62),
        ('Alvin Gardiner', 'Defender', 'LB', 61),
        ('Yves Camille', 'Defender', 'RB', 62),
        ('Marcus Maria', 'Average', 'CM', 63),
        ('Wilsen Lebon', 'Average', 'CM', 62),
        ('Jean Louis Raquin', 'Average', 'CM', 61),
        ('Kervin Louis', 'Average', 'ST', 63),
        ('Norbert Naidoo', 'Average', 'ST', 61),
        ('Philip Zialor', 'Average', 'LW', 62),
        ('Charel Ochette', 'Average', 'RW', 61),
    ],
    "Sierra Leone": [
        ('Kamara', 'Average', 'GK', 63),
        ('Conteh', 'Defender', 'RB', 61),
        ('Tengella', 'Defender', 'CB', 62),
        ('Kargbo', 'Defender', 'CB', 61),
        ('Bangura', 'Defender', 'LB', 60),
        ('Kargbo M', 'Average', 'CM', 63),
        ('Foray', 'Average', 'CM', 62),
        ('Kargbo A', 'Average', 'LW', 61),
        ('Kamara M', 'Average', 'ST', 63),
        ('Quee', 'Average', 'RW', 61),
        ('Sesay', 'Average', 'ST', 62),
        ('Ibrahim Sesay', 'Average', 'GK', 68),
        ('Steven Caulker', 'Defender', 'CB', 74),
        ('Kalifa Contré', 'Defender', 'CB', 70),
        ('Emerson', 'Defender', 'LB', 68),
        ('Abdul Conteh', 'Defender', 'RB', 67),
        ('Alhaji Kamara', 'Average', 'CM', 70),
        ('Johnathan Sessay', 'Average', 'CM', 69),
        ('Sulaiman Samura', 'Average', 'CM', 67),
        ('Kei Kamara', 'Good Striker', 'ST', 73),
        ('Mustapha Bundu', 'Average', 'ST', 70),
        ('Augustus Kargbo', 'Average', 'LW', 68),
        ('Saidou Bah', 'Average', 'RW', 67),
    ],
    "Singapore": [
        ('Hassan Sunny', 'Average', 'GK', 64),
        ('Shakir Hamzah', 'Defender', 'LB', 61),
        ('Irfan Fandi', 'Defender', 'CB', 63),
        ('Afiq Yunos', 'Defender', 'CB', 62),
        ('Zulfahmi Arifin', 'Defender', 'RB', 60),
        ('Hariss Harun', 'Average', 'CM', 64),
        ('Shahdan Sulaiman', 'Average', 'CM', 63),
        ('Faris Ramli', 'Average', 'LW', 64),
        ('Ikhsan Fandi', 'Average', 'ST', 64),
        ('Gabriel Quak', 'Average', 'RW', 63),
        ('Adam Swandi', 'Average', 'ST', 64),
        ('Hassan Sunny', 'Average', 'GK', 66),
        ('Irfan Fandi', 'Defender', 'CB', 68),
        ('Shakir Hamzah', 'Defender', 'CB', 67),
        ('Nazrul Nazari', 'Defender', 'LB', 66),
        ('Hami Syahin', 'Defender', 'RB', 67),
        ('Hariss Harun', 'Average', 'CM', 70),
        ('Shahdan Sulaiman', 'Average', 'CM', 69),
        ('Gabriel Quak', 'Average', 'CM', 68),
        ('Faris Ramli', 'Good Striker', 'ST', 70),
        ('Ikhsan Fandi', 'Good Striker', 'ST', 69),
        ('Christopher van Huizen', 'Average', 'LW', 67),
        ('Amy Recha', 'Average', 'RW', 66),
    ],
    "Slovakia": [
        ('Dúbravka', 'Average', 'GK', 72),
        ('Hancko', 'Defender', 'LB', 76),
        ('Škriniar', 'Defender', 'CB', 75),
        ('Šatka', 'Defender', 'CB', 72),
        ('Pekarík', 'Defender', 'RB', 71),
        ('Lobotka', 'Average', 'CM', 74),
        ('Duda', 'Average', 'CM', 75),
        ('Haraslín', 'Average', 'LW', 74),
        ('Boženík', 'Average', 'ST', 72),
        ('Suslov', 'Average', 'RW', 71),
        ('Strelec', 'Average', 'ST', 70),
        ('Dominik Takáč', 'Average', 'GK', 65),
        ('Denis Vavro', 'Defender', 'CB', 72),
        ('Milan Škriniar', 'Average', 'CB', 79),
        ('Dávid Hancko', 'Average', 'LB', 75),
        ('Peter Pekarík', 'Defender', 'RB', 73),
        ('Laszlo Benes', 'Average', 'CM', 71),
        ('Matús Bero', 'Average', 'CM', 68),
        ('Ondrej Duda', 'Average', 'CM', 74),
        ('Robert Mak', 'Average', 'ST', 71),
        ('Robert Polievka', 'Average', 'ST', 66),
        ('Lukáš Haraslín', 'Average', 'LW', 72),
        ('Dávid Duris', 'Average', 'RW', 67),
    ],
    "Slovenia": [
        ('Oblak', 'World Class', 'GK', 85),
        ('Balkovec', 'Defender', 'LB', 70),
        ('Blažič', 'Defender', 'CB', 72),
        ('Bijol', 'Defender', 'CB', 75),
        ('Karničnik', 'Defender', 'RB', 69),
        ('Gnezda Čerin', 'Average', 'CM', 71),
        ('Stojanović', 'Average', 'CM', 70),
        ('Mlakar', 'Average', 'LW', 70),
        ('Šeško', 'Good Striker', 'ST', 76),
        ('Zahović', 'Average', 'RW', 71),
        ('Šporar', 'Average', 'ST', 72),
        ('Igor Vekic', 'Average', 'GK', 63),
        ('Jaka Bijol', 'Defender', 'CB', 77),
        ('Vanja Drkušić', 'Defender', 'CB', 70),
        ('Jure Balkovec', 'Defender', 'LB', 69),
        ('Petar Stojanović', 'Defender', 'RB', 71),
        ('Adam Gnezda Cerin', 'Average', 'CM', 72),
        ('Timi Elšnik', 'Average', 'CM', 68),
        ('Jon Gorenc Stanković', 'Average', 'CM', 67),
        ('Žan Celar', 'Average', 'ST', 69),
        ('Luk Zahović', 'Average', 'ST', 66),
        ('Andraž Šporar', 'Average', 'LW', 70),
        ('Miha Zajc', 'Average', 'RW', 71),
    ],
    "Solomon Islands": [
        ('Mention Waimaro', 'Average', 'GK', 58),
        ('Fred Sakakini', 'Defender', 'LB', 55),
        ('George Nganga', 'Defender', 'CB', 56),
        ('Hudson Lamo', 'Defender', 'CB', 55),
        ('Lency Lolo', 'Defender', 'RB', 54),
        ('Michel Niulaé', 'Average', 'CM', 57),
        ('Joachim Waroi', 'Average', 'CM', 56),
        ('Atkin Kaua', 'Average', 'LW', 58),
        ('Ben Fox', 'Average', 'ST', 58),
        ('Marlon Sala', 'Average', 'RW', 57),
        ('David Browne', 'Average', 'ST', 58),
        ('Philip Mango', 'Average', 'GK', 56),
        ('David Browne', 'Defender', 'CB', 57),
        ('Fred Hickson', 'Defender', 'CB', 55),
        ('John Aiolupa', 'Defender', 'LB', 54),
        ('Morley Billy', 'Defender', 'RB', 55),
        ("Micah Lea'alafa", 'Average', 'CM', 57),
        ('Atkin Kaua', 'Average', 'CM', 56),
        ('Raymond Rerea', 'Average', 'CM', 55),
        ('Benjamin Totori', 'Good Striker', 'ST', 59),
        ("Lea'Manuel Toata", 'Average', 'ST', 57),
        ('Gerald Feni', 'Average', 'LW', 56),
        ('Judd Molea', 'Average', 'RW', 55),
    ],
    "Somalia": [
        ('Warsame', 'Average', 'GK', 57),
        ('Abdi', 'Defender', 'RB', 55),
        ('Hassan A', 'Defender', 'CB', 56),
        ('Ahmed', 'Defender', 'CB', 55),
        ('Omar', 'Defender', 'LB', 54),
        ('Hussein', 'Average', 'CM', 56),
        ('Ali M', 'Average', 'CM', 55),
        ('Farah', 'Average', 'LW', 55),
        ('Osman', 'Average', 'ST', 57),
        ('Ismail', 'Average', 'RW', 54),
        ('Mohamed', 'Average', 'ST', 56),
        ('Abdirahman Yusuf', 'Average', 'GK', 63),
        ('Abdifitah Abdi', 'Defender', 'CB', 62),
        ('Mohamed Hassan', 'Defender', 'CB', 63),
        ('Abdirahman Abdullahi', 'Defender', 'LB', 61),
        ('Ali Hussein', 'Defender', 'RB', 62),
        ('Mohamed Ali', 'Average', 'CM', 63),
        ('Abdi Ahmed', 'Average', 'CM', 62),
        ('Yusuf Muhidin', 'Average', 'CM', 61),
        ('Abdirahman Hassan', 'Average', 'ST', 64),
        ('Faisal Ahmed', 'Average', 'ST', 62),
        ('Abdi Rashid', 'Average', 'LW', 61),
        ('Ahmed Abdi', 'Average', 'RW', 62),
    ],
    "South Africa": [
        ('Ronwen Williams', 'Average', 'GK', 75),
        ('Mobbie', 'Defender', 'RB', 72),
        ('Mvala', 'Defender', 'CB', 73),
        ('Xulu', 'Defender', 'CB', 72),
        ('Modiba', 'Defender', 'LB', 71),
        ('Zwane', 'Average', 'CM', 74),
        ('Mokoena', 'Average', 'CM', 73),
        ('Pule', 'Average', 'LW', 72),
        ('Tau', 'Good Striker', 'ST', 76),
        ('Mabasa', 'Average', 'RW', 71),
        ('Luther Singh', 'Average', 'ST', 73),
        ('Sipho Chaine', 'Average', 'GK', 70),
        ('Mbekezeli Mbokazi', 'Defender', 'CB', 71),
        ('Nkosinathi Sibisi', 'Defender', 'CB', 73),
        ('Aubrey Modiba', 'Defender', 'LB', 74),
        ('Khuliso Mudau', 'Defender', 'RB', 73),
        ('Sphephelo Sithole', 'Average', 'CM', 72),
        ('Thalente Mbatha', 'Average', 'CM', 70),
        ('Sipho Mbule', 'Average', 'CM', 73),
        ('Evidence Makgopa', 'Good Striker', 'ST', 74),
        ('Mohau Nkota', 'Average', 'ST', 71),
        ('Tshepang Moremi', 'Average', 'LW', 70),
        ('Elias Mokwana', 'Average', 'RW', 72),
    ],
    "South Korea": [
        ('Jo Hyeon-woo', 'Average', 'GK', 78),
        ('Kim Jin-su', 'Defender', 'LB', 75),
        ('Kim Min-jae', 'Defender', 'CB', 81),
        ('Jeong Seung-hyeon', 'Defender', 'CB', 76),
        ('Lee Yong', 'Defender', 'RB', 74),
        ('Hwang In-beom', 'Average', 'CM', 79),
        ('Hong Chul', 'Average', 'CM', 76),
        ('Hwang Hee-chan', 'Average', 'LW', 78),
        ('Cho Gue-sung', 'Average', 'ST', 77),
        ('Son Heung-min', 'Good Striker', 'RW', 87),
        ('Lee Kang-in', 'Good Striker', 'ST', 82),
        ('Cho Hyun-woo', 'Average', 'GK', 75),
        ('Kim Ju-sung', 'Defender', 'CB', 71),
        ('Choi Joon', 'Defender', 'CB', 70),
        ('Lee Tae-seok', 'Defender', 'LB', 72),
        ('Hwang Jae-won', 'Defender', 'RB', 71),
        ('Kim Jin-gyu', 'Average', 'CM', 73),
        ('Park Jin-seop', 'Average', 'CM', 72),
        ('Won Doo-jae', 'Average', 'CM', 71),
        ('Oh Se-hoon', 'Good Striker', 'ST', 73),
        ('Jeon Jin-woo', 'Good Striker', 'ST', 74),
        ('Moon Sun-min', 'Average', 'LW', 73),
        ('Yang Hyun-joon', 'Average', 'RW', 74),
    ],
    "South Sudan": [
        ('Jama', 'Average', 'GK', 51),
        ('Kuol', 'Defender', 'RB', 49),
        ('Laku', 'Defender', 'CB', 50),
        ('Gatkuoth', 'Defender', 'CB', 49),
        ('Abdullah', 'Defender', 'LB', 48),
        ('Kori', 'Average', 'CM', 50),
        ('Thompson', 'Average', 'CM', 49),
        ('Bekaki', 'Average', 'LW', 49),
        ('Sebit', 'Average', 'ST', 51),
        ('Moga', 'Average', 'RW', 48),
        ('Peter', 'Average', 'ST', 50),
        ('Juma Jenaro', 'Average', 'GK', 63),
        ('William Gata', 'Defender', 'CB', 64),
        ('James Moga', 'Defender', 'CB', 65),
        ('Khamis Leyano', 'Defender', 'LB', 62),
        ('Peter Chol', 'Defender', 'RB', 63),
        ('Thomas Jacob', 'Average', 'CM', 64),
        ('Dominic Abui Pretino', 'Average', 'CM', 63),
        ('Alfred Lado', 'Average', 'CM', 62),
        ('David Omot Sebit', 'Good Striker', 'ST', 67),
        ('Christopher Wai', 'Average', 'ST', 63),
        ('Mustafa Giir', 'Average', 'LW', 62),
        ('Philip Aran', 'Average', 'RW', 61),
    ],
    "Spain": [
        ('Unai Simón', 'World Class', 'GK', 86),
        ('Cucurella', 'Defender', 'LB', 83),
        ('Le Normand', 'Defender', 'CB', 83),
        ('Laporte', 'Defender', 'CB', 84),
        ('Carvajal', 'Defender', 'RB', 85),
        ('Rodri', 'Elite Midfielder', 'CM', 91),
        ('Pedri', 'Elite Midfielder', 'CM', 88),
        ('Yamal', 'Good Striker', 'LW', 87),
        ('Morata', 'Good Striker', 'ST', 82),
        ('N. Williams', 'Good Striker', 'RW', 84),
        ('Olmo', 'Good Striker', 'ST', 84),
        ('Álex Remiro', 'GK', 'GK', 83),
        ('Dani Vivian', 'Defender', 'CB', 83),
        ('Dean Huijsen', 'Average', 'CB', 78),
        ('Marc Cucurella', 'Defender', 'LB', 83),
        ('Pedro Porro', 'Defender', 'RB', 84),
        ('Mikel Merino', 'Elite Midfielder', 'CM', 85),
        ('Fermín López', 'Elite Midfielder', 'CM', 86),
        ('Gavi', 'Elite Midfielder', 'CM', 86),
        ('Álvaro Morata', 'Good Striker', 'ST', 83),
        ('Ferran Torres', 'Good Striker', 'ST', 83),
        ('Álex Baena', 'Good Striker', 'LW', 83),
        ('Yéremy Pino', 'Good Striker', 'RW', 83),
    ],
    "Sri Lanka": [
        ('Sujan Perera', 'Average', 'GK', 58),
        ('Chathura Maduranga', 'Defender', 'LB', 55),
        ('Nadika Perera', 'Defender', 'CB', 56),
        ('Chathuranga de Silva', 'Defender', 'CB', 55),
        ('Harsha Fernando', 'Defender', 'RB', 54),
        ('Nipun Adikari', 'Average', 'CM', 57),
        ('Kasun Jayasuriya', 'Average', 'CM', 56),
        ('Fazal Reza', 'Average', 'LW', 58),
        ('Kosala Katpitiya', 'Average', 'ST', 58),
        ('Danushka Madushanka', 'Average', 'RW', 57),
        ('Sudharshan Nithiyanantha', 'Average', 'ST', 58),
        ('Sujan Perera', 'Average', 'GK', 60),
        ('Danushka Madushanka', 'Defender', 'CB', 60),
        ('Charitha Rathnayake', 'Defender', 'CB', 59),
        ('Nipun Hemantha', 'Defender', 'LB', 59),
        ('Rifkhan Mohamed', 'Defender', 'RB', 60),
        ('Chathura Maduranga', 'Average', 'CM', 61),
        ('Kavindu Ishan', 'Average', 'CM', 60),
        ('Sammuel Ajith Perera', 'Average', 'CM', 59),
        ('Fazal Mohamed', 'Good Striker', 'ST', 63),
        ('Izhar Mohamed', 'Good Striker', 'ST', 62),
        ('Waseem Razeek', 'Average', 'LW', 61),
        ('Kavishka Anjula', 'Average', 'RW', 60),
    ],
    "Sudan": [
        ('Mustafa', 'Average', 'GK', 68),
        ('Al-Nour', 'Defender', 'RB', 66),
        ('Agab', 'Defender', 'CB', 67),
        ('Al-Rashid', 'Defender', 'CB', 66),
        ('Saeed', 'Defender', 'LB', 64),
        ('Khair', 'Average', 'CM', 67),
        ('Al-Haj', 'Average', 'CM', 66),
        ('Abdalla', 'Average', 'LW', 66),
        ('Girglani', 'Average', 'ST', 67),
        ('Eisa', 'Average', 'RW', 65),
        ('Abdelrahman', 'Average', 'ST', 66),
        ('Abdelaziz Adam', 'Average', 'GK', 67),
        ('Rami Kabalenga', 'Defender', 'CB', 70),
        ('Borha Babiker', 'Defender', 'CB', 69),
        ('Al-Rashed Ahmed', 'Defender', 'LB', 67),
        ('Hafez Tirfah', 'Defender', 'RB', 68),
        ('Ali Abu Eshrein', 'Average', 'CM', 70),
        ('Waleed El Tayeb', 'Average', 'CM', 69),
        ('Abdelrahman Omaguer', 'Average', 'CM', 68),
        ('Nasr Eldin El Shigail', 'Good Striker', 'ST', 72),
        ('Muhammed Abdelrahman', 'Average', 'ST', 68),
        ('Abdelrahman Yagoub', 'Average', 'LW', 69),
        ('Mustafa Karshoum', 'Average', 'RW', 67),
    ],
    "Suriname": [
        ('Warner Hahn', 'Average', 'GK', 58),
        ('Giovanni Korte', 'Defender', 'LB', 55),
        ('Damilone Dankerlui', 'Defender', 'CB', 56),
        ('Ryan Donk', 'Defender', 'CB', 57),
        ('Shaquille Pinas', 'Defender', 'RB', 55),
        ('Ryan Koolhof', 'Average', 'CM', 57),
        ('Kenneth Paal', 'Average', 'CM', 56),
        ('Floris Danjuma', 'Average', 'LW', 58),
        ('Charlon Visch', 'Average', 'ST', 58),
        ('Ivenzo Comvalius', 'Average', 'RW', 57),
        ('Nigel Hasselbaink', 'Average', 'ST', 58),
        ('Warner Hahn', 'Average', 'GK', 68),
        ('Damilón Dankerlui', 'Defender', 'CB', 65),
        ('Ryan Donk', 'Defender', 'CB', 70),
        ('Giovanni Korte', 'Defender', 'LB', 64),
        ('Shaquille Pinas', 'Defender', 'RB', 66),
        ('Rolieny Bonevacia', 'Average', 'CM', 65),
        ('Anfernee Dijksteel', 'Average', 'CM', 67),
        ('Lidon Kuhlin', 'Average', 'CM', 63),
        ('Sheraldo Becker', 'Good Striker', 'ST', 72),
        ('Rigino Cicilia', 'Average', 'ST', 66),
        ('Florian Jozefzoon', 'Average', 'LW', 67),
        ('Ivenzo Comvalius', 'Average', 'RW', 64),
    ],
    "Sweden": [
        ('Olsen', 'Average', 'GK', 77),
        ('Augustinsson', 'Defender', 'LB', 76),
        ('Lindelöf', 'Defender', 'CB', 79),
        ('Nilsson', 'Defender', 'CB', 75),
        ('Krafth', 'Defender', 'RB', 74),
        ('Karlström', 'Average', 'CM', 75),
        ('Svanberg', 'Average', 'CM', 76),
        ('Elanga', 'Average', 'LW', 77),
        ('Isak', 'Good Striker', 'ST', 80),
        ('Kulusevski', 'Good Striker', 'RW', 79),
        ('Gyökeres', 'Good Striker', 'ST', 80),
        ('Robin Olsen', 'GK', 'GK', 78),
        ('Isak Hien', 'Defender', 'CB', 79),
        ('Viktor Nilsson Lindelöf', 'Defender', 'CB', 80),
        ('Ludwig Augustinsson', 'Defender', 'LB', 79),
        ('Emil Krafth', 'Defender', 'RB', 78),
        ('Jens Cajuste', 'Average', 'CM', 78),
        ('Albin Ekdal', 'Average', 'CM', 77),
        ('Dejan Kulusevski', 'Elite Midfielder', 'CM', 86),
        ('Alexander Isak', 'Elite Midfielder', 'ST', 88),
        ('Viktor Gyökeres', 'Elite Midfielder', 'ST', 87),
        ('Emil Forsberg', 'Average', 'LW', 80),
        ('Robin Quaison', 'Average', 'RW', 76),
    ],
    "Switzerland": [
        ('Sommer', 'Average', 'GK', 81),
        ('Rodríguez', 'Defender', 'LB', 79),
        ('Akanji', 'Defender', 'CB', 82),
        ('Elvedi', 'Defender', 'CB', 78),
        ('Widmer', 'Defender', 'RB', 77),
        ('Xhaka', 'Elite Midfielder', 'CM', 82),
        ('Freuler', 'Average', 'CM', 79),
        ('Vargas', 'Average', 'LW', 77),
        ('Embolo', 'Good Striker', 'ST', 80),
        ('Shaqiri', 'Average', 'RW', 79),
        ('Okafor', 'Average', 'ST', 78),
        ('Yann Sommer', 'GK', 'GK', 84),
        ('Ricardo Rodriguez', 'Defender', 'CB', 81),
        ('Manuel Akanji', 'Defender', 'CB', 85),
        ('Luca Zuffi', 'Defender', 'LB', 77),
        ('Kevin Mbabu', 'Defender', 'RB', 80),
        ('Remo Freuler', 'Elite Midfielder', 'CM', 83),
        ('Michel Aebischer', 'Average', 'CM', 79),
        ('Granit Xhaka', 'Elite Midfielder', 'CM', 87),
        ('Embolo', 'Good Striker', 'ST', 82),
        ('Haris Seferović', 'Good Striker', 'ST', 80),
        ('Rubén Vargas', 'Good Striker', 'LW', 81),
        ('Dan Ndoye', 'Good Striker', 'RW', 80),
    ],
    "Syria": [
        ('Ibrahim Alma', 'Average', 'GK', 70),
        ('Ahmad Al Saleh', 'Defender', 'LB', 68),
        ('Muayad Al Khouja', 'Defender', 'CB', 69),
        ('Hussein Jwayed', 'Defender', 'CB', 68),
        ('Abdul Rahman Wei', 'Defender', 'RB', 67),
        ('Ahmad Ashkar', 'Average', 'CM', 69),
        ('Samir Al Selmo', 'Average', 'CM', 68),
        ('Omar Kharbin', 'Average', 'LW', 70),
        ('Firas Al Khatib', 'Average', 'ST', 70),
        ('Mahmoud Al Mawas', 'Average', 'RW', 69),
        ('Mardik Mardikian', 'Average', 'ST', 70),
        ('Talal Hawsa', 'Average', 'GK', 67),
        ('Ahmad Al-Khallef', 'Defender', 'CB', 68),
        ('Muayad Al-Hussein', 'Defender', 'CB', 69),
        ('Saad Al Mohamad', 'Defender', 'LB', 68),
        ('Omar Al Somah', 'Defender', 'RB', 67),
        ('Thaer Krouma', 'Average', 'CM', 69),
        ('Amro Jenyat', 'Average', 'CM', 70),
        ('Khaled Al-Ghanam', 'Average', 'CM', 68),
        ('Omar Khrbin', 'Good Striker', 'ST', 72),
        ('Alaa Al Dali', 'Good Striker', 'ST', 70),
        ('Firas Al Khatib', 'Average', 'LW', 69),
        ('Mahmoud Al-Mawas', 'Average', 'RW', 71),
    ],
    "Tahiti": [
        ('Teave Teamotuaitau', 'Average', 'GK', 58),
        ('Taumihau Tiahura', 'Defender', 'LB', 55),
        ('Tevita Pukauki', 'Defender', 'CB', 56),
        ('Yohann Tihoni', 'Defender', 'CB', 55),
        ('Tetimaroa Atani', 'Defender', 'RB', 54),
        ('Shamir Boublur', 'Average', 'CM', 57),
        ('Rooarii Tevari', 'Average', 'CM', 56),
        ('Teaonui Tehau', 'Average', 'LW', 58),
        ('Alvin Tehau', 'Average', 'ST', 58),
        ('Jonathan Tehau', 'Average', 'RW', 57),
        ('Heirauarii Salem', 'Average', 'ST', 58),
        ('Xavier Samin', 'Average', 'GK', 56),
        ('Tamatoa Tetauira', 'Defender', 'CB', 55),
        ('Alfred Atonio', 'Defender', 'CB', 54),
        ('Teaonui Tehau', 'Defender', 'LB', 56),
        ('Yohann Tihoni', 'Defender', 'RB', 55),
        ('Stéphane Faatiarau', 'Average', 'CM', 57),
        ('Hiro Poroiae', 'Average', 'CM', 56),
        ('Raiamanui Tehau', 'Average', 'CM', 55),
        ('Teaonui Tehau', 'Good Striker', 'ST', 58),
        ('Rooarii Tevae', 'Average', 'ST', 56),
        ('Shalom Lili', 'Average', 'LW', 55),
        ('Matatia Paama', 'Average', 'RW', 54),
    ],
    "Tajikistan": [
        ('Daler Barotov', 'Average', 'GK', 60),
        ('Akhtam Nazarov', 'Defender', 'LB', 57),
        ('Zoir Juraboev', 'Defender', 'CB', 58),
        ('Alisher Dzhalilov', 'Defender', 'CB', 57),
        ('Samad Shohzoda', 'Defender', 'RB', 56),
        ('Faridun Sharipov', 'Average', 'CM', 58),
        ('Barno Shodmonova', 'Average', 'CM', 57),
        ('Alisher Dzhalilov', 'Average', 'LW', 59),
        ('Manuchekhr Dzhalilov', 'Average', 'ST', 60),
        ('Sherzod Makhmudov', 'Average', 'RW', 58),
        ('Ekhson Pandzhshanbe', 'Average', 'ST', 60),
        ('Rustam Yatimov', 'Average', 'GK', 68),
        ('Zoir Dzuraboyev', 'Defender', 'CB', 67),
        ('Akbar Barotov', 'Defender', 'CB', 66),
        ('Siyovush Asrorov', 'Defender', 'LB', 67),
        ('Farridun Alijonov', 'Defender', 'RB', 66),
        ('Amirbek Juraboev', 'Average', 'CM', 69),
        ('Umarjon Sharipov', 'Average', 'CM', 68),
        ('Komron Tursunov', 'Average', 'CM', 70),
        ('Sherzod Temirov', 'Good Striker', 'ST', 70),
        ('Shahrom Samiev', 'Good Striker', 'ST', 71),
        ('Daler Yodgorov', 'Average', 'LW', 67),
        ('Alisher Jalilov', 'Average', 'RW', 68),
    ],
    "Tanzania": [
        ('Manula', 'Average', 'GK', 67),
        ('Hussein', 'Defender', 'RB', 65),
        ('Kamuli', 'Defender', 'CB', 66),
        ('Nyoni', 'Defender', 'CB', 64),
        ('Mkwambe', 'Defender', 'LB', 63),
        ('Moussa', 'Average', 'CM', 66),
        ('Salum', 'Average', 'CM', 65),
        ('Msuva', 'Average', 'LW', 67),
        ('Samatta', 'Good Striker', 'ST', 71),
        ('John Bocco', 'Average', 'RW', 64),
        ('Sarpong', 'Average', 'ST', 65),
        ('Alfred Luuis', 'Average', 'GK', 68),
        ('Dickson Job', 'Defender', 'CB', 70),
        ('Kibwana Shomari', 'Defender', 'CB', 69),
        ('Lusajo Mwaikenda', 'Defender', 'LB', 68),
        ('Mohamed Hussein', 'Defender', 'RB', 71),
        ('Feisal Salum', 'Average', 'CM', 71),
        ('Novatus Miroshi', 'Average', 'CM', 70),
        ('Pascal Msindo', 'Average', 'CM', 69),
        ('Ally Samatta', 'Good Striker', 'ST', 74),
        ('John Bocco', 'Average', 'ST', 70),
        ('Simon Msuva', 'Average', 'LW', 72),
        ('Kibu Dennis', 'Average', 'RW', 69),
    ],
    "Thailand": [
        ('Chatchai Budprom', 'Average', 'GK', 67),
        ('Theerathon Bunmathan', 'Defender', 'LB', 65),
        ('Pansa Hemviboon', 'Defender', 'CB', 66),
        ('Tanaboon Kesarat', 'Defender', 'CB', 65),
        ('Narubadin Weerawatnodom', 'Defender', 'RB', 64),
        ('Chanathip Songkrasin', 'Average', 'CM', 67),
        ('Sarach Yooyen', 'Average', 'CM', 66),
        ('Suphanat Mueanta', 'Average', 'LW', 67),
        ('Teerasil Dangda', 'Average', 'ST', 67),
        ('Bodin Phala', 'Average', 'RW', 66),
        ('Adisak Kraisorn', 'Average', 'ST', 67),
        ('Kritsawat Kongdilok', 'Average', 'GK', 70),
        ('Suriya Singmai', 'Defender', 'CB', 71),
        ('Kritsana Daokhamkaew', 'Defender', 'CB', 70),
        ('Theerathon Bunmathan', 'Defender', 'LB', 75),
        ('Sasalak Haiprakhon', 'Defender', 'RB', 73),
        ('Thitiphan Puangchan', 'Average', 'CM', 74),
        ('Sumanya Purisai', 'Average', 'CM', 71),
        ('Peeradol Chamratsamee', 'Average', 'CM', 72),
        ('Suphanat Mueanta', 'Good Striker', 'ST', 74),
        ('Teerasil Dangda', 'Good Striker', 'ST', 73),
        ('Supachok Sarachat', 'Average', 'LW', 73),
        ('Ekanit Panya', 'Average', 'RW', 72),
    ],
    "Timor-Leste": [
        ('Junildo da Costa', 'Average', 'GK', 51),
        ('Nidio Ricarte', 'Defender', 'LB', 48),
        ('Rangel', 'Defender', 'CB', 49),
        ('Mouzinho', 'Defender', 'CB', 48),
        ('Aribindo Guterres', 'Defender', 'RB', 47),
        ('Olegario Banuve', 'Average', 'CM', 50),
        ('Gustavo de Sousa', 'Average', 'CM', 49),
        ('Henrique Wilson', 'Average', 'LW', 51),
        ('Rufino Walter', 'Average', 'ST', 51),
        ('Fernando de Costa', 'Average', 'RW', 50),
        ('Joao Pedro', 'Average', 'ST', 51),
        ('Ari', 'Average', 'GK', 57),
        ('Rangel', 'Defender', 'CB', 58),
        ('Mouzinho', 'Defender', 'CB', 59),
        ('Filomeno', 'Defender', 'LB', 57),
        ('Olivio', 'Defender', 'RB', 57),
        ('Zenivio', 'Average', 'CM', 59),
        ('Januario', 'Average', 'CM', 58),
        ('Gali Freitas', 'Average', 'CM', 60),
        ('Matheus', 'Good Striker', 'ST', 61),
        ('Henrique', 'Good Striker', 'ST', 60),
        ('Juwel', 'Average', 'LW', 58),
        ('Egas', 'Average', 'RW', 57),
    ],
    "Togo": [
        ('Barcola', 'Average', 'GK', 68),
        ('Adebayor', 'Defender', 'RB', 65),
        ('Djene Dakonam', 'Defender', 'CB', 72),
        ('Goumaneh', 'Defender', 'CB', 66),
        ('Agbozo', 'Defender', 'LB', 64),
        ('Alo-Ogou', 'Average', 'CM', 66),
        ('Kouamé', 'Average', 'CM', 65),
        ('Denkey', 'Good Striker', 'LW', 71),
        ('Efite', 'Average', 'ST', 66),
        ('Ploto', 'Average', 'RW', 64),
        ('Agbeko', 'Average', 'ST', 65),
        ('Mamoudou Kerim', 'Average', 'GK', 69),
        ('Djené Dakonam', 'Defender', 'CB', 76),
        ('Simon Agoumda', 'Defender', 'CB', 68),
        ('Lalawélé Atakora', 'Defender', 'LB', 69),
        ('Moustapha Samassa', 'Defender', 'RB', 67),
        ('Alhassan Musah', 'Average', 'CM', 69),
        ('Denis Ananga', 'Average', 'CM', 68),
        ('Gabadinho Mhango', 'Average', 'CM', 70),
        ('Kévin Denkey', 'Good Striker', 'ST', 76),
        ('Euloge Placca', 'Average', 'ST', 69),
        ('Gnounou Mouelhi', 'Average', 'LW', 67),
        ('Yannick Boloko', 'Average', 'RW', 68),
    ],
    "Tonga": [
        ('Mahe Moala', 'Average', 'GK', 56),
        ('Timote Maamaaloafi', 'Defender', 'LB', 53),
        ('Hemaloto Polovili', 'Defender', 'CB', 54),
        ('Jason Kautai', 'Defender', 'CB', 53),
        ('Liame Teu', 'Defender', 'RB', 52),
        ('Solomon Anisi', 'Average', 'CM', 55),
        ('Viliami Tongoi', 'Average', 'CM', 54),
        ('Laulea Taliauli', 'Average', 'LW', 56),
        ('Kostas Barbarouses', 'Average', 'ST', 56),
        ('Unaloto Feaunati', 'Average', 'RW', 55),
        ('Chris Merlo', 'Average', 'ST', 56),
        ('Fine Taufa', 'Average', 'GK', 51),
        ('Jason Cacace', 'Defender', 'CB', 52),
        ('Kamate Taufa', 'Defender', 'CB', 51),
        ('Sione Uhatafe', 'Defender', 'LB', 50),
        ('Laulea Taufa', 'Defender', 'RB', 51),
        ('Sione Tuipulotu', 'Average', 'CM', 52),
        ('Hemaloto Polovili', 'Average', 'CM', 51),
        ('Kakasi Katoa', 'Average', 'CM', 50),
        ('Chris Katembe', 'Average', 'ST', 52),
        ('Koloa Tua', 'Average', 'ST', 51),
        ('Timote Maamaaloa', 'Average', 'LW', 50),
        ('Solomone Katoa', 'Average', 'RW', 49),
    ],
    "Trinidad and Tobago": [
        ('Marvin Phillip', 'Average', 'GK', 69),
        ('Alvin Jones', 'Defender', 'LB', 66),
        ('Justin Gonzalez', 'Defender', 'CB', 67),
        ('Mekeil Williams', 'Defender', 'CB', 66),
        ('Kareem Freitas', 'Defender', 'RB', 65),
        ('Khaleem Hyland', 'Average', 'CM', 68),
        ('Duane Muckette', 'Average', 'CM', 67),
        ('Kevin Molino', 'Average', 'LW', 69),
        ('Levi Garcia', 'Average', 'ST', 69),
        ('Jomal Williams', 'Average', 'RW', 68),
        ('Keston Julien', 'Average', 'ST', 69),
        ('Marvin Phillip', 'Average', 'GK', 66),
        ('Robert Primus', 'Defender', 'CB', 65),
        ('Neveal Hackshaw', 'Defender', 'CB', 64),
        ('Keston Julien', 'Defender', 'LB', 63),
        ('Alvin Jones', 'Defender', 'RB', 65),
        ('Kevin Molino', 'Average', 'CM', 68),
        ('Dustin Walters', 'Average', 'CM', 64),
        ('Andre Rampersad', 'Average', 'CM', 63),
        ('Levi Garcia', 'Good Striker', 'ST', 72),
        ('Joshua Wyke', 'Average', 'ST', 63),
        ('Real Gill', 'Average', 'LW', 64),
        ('Triston Hodge', 'Average', 'RW', 62),
    ],
    "Tunisia": [
        ('Ben Said', 'Average', 'GK', 76),
        ('Khenissi', 'Defender', 'RB', 73),
        ('Dridi', 'Defender', 'CB', 74),
        ('Márcio', 'Defender', 'CB', 73),
        ('Abdi', 'Defender', 'LB', 72),
        ('Skhiri', 'Elite Midfielder', 'CM', 77),
        ('Laïdouni', 'Average', 'CM', 75),
        ('Msakni', 'Good Striker', 'LW', 78),
        ('Jaziri', 'Average', 'ST', 74),
        ('Sliti', 'Average', 'RW', 75),
        ('Khazri', 'Good Striker', 'ST', 77),
        ('Bechir Ben Said', 'Average', 'GK', 71),
        ('Dylan Bronn', 'Defender', 'CB', 74),
        ('Nader Ghandri', 'Defender', 'CB', 72),
        ('Ali Maaloul', 'Defender', 'LB', 75),
        ('Yan Valery', 'Defender', 'RB', 74),
        ('Houceme Tka', 'Average', 'CM', 70),
        ('Mohamed Haj Mahmoud', 'Average', 'CM', 71),
        ('Naim Sliti', 'Average', 'CM', 73),
        ('Seifeddine Jaziri', 'Good Striker', 'ST', 74),
        ('Hazem Mastouri', 'Average', 'ST', 70),
        ('Elias Achouri', 'Good Striker', 'LW', 76),
        ('Elias Saad', 'Average', 'RW', 73),
    ],
    "Turkey": [
        ('Çakır', 'Average', 'GK', 74),
        ('Kadıoğlu', 'Defender', 'LB', 75),
        ('Çetin', 'Defender', 'CB', 75),
        ('Ayhan', 'Defender', 'CB', 74),
        ('Müldür', 'Defender', 'RB', 73),
        ('Özcan', 'Average', 'CM', 75),
        ('Kökçü', 'Average', 'CM', 77),
        ('Yılmaz', 'Average', 'LW', 76),
        ('Ünder', 'Average', 'ST', 75),
        ('Aktürkoğlu', 'Average', 'RW', 77),
        ('Tosun', 'Average', 'ST', 74),
        ('Mert Günok', 'GK', 'GK', 81),
        ('Merih Demiral', 'Defender', 'CB', 81),
        ('Abdülkerim Bardakcı', 'Defender', 'CB', 80),
        ('Eren Elmalı', 'Average', 'LB', 78),
        ('Zeki Çelik', 'Defender', 'RB', 80),
        ('Salih Özcan', 'Average', 'CM', 79),
        ('İsmail Yüksek', 'Average', 'CM', 79),
        ('Orkun Kökçü', 'Elite Midfielder', 'CM', 84),
        ('Deniz Gül', 'Average', 'ST', 76),
        ('Barış Alper Yılmaz', 'Good Striker', 'ST', 82),
        ('Yunus Akgün', 'Good Striker', 'LW', 81),
        ('İrfan Can Kahveci', 'Good Striker', 'RW', 81),
    ],
    "Turkmenistan": [
        ('Rashid Babayev', 'Average', 'GK', 67),
        ('Mekan Arazmedov', 'Defender', 'LB', 64),
        ('Bayramberdi Sarjayev', 'Defender', 'CB', 65),
        ('Ahmet Atayev', 'Defender', 'CB', 64),
        ('Zafar Babajanov', 'Defender', 'RB', 63),
        ('Ruslan Mingazov', 'Average', 'CM', 66),
        ('Serdar Geldiyev', 'Average', 'CM', 65),
        ('Dovletyar Durdyev', 'Average', 'LW', 67),
        ('Myrat Annayev', 'Average', 'ST', 67),
        ('Altymyrat Annadurdyyev', 'Average', 'RW', 66),
        ('Maksatmyrat Orazmyradov', 'Average', 'ST', 67),
        ('Mekan Aparshev', 'Average', 'GK', 65),
        ('Gurgen Babajanov', 'Defender', 'CB', 66),
        ('Mekan Nasyrov', 'Defender', 'CB', 65),
        ('Shohrat Soyunov', 'Defender', 'LB', 64),
        ('Abbas Tashmuhammedov', 'Defender', 'RB', 65),
        ('Begench Annageldiyev', 'Average', 'CM', 67),
        ('Ahmet Atayev', 'Average', 'CM', 68),
        ('Merdan Annaurdyev', 'Average', 'CM', 66),
        ('Arslanmyrat Amanov', 'Good Striker', 'ST', 69),
        ('Durdy Muradov', 'Good Striker', 'ST', 67),
        ('Umijan Astanov', 'Average', 'LW', 65),
        ('Selim Nurmuradov', 'Average', 'RW', 66),
    ],
    "Turks and Caicos Islands": [
        ('Takim Williams', 'Average', 'GK', 53),
        ('Peter Haughton', 'Defender', 'LB', 50),
        ('Billy Forbes', 'Defender', 'CB', 51),
        ('Christopher Malet', 'Defender', 'CB', 50),
        ('Sam Johnson', 'Defender', 'RB', 49),
        ('Donna Gonsalves', 'Average', 'CM', 52),
        ('James Weinberger', 'Average', 'CM', 51),
        ('Steevens Joseph', 'Average', 'LW', 53),
        ('Willard Pierre', 'Average', 'ST', 53),
        ('Kem Hall', 'Average', 'RW', 52),
        ('Franzl Lang', 'Average', 'ST', 53),
        ('Bench Player 1', 'Average', 'GK', 47),
        ('Bench Player 2', 'Defender', 'CB', 49),
        ('Bench Player 3', 'Defender', 'CB', 48),
        ('Bench Player 4', 'Defender', 'LB', 48),
        ('Bench Player 5', 'Defender', 'RB', 43),
        ('Bench Player 6', 'Average', 'CM', 47),
        ('Bench Player 7', 'Average', 'CM', 46),
        ('Bench Player 8', 'Elite Midfielder', 'CM', 44),
        ('Bench Player 9', 'Good Striker', 'ST', 45),
        ('Bench Player 10', 'Good Striker', 'ST', 45),
        ('Bench Player 11', 'Average', 'LW', 47),
        ('Bench Player 12', 'Average', 'RW', 47),
    ],
    "UAE": [
        ('Khalid Eisa', 'Average', 'GK', 71),
        ('Abdelaziz Sanqour', 'Defender', 'LB', 69),
        ('Khalid Al-Hashemi', 'Defender', 'CB', 70),
        ('Mohamed Al-Defaa', 'Defender', 'CB', 69),
        ('Mohammed Al-Blooshi', 'Defender', 'RB', 68),
        ('Abdullah Ramadan', 'Average', 'CM', 70),
        ('Yahia Nader', 'Average', 'CM', 69),
        ('Caio Canedo', 'Average', 'LW', 71),
        ('Ali Mabkhout', 'Average', 'ST', 71),
        ('Fabio Lima', 'Average', 'RW', 70),
        ('Sebastian Tagliabue', 'Average', 'ST', 71),
        ('Khalid Eisa', 'Average', 'GK', 73),
        ('Khalid Al-Hashemi', 'Defender', 'CB', 71),
        ('Abdelaziz Haikal', 'Defender', 'CB', 72),
        ('Yousif Al-Mheiri', 'Defender', 'LB', 69),
        ('Mohamed Al-Attas', 'Defender', 'RB', 71),
        ('Majed Hassan', 'Average', 'CM', 72),
        ('Abdullah Ramadan', 'Average', 'CM', 73),
        ('Yahia Nader', 'Average', 'CM', 71),
        ('Ali Mabkhout', 'Good Striker', 'ST', 75),
        ('Caio Canedo', 'Good Striker', 'ST', 74),
        ('Sultan Adil', 'Average', 'LW', 70),
        ('Harib Suhail', 'Average', 'RW', 72),
    ],
    "US Virgin Islands": [
        ('Junior James', 'Average', 'GK', 54),
        ('Gabriel Gabriel', 'Defender', 'LB', 51),
        ('Dante Francis', 'Defender', 'CB', 52),
        ('Ricky Jackson', 'Defender', 'CB', 51),
        ('Carmelo Gómez', 'Defender', 'RB', 50),
        ('Aurelien St. Louis', 'Average', 'CM', 53),
        ('Cameron Barnes', 'Average', 'CM', 52),
        ('Niles Sylvester', 'Average', 'LW', 54),
        ('Jason Huggins', 'Average', 'ST', 54),
        ('Liam Fishlock', 'Average', 'RW', 53),
        ('Quinn Farah', 'Average', 'ST', 54),
        ('Dante Grosvenor', 'Average', 'GK', 55),
        ('Rashid Griffith', 'Defender', 'CB', 54),
        ('Gabriel Zaghab', 'Defender', 'CB', 53),
        ('Corey Burke', 'Defender', 'LB', 52),
        ('Niles Barnes', 'Defender', 'RB', 53),
        ('Jermaine Jones', 'Average', 'CM', 55),
        ('Junior Brown', 'Average', 'CM', 54),
        ('Cameron Brown', 'Average', 'CM', 53),
        ('Jaime Thomas', 'Average', 'ST', 55),
        ('Noah Le Prevost', 'Average', 'ST', 54),
        ('Matthew Brown', 'Average', 'LW', 53),
        ('Ryan Mackey', 'Average', 'RW', 52),
    ],
    "USA": [
        ('Matt Turner', 'Average', 'GK', 82),
        ('Antonee Robinson', 'Defender', 'LB', 79),
        ('Chris Richards', 'Defender', 'CB', 77),
        ('Tim Ream', 'Defender', 'CB', 76),
        ('Sergino Dest', 'Defender', 'RB', 78),
        ('Tyler Adams', 'Average', 'CM', 80),
        ('Weston McKennie', 'Average', 'CM', 79),
        ('Christian Pulisic', 'Good Striker', 'LW', 83),
        ('Ricardo Pepi', 'Average', 'ST', 76),
        ('Tim Weah', 'Good Striker', 'RW', 82),
        ('Folarin Balogun', 'Good Striker', 'ST', 82),
        ('Matt Freese', 'Average', 'GK', 74),
        ('Mark McKenzie', 'Defender', 'CB', 75),
        ('Joe Scally', 'Defender', 'CB', 74),
        ('Max Arfsten', 'Defender', 'LB', 72),
        ('Sergiño Dest', 'Defender', 'RB', 78),
        ('Giovanni Reyna', 'Elite Midfielder', 'CM', 78),
        ('Johnny Cardoso', 'Average', 'CM', 76),
        ('Tanner Tessmann', 'Average', 'CM', 73),
        ('Haji Wright', 'Good Striker', 'ST', 76),
        ('Ricardo Pepi', 'Good Striker', 'ST', 77),
        ('Luna', 'Average', 'LW', 72),
        ('Alejandro Zendejas', 'Average', 'RW', 71),
    ],
    "Uganda": [
        ('Onyango', 'Average', 'GK', 71),
        ('Muleme', 'Defender', 'RB', 68),
        ('Musenze', 'Defender', 'CB', 69),
        ('Waswa', 'Defender', 'CB', 68),
        ('Awany', 'Defender', 'LB', 67),
        ('Khalid Aucho', 'Average', 'CM', 70),
        ('Lwaliwa', 'Average', 'CM', 69),
        ('Austin Ajiek', 'Average', 'LW', 68),
        ('Farouk Miya', 'Good Striker', 'ST', 72),
        ('Emmanuel Arnold', 'Average', 'RW', 67),
        ('Allan Okello', 'Average', 'ST', 70),
        ('Denis Onyango', 'Average', 'GK', 72),
        ('Timothy Awany', 'Defender', 'CB', 72),
        ('Toby Sibbick', 'Defender', 'CB', 71),
        ('Aziz Kayondo', 'Defender', 'LB', 70),
        ('Isaac Muleme', 'Defender', 'RB', 69),
        ('Khalid Aucho', 'Average', 'CM', 72),
        ('Bobosi Byaruhanga', 'Average', 'CM', 70),
        ('Baba Alhassan', 'Average', 'CM', 71),
        ('Steven Mukwala', 'Average', 'ST', 71),
        ('Uche Ikpeazu', 'Average', 'ST', 70),
        ('Allan Okello', 'Average', 'LW', 72),
        ('Travis Mutyaba', 'Average', 'RW', 69),
    ],
    "Ukraine": [
        ('Lunin', 'Average', 'GK', 74),
        ('Mykolenko', 'Defender', 'LB', 76),
        ('Zabarnyi', 'Defender', 'CB', 77),
        ('Matviyenko', 'Defender', 'CB', 76),
        ('Karavayev', 'Defender', 'RB', 73),
        ('Malinovskyi', 'Average', 'CM', 77),
        ('Sydorchuk', 'Average', 'CM', 74),
        ('Tsygankov', 'Average', 'LW', 77),
        ('Yaremchuk', 'Average', 'ST', 76),
        ('Mudryk', 'Average', 'RW', 77),
        ('Dovbyk', 'Average', 'ST', 76),
        ('Dmytro Riznyk', 'GK', 'GK', 80),
        ('Mykola Matviyenko', 'Defender', 'CB', 80),
        ('Illia Zabarnyi', 'Defender', 'CB', 83),
        ('Vitaliy Mykolenko', 'Defender', 'LB', 80),
        ('Yukhym Konoplya', 'Average', 'RB', 78),
        ('Mykola Shaparenko', 'Average', 'CM', 79),
        ('Viktor Tsyhankov', 'Elite Midfielder', 'CM', 84),
        ('Heorhii Sudakov', 'Average', 'CM', 81),
        ('Artem Dovbyk', 'Elite Midfielder', 'ST', 84),
        ('Vladyslav Vanat', 'Good Striker', 'ST', 80),
        ('Oleksandr Zubkov', 'Good Striker', 'LW', 79),
        ('Ruslan Malinovskyi', 'Good Striker', 'RW', 80),
    ],
    "Uruguay": [
        ('Rochet', 'Average', 'GK', 82),
        ('Nandez', 'Defender', 'RB', 79),
        ('Gimenez', 'Defender', 'CB', 84),
        ('Araujo', 'Defender', 'CB', 86),
        ('Vina', 'Defender', 'LB', 78),
        ('Valverde', 'Elite Midfielder', 'CM', 86),
        ('Bentancur', 'Elite Midfielder', 'CM', 83),
        ('De Arrascaeta', 'Average', 'CM', 80),
        ('Pellistri', 'Average', 'LW', 78),
        ('Nunez', 'Good Striker', 'ST', 84),
        ('Suarez', 'Good Striker', 'ST', 81),
        ('Santiago Mele', 'Average', 'GK', 73),
        ('Sebastian Caceres', 'Defender', 'CB', 76),
        ('Santiago Bueno', 'Defender', 'CB', 76),
        ('Joaquin Piquerez', 'Defender', 'LB', 76),
        ('Nahitan Nandez', 'Defender', 'RB', 76),
        ('Emiliano Martinez', 'Average', 'CM', 76),
        ('Rodrigo Zalazar', 'Average', 'CM', 78),
        ('Agustin Canobbio', 'Average', 'CM', 75),
        ('Rodrigo Aguirre', 'Average', 'ST', 76),
        ('Federico Vinas', 'Average', 'ST', 73),
        ('Maximiliano Araujo', 'Average', 'LW', 76),
        ('Facundo Pellistri', 'Average', 'RW', 76),
    ],
    "Uzbekistan": [
        ('Utkir Yusupov', 'Average', 'GK', 71),
        ('Davron Khashimov', 'Defender', 'LB', 69),
        ('Rustam Ashurmatov', 'Defender', 'CB', 70),
        ('Sherzod Nasrullayev', 'Defender', 'CB', 69),
        ('Akbar Turaev', 'Defender', 'RB', 68),
        ('Odildzhon Khamrobekov', 'Average', 'CM', 70),
        ('Jaloliddin Masharipov', 'Average', 'CM', 69),
        ('Igor Sergeev', 'Average', 'LW', 71),
        ('Eldor Shomurodov', 'Average', 'ST', 71),
        ('Otabek Shukurov', 'Average', 'RW', 70),
        ('Dostonbek Tursunov', 'Average', 'ST', 70),
        ('Botirali Ergashev', 'Average', 'GK', 71),
        ('Rustam Ashurmatov', 'Defender', 'CB', 73),
        ('Sherzod Nasrullaev', 'Defender', 'CB', 72),
        ('Farrukh Sayfiev', 'Defender', 'LB', 71),
        ('Umar Eshmurodov', 'Defender', 'RB', 72),
        ('Otabek Shukurov', 'Average', 'CM', 75),
        ('Akmal Mozgovoy', 'Average', 'CM', 72),
        ('Jamshid Iskanderov', 'Average', 'CM', 73),
        ('Igor Sergeev', 'Good Striker', 'ST', 73),
        ('Oston Urunov', 'Good Striker', 'ST', 74),
        ('Dostonbek Khamdamov', 'Average', 'LW', 72),
        ('Azizjon Ganiev', 'Average', 'RW', 71),
    ],
    "Vanuatu": [
        ('Chikau Mansale', 'Average', 'GK', 56),
        ('Brian Kaltack', 'Defender', 'LB', 53),
        ('Robert Thomas', 'Defender', 'CB', 54),
        ('Maurice Tavuti', 'Defender', 'CB', 53),
        ('Malachi Augustine', 'Defender', 'RB', 52),
        ('Patrick Niulala', 'Average', 'CM', 55),
        ('Andy Justin', 'Average', 'CM', 54),
        ('Dominic Mansale', 'Average', 'LW', 56),
        ('John Alick', 'Average', 'ST', 56),
        ('Sébastien Tahir', 'Average', 'RW', 55),
        ('Dickson Nawa', 'Average', 'ST', 56),
        ('Dhilan Sela', 'Average', 'GK', 55),
        ('Lorry Thomsen', 'Defender', 'CB', 54),
        ('Brian Kaltack', 'Defender', 'CB', 56),
        ('Giovanny Tenene', 'Defender', 'LB', 53),
        ('Jalmon Galetau', 'Defender', 'RB', 54),
        ('John Alick', 'Average', 'CM', 55),
        ('Zacharie Gooding', 'Average', 'CM', 54),
        ('Cyrille Bongaimane', 'Average', 'CM', 53),
        ('Richard Morgan', 'Average', 'ST', 56),
        ('Azariah Soromon', 'Average', 'ST', 55),
        ('Bong Kalo', 'Average', 'LW', 54),
        ('Vanuatua Kalopong', 'Average', 'RW', 53),
    ],
    "Venezuela": [
        ('Hernandez', 'Average', 'GK', 70),
        ('Rosales', 'Defender', 'RB', 65),
        ('Ferraresi', 'Defender', 'CB', 67),
        ('Osorio', 'Defender', 'CB', 66),
        ('Mago', 'Defender', 'LB', 64),
        ('Rincon', 'Average', 'CM', 70),
        ('Savarino', 'Average', 'CM', 67),
        ('Soteldo', 'Average', 'LW', 71),
        ('Rondon', 'Good Striker', 'ST', 72),
        ('Cordova', 'Average', 'RW', 65),
        ('Cadiz', 'Average', 'ST', 64),
        ('Joel Graterol', 'Average', 'GK', 72),
        ('Yordan Osorio', 'Defender', 'CB', 74),
        ('Wilker Angel', 'Defender', 'CB', 74),
        ('Christian Makoun', 'Defender', 'LB', 72),
        ('Nahuel Ferraresi', 'Defender', 'RB', 74),
        ('Jose Martinez', 'Average', 'CM', 73),
        ('Cristian Casseres', 'Average', 'CM', 75),
        ('Telasco Segovia', 'Average', 'CM', 71),
        ('Jhonder Cadiz', 'Average', 'ST', 74),
        ('Eric Ramirez', 'Average', 'ST', 73),
        ('Eduard Bello', 'Average', 'LW', 73),
        ('Kervin Andrade', 'Average', 'RW', 69),
    ],
    "Vietnam": [
        ('Nguyen Tan Truong', 'Average', 'GK', 67),
        ('Vo Hoang Tan', 'Defender', 'LB', 64),
        ('Do Duy Manh', 'Defender', 'CB', 65),
        ('Nguyen Thanh Chung', 'Defender', 'CB', 64),
        ('Nguyen Hoang Duc', 'Defender', 'RB', 63),
        ('Nguyen Quang Hai', 'Average', 'CM', 66),
        ('Do Hung Dung', 'Average', 'CM', 65),
        ('Phan Van Duc', 'Average', 'LW', 67),
        ('Nguyen Tien Linh', 'Average', 'ST', 67),
        ('Nguyen Van Quyet', 'Average', 'RW', 66),
        ('Nguyen Cong Phuong', 'Average', 'ST', 67),
        ('Nguyen Filip', 'Average', 'GK', 70),
        ('Do Duy Manh', 'Defender', 'CB', 72),
        ('Bui Tien Dung', 'Defender', 'CB', 71),
        ('Nguyen Van Vi', 'Defender', 'LB', 70),
        ('Pham Xuan Manh', 'Defender', 'RB', 71),
        ('Nguyen Hai Long', 'Average', 'CM', 72),
        ('Doan Ngoc Tan', 'Average', 'CM', 71),
        ('Le Phong Hao', 'Average', 'CM', 70),
        ('Nguyen Cong Phuong', 'Good Striker', 'ST', 73),
        ('Nguyen Tien Linh', 'Good Striker', 'ST', 74),
        ('Nguyen Van Toan', 'Average', 'LW', 72),
        ('Pham Tuan Hai', 'Average', 'RW', 71),
    ],
    "Wales": [
        ('Ward', 'Average', 'GK', 73),
        ('Davies', 'Defender', 'LB', 76),
        ('Rodon', 'Defender', 'CB', 78),
        ('Mepham', 'Defender', 'CB', 74),
        ('Roberts', 'Defender', 'RB', 74),
        ('Ampadu', 'Average', 'CM', 75),
        ('Morrell', 'Average', 'CM', 73),
        ('Johnson', 'Average', 'LW', 76),
        ('Moore', 'Average', 'ST', 77),
        ('James', 'Average', 'RW', 77),
        ('Wilson', 'Average', 'ST', 76),
        ('Adam Davies', 'GK', 'GK', 75),
        ('Joe Rodon', 'Defender', 'CB', 80),
        ('Ben Cabango', 'Defender', 'CB', 78),
        ('Jay Dasilva', 'Defender', 'LB', 79),
        ('Neco Williams', 'Defender', 'RB', 81),
        ('Ethan Ampadu', 'Average', 'CM', 80),
        ('Josh Sheehan', 'Average', 'CM', 77),
        ('Jordan James', 'Average', 'CM', 79),
        ('Kieffer Moore', 'Good Striker', 'ST', 80),
        ('Mark Harris', 'Average', 'ST', 77),
        ('Dan James', 'Good Striker', 'LW', 81),
        ('Brennan Johnson', 'Elite Midfielder', 'RW', 84),
    ],
    "Yemen": [
        ('Mohammed Al-Matari', 'Average', 'GK', 55),
        ('Abdulwasae Al-Haifi', 'Defender', 'LB', 52),
        ("Ala'a Al-Sasi", 'Defender', 'CB', 53),
        ("Mohsen Qara'a", 'Defender', 'CB', 52),
        ('Ahmed Al-Dhabhani', 'Defender', 'RB', 51),
        ('Emad Al-Hosani', 'Average', 'CM', 54),
        ('Abdulwasea Al-Matari', 'Average', 'CM', 53),
        ('Mohsen Qahtan', 'Average', 'LW', 55),
        ('Ali Al-Matari', 'Average', 'ST', 55),
        ('Ahmad Al-Sarori', 'Average', 'RW', 54),
        ('Sadeq Ahmed', 'Average', 'ST', 55),
        ('Essa Al-Matari', 'Average', 'GK', 65),
        ('Mudir Al-Radaei', 'Defender', 'CB', 66),
        ('Ali Al-Matari', 'Defender', 'CB', 65),
        ("Ala'a Al-Sasi", 'Defender', 'LB', 67),
        ('Rami Al-Wasmani', 'Defender', 'RB', 65),
        ('Emad Al-Hosani', 'Average', 'CM', 66),
        ('Ahmed Al-Sarori', 'Average', 'CM', 68),
        ('Abdulwasea Al-Matari', 'Average', 'CM', 67),
        ('Mohsen Qiraish', 'Good Striker', 'ST', 67),
        ("Ala'a Al-Sasi", 'Good Striker', 'ST', 67),
        ('Omar Al-Dahi', 'Average', 'LW', 66),
        ('Sadeq Ahmed', 'Average', 'RW', 65),
    ],
    "Zambia": [
        ('Mwenya', 'Average', 'GK', 68),
        ('Sakala', 'Defender', 'RB', 66),
        ('Chongo', 'Defender', 'CB', 67),
        ('Chepeshi', 'Defender', 'CB', 66),
        ('Kapumbu', 'Defender', 'LB', 65),
        ('Ngosa', 'Average', 'CM', 67),
        ('Sunzu', 'Average', 'CM', 68),
        ('Daka', 'Good Striker', 'LW', 72),
        ('Mwepu', 'Average', 'ST', 70),
        ('Kangwa', 'Average', 'RW', 67),
        ('Banda E', 'Average', 'ST', 68),
        ('Lawrence Mulenga', 'Average', 'GK', 69),
        ('Stoppila Sunzu', 'Defender', 'CB', 73),
        ('Kabaso Chongo', 'Defender', 'CB', 71),
        ('Benson Sakala', 'Defender', 'LB', 70),
        ('Frankie Musonda', 'Defender', 'RB', 69),
        ('Nathan Sinkala', 'Average', 'CM', 71),
        ('Enock Mwepu', 'Average', 'CM', 72),
        ('Racheal Kundananji', 'Average', 'CM', 68),
        ('Patson Daka', 'Good Striker', 'ST', 77),
        ('Fashion Sakala', 'Good Striker', 'ST', 76),
        ('Kings Kangwa', 'Average', 'LW', 72),
        ('Evans Kangwa', 'Average', 'RW', 71),
    ],
    "Zimbabwe": [
        ('Mhlanga', 'Average', 'GK', 64),
        ('Dura', 'Defender', 'RB', 62),
        ('Zemura', 'Defender', 'CB', 65),
        ('Mudimu', 'Defender', 'CB', 63),
        ('Hadebe', 'Defender', 'LB', 64),
        ('Nakamba', 'Elite Midfielder', 'CM', 72),
        ('Billiat', 'Average', 'CM', 66),
        ('Wheeler', 'Average', 'LW', 63),
        ('Musa', 'Average', 'ST', 64),
        ('Lichadiwa', 'Average', 'RW', 61),
        ('Musona', 'Good Striker', 'ST', 68),
        ('Washington Arubi', 'Average', 'GK', 69),
        ('Tendayi Darikwa', 'Defender', 'CB', 71),
        ('Harris Tchilinda', 'Defender', 'CB', 68),
        ('Adam Chicksen', 'Defender', 'LB', 70),
        ('Bennard Mfuni', 'Defender', 'RB', 67),
        ('Marvelous Nakamba', 'Average', 'CM', 74),
        ('Andy Rinomhota', 'Average', 'CM', 73),
        ('Knowledge Musona', 'Average', 'CM', 74),
        ('Bill Antonio', 'Average', 'ST', 70),
        ('Maccauley Bonne', 'Good Striker', 'ST', 72),
        ('Tawanda Maswanhise', 'Average', 'LW', 69),
        ('Ishmael Wadi', 'Average', 'RW', 68),
    ],
}

# Styles for specific teams
_TEAM_STYLES = {
    "Argentina": "possession", "Brazil": "possession", "Spain": "possession",
    "Germany": "balanced", "France": "counter", "England": "counter",
    "Portugal": "counter", "Netherlands": "balanced", "Italy": "balanced",
    "Belgium": "balanced", "Croatia": "balanced", "Japan": "possession",
    "South Korea": "balanced", "Morocco": "counter", "Senegal": "counter",
    "USA": "counter", "Mexico": "balanced",
}

_TEAM_AGGRESSIONS = {
    "Argentina": 0.4, "Brazil": 0.5, "France": 0.5, "England": 0.4,
    "Spain": 0.3, "Germany": 0.5, "Portugal": 0.5, "Netherlands": 0.4,
    "Italy": 0.4, "Belgium": 0.4, "Croatia": 0.4, "Morocco": 0.4,
    "Senegal": 0.5, "Nigeria": 0.5, "Ghana": 0.5, "Japan": 0.4,
    "USA": 0.4, "Mexico": 0.5,
}

def _build_national_team(name):
    roster = _dedup_roster(ALL_NATIONAL_ROSTERS[name])
    style = _TEAM_STYLES.get(name, 'balanced')
    aggression = _TEAM_AGGRESSIONS.get(name, 0.5)
    rating = NATIONAL_TEAMS_DB.get(name, 60)
    return _build_team(name, roster, style, elo=int(1000 + (rating ** 1.5) * 1.2), aggression=aggression)


def _order_club_lineup(roster):
    def slot_pos(pos):
        return "CM" if pos in ("DM", "AM") else pos
    slots = ['GK', 'LB', 'CB', 'CB', 'RB', 'CM', 'CM', 'LW', 'RW', 'ST', 'ST']
    by_pos = {}
    for p in roster:
        by_pos.setdefault(slot_pos(p[2]), []).append(p)
    used = set()
    used_names = set()
    def take(pos):
        cands = [p for p in by_pos.get(pos, []) if id(p) not in used and p[0] not in used_names]
        if not cands:
            return None
        best = max(cands, key=lambda p: p[3])
        used.add(id(best))
        used_names.add(best[0])
        return best
    xi = []
    for pos in slots:
        p = take(pos)
        if p is None:
            leftover = [p for p in roster if id(p) not in used and p[0] not in used_names and p[2] != 'GK']
            if leftover:
                p = max(leftover, key=lambda p: p[3])
                used.add(id(p))
                used_names.add(p[0])
        if p:
            xi.append(p)
    rest = [p for p in roster if id(p) not in used]
    return xi + rest


def _clean_roster(roster):
    valid_pos = ("GK", "LB", "CB", "RB", "CM", "DM", "AM", "LW", "RW", "ST")
    clean = []
    for p in roster:
        if not isinstance(p, (tuple, list)) or len(p) != 4:
            continue
        pname, ptype, pos, rating = p
        if not isinstance(rating, (int, float)) or not isinstance(pos, str):
            continue
        if pos not in valid_pos:
            continue
        clean.append(p)
    return clean


def _build_club_team(name):
    roster = ALL_CLUB_ROSTERS.get(name)
    if not roster:
        return create_team(name, ALL_CLUB_TEAMS_DB)
    roster = _clean_roster(_dedup_roster(roster))
    gks = sum(1 for p in roster if p[2] == 'GK')
    out = len(roster) - gks
    if gks < 1 or out < 10:
        return create_team(name, ALL_CLUB_TEAMS_DB)
    rating = ALL_CLUB_TEAMS_DB.get(name, 75)
    if np.mean([p[3] for p in roster]) < rating - 10:
        return create_team(name, ALL_CLUB_TEAMS_DB)
    roster = _order_club_lineup(roster)
    style = random.choice(["balanced", "possession", "counter", "direct"])
    return _build_team(name, roster, style, elo=int(1000 + (rating ** 1.5) * 1.2))

# ---------------------------------------------------------------------------
# REALISTIC PLAYER NAME DATA (v7.3) - nationality-aware pools of real names.
# Auto-generated squads draw from the country's own forename/surname sets so
# players get plausible, authentic names instead of generic placeholders.
# ---------------------------------------------------------------------------

# ISO country -> (forenames, surnames) used for realistically named players.
COUNTRY_NAMES = {
    "England": (
        ["Jack", "Oliver", "Harry", "George", "Charlie", "James", "William",
         "Noah", "Oscar", "Leo", "Archie", "Mason", "Max", "Sam", "Callum",
         "Lewis", "Ethan", "Liam", "Joe", "Tom", "Ben", "Dan", "Ryan",
         "Kane", "Jordan", "Reece", "Declan"],
        ["Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Walker",
         "Robinson", "Hall", "Clark", "Lewis", "Lee", "Evans", "Turner",
         "Parker", "Baker", "Ward", "Green", "Hill", "Wright", "Hughes",
         "Bennett", "Shaw", "Hudson", "Cole", "Barnes", "Foster"],
    ),
    "Spain": (
        ["Alejandro", "Sergio", "David", "Carlos", "Pablo", "Diego", "Adrian",
         "Hugo", "Mario", "Raul", "Miguel", "Dani", "Ivan", "Marcos", "Andres",
         "Gonzalo", "Juan", "Luis", "Javier", "Alvaro", "Ruben", "Nico",
         "Rodri", "Ferran", "Mikel"],
        ["Garcia", "Fernandez", "Gonzalez", "Martinez", "Sanchez", "Perez",
         "Gomez", "Ruiz", "Hernandez", "Jimenez", "Diaz", "Alvarez", "Moreno",
         "Munoz", "Alonso", "Torres", "Dominguez", "Navarro", "Vazquez",
         "Ramos", "Isla", "Molina", "Serrano", "Ortiz", "Delgado"],
    ),
    "Germany": (
        ["Max", "Lukas", "Jonas", "Felix", "Julian", "Leon", "Finn", "Paul",
         "Tobias", "Stefan", "Marcel", "Florian", "Niklas", "Tim", "David",
         "Sebastian", "Nils", "Jan", "Moritz", "Bernd", "Kai", "Lars",
         "Eric", "Jamal", "Niclas"],
        ["Muller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer",
         "Wagner", "Becker", "Schulz", "Hoffmann", "Koch", "Bauer", "Hans",
         "Krause", "Lehmann", "Huber", "Vogel", "Wolf", "Neumann",
         "Brauner", "Neuer", "Brandt", "Kehr", "Foerster"],
    ),
    "Italy": (
        ["Marco", "Luca", "Matteo", "Lorenzo", "Andrea", "Alessandro",
         "Davide", "Simone", "Federico", "Riccardo", "Nicola", "Gabriele",
         "Valerio", "Stefano", "Daniele", "Emanuele", "Tommaso", "Giacomo",
         "Leo", "Claudio", "Sandro"],
        ["Rossi", "Russo", "Ferrari", "Bianchi", "Romano", "Colombo", "Ricci",
         "Marino", "Greco", "Bruno", "Gallo", "Conti", "Mancini", "Giordano",
         "Rizzo", "Lombardi", "Moretti", "Barbieri", "Fontana", "Serra",
         "De Luca", "Parisi", "Valenti", "Costanzo"],
    ),
    "France": (
        ["Louis", "Hugo", "Theo", "Paul", "Jules", "Maxime", "Nathan", "Enzo",
         "Antoine", "Vincent", "Thomas", "Raphael", "Romain", "Nicolas",
         "Pierre", "Olivier", "Laurent", "Adrien", "Julien", "Berre",
         "Kylian", "Oussame", "Ibrahim", "Blaise"],
        ["Martin", "Bernard", "Robert", "Petit", "Durand", "Leroy", "Moreau",
         "Simon", "Laurent", "Faure", "Fournier", "Michel", "David",
         "Roux", "Vincent", "Morel", "Benoit", "Girard",
         "Griezmann", "Boudali", "Loic", "Augereau"],
    ),
    "Netherlands": (
        ["Daan", "Sem", "Lars", "Milan", "Bram", "Finn", "Jesse", "Ruben",
         "Sven", "Thijs", "Joris", "Niels", "Maarten", "Bas", "Joost",
         "Willem", "Freek", "Kees", "Teun", "Rutger", "Dennis", "Coen"],
        ["de Vries", "Jansen", "Bakker", "de Jong", "Visser", "Meijer",
         "van Dijk", "Mulder", "de Bruin", "Peters", "Klaver", "Hendriks",
         "van den Berg", "Koning", "Smit", "Bos", "Vos", "Dekker"],
    ),
    "Portugal": (
        ["Joao", "Miguel", "Goncalo", "Tiago", "Victor", "Rafael", "Andre",
         "Bruno", "Diogo", "Fabio", "Jorge", "Nuno", "Carlos", "Duarte",
         "Tomas", "Afonso", "Simao", "Chico", "Martim", "Leandro",
         "Rodrigo", "Salvador"],
        ["Silva", "Sousa", "Costa", "Oliveira", "Almeida", "Rodrigues",
         "Carvalho", "Pereira", "Fernandes", "Ribeiro", "Coelho", "Azevedo",
         "Mendes", "Nunes", "Duran", "Antunes", "Pedroso", "Salgado",
         "Pacheco", "Damiao", "Rocha"],
    ),
    "Turkey": (
        ["Ahmet", "Mehmet", "Emre", "Murat", "Burak", "Omer", "Kerem", "Arda",
         "Baris", "Eren", "Enes", "Sabri", "Hakan", "Tarkan", "Mert",
         "Kaan", "Cagan", "Yavuz", "Selcuk", "Uzden"],
        ["Yilmaz", "Demirel", "Celik", "Kilic", "Yildiz", "Ozturk", "Kaplan",
         "Ersoz", "Kaya", "Koc", "Arslan", "Turkoz", "Sahin", "Acar",
         "Bulut", "Sezer", "Yalcin", "Gezin", "Emre", "Aslan"],
    ),
    "Belgium": (
        ["Liam", "Max", "Lucas", "Logan", "Jules", "Arthur", "Emile", "Nathan",
         "Florian", "Dries", "Mats", "Wout", "Simon", "Koen", "Timothy",
         "Geert", "Vincent", "Bram"],
        ["Peeters", "Janssens", "Maes", "Mertens", "Willems", "Claes", "George",
         "Wouters", "Thys", "Hendricks", "Vandermeer", "De Smet", "Lambert",
         "Dubois", "Vancamp", "Vandenberg", "Peeters"],
    ),
    "Scotland": (
        ["Angus", "Callum", "Ewan", "Finlay", "Fraser", "Hamish", "Iain",
         "Logan", "Ross", "Struan", "Graeme", "Craig", "Alasdair", "Kieran",
         "Conor", "Dugald", "Stuart"],
        ["MacDonald", "Campbell", "Stewart", "Thomson", "Anderson", "Ross",
         "Graham", "McDonald", "Crawford", "Simpson", "McGregor", "Murray",
         "Bruce", "Hamilton", "Marshall", "Fraser", "Ferguson", "McLean"],
    ),
    "Brazil": (
        ["Joao", "Lucas", "Felipe", "Gabriel", "Thiago", "Rafael", "Gustavo",
         "Rodrigo", "Caio", "Vinicius", "Matheus", "Guilherme", "Bruno",
         "Diego", "Enzo", "Leandro", "Murilo", "Alberto", "Wellington"],
        ["Silva", "Oliveira", "Santos", "Pereira", "Costa", "Almeida",
         "Ferreira", "Souza", "Pereira", "Nascimento", "Moraes", "Barros",
         "Pinheiro", "Rezende", "Rocha", "Campos", "Cardoso", "Peixoto"],
    ),
    "Argentina": (
        ["Juan", "Mateo", "Franco", "Agustin", "Sebastian", "Emiliano",
         "Julian", "Facundo", "Rodrigo", "Gonzalo", "Damian", "Nahuel",
         "Milton", "Marcelo", "Leandro", "Guido", "Alan", "Santiago"],
        ["Fernandez", "Gomez", "Martinez", "Diaz", "Sanchez", "Rojo",
         "Lopez", "Acosta", "Flores", "Morales", "Caballero", "Rojas",
         "Molina", "Barrera", "Nunez", "Villalba", "Salvatierra", "Herrera"],
    ),
    "Mexico": (
        ["Juan", "Carlos", "Diego", "Luis", "Miguel", "Jose", "Edwin", "Santiago",
         "Paco", "Ricardo", "Christian", "Alejandro", "Andres", "Raul",
         "Edson", "Hector", "Rolando", "Alexis"],
        ["Garcia", "Hernandez", "Martinez", "Lopez", "Sanchez", "Torres",
         "Perez", "Rodriguez", "Flores", "Ramos", "Cruz", "Reyes", "Ortiz",
         "Morales", "Diaz", "Aguilar", "Rios", "Vela"],
    ),
    "USA": (
        ["Jake", "Michael", "Ryan", "Logan", "Ethan", "Mason", "Connor",
         "Tyler", "Avery", "Andrew", "Christian", "Paul", "Josh", "Sean",
         "Brandon", "Marcus", "Patrick", "Matt", "Cade"],
        ["Smith", "Johnson", "Brown", "Williams", "Davis", "Miller", "Wilson",
         "Taylor", "Martinez", "Anderson", "Lee", "Walker", "Hall", "Lewis",
         "Jackson", "Young", "Nelson", "Adams"],
    ),
    "Saudi Arabia": (
        ["Mohammed", "Abdul", "Fahad", "Turki", "Salem", "Naif", "Ali", "Khalid",
         "Bandar", "Saud", "Nawaf", "Mansour", "Yasser", "Hattan", "Yousef",
         "Faris", "Majed", "Ahmad"],
        ["Al-Dosari", "Al-Harbi", "Al-Otaibi", "Al-Malki", "Al-Ghamdi", "Al-Shehri",
         "Al-Zahrani", "Al-Shammari", "Al-Ahmadi", "Al-Rashidi", "Al-Kuwari",
         "Al-Shahrani", "Al-Balushi", "Al-Juhani", "Al-Saqri", "Al-Dawood"],
    ),
    "Japan": (
        ["Haruto", "Yuto", "Riku", "Kento", "Daichi", "Kota", "Ken", "Taiga",
         "Ryoma", "Tsubae", "Koki", "Kazuki", "Shota", "Yusuke", "Takuya",
         "Kei", "Sosuke", "Haruki"],
        ["Tanaka", "Suzuki", "Takahashi", "Watanabe", "Ito", "Kobayashi",
         "Yamamoto", "Nakamura", "Kato", "Yoshida", "Yamada", "Sasaki",
         "Matsumoto", "Inoue", "Kimura", "Hayashi", "Okada", "Nakagawa"],
    ),
    "South Korea": (
        ["Ji-hoon", "Min-jun", "Ji-sung", "Hyun-woo", "Seung-ho", "Dong-hyun",
         "Jin-seok", "Kang-min", "Byung-ho", "Yong-ho", "Sang-chul", "Hojae",
         "Ji-yeon", "Ye-jun", "Sun-yong", "Min-ho", "Hong-ju"],
        ["Kim", "Lee", "Park", "Choi", "Jeong", "Jung", "Kang", "Jo", "Yoon",
         "Wang", "Lim", "Han", "Oh", "Shin", "Gwak", "Hwang", "Kwon", "Yoo"],
    ),
    "Ireland": (
        ["Seamus", "Conor", "Dylan", "Eunan", "Fintan", "Kian", "Lorcan",
         "Niall", "Oscar", "Patrick", "Rian", "Ryan", "Aidan", "Brendan"],
        ["O'Brien", "Kelly", "O'Sullivan", "Walsh", "Lynch", "Conway",
         "Kennedy", "Coleman", "McCarthy", "Duffy", "Flynn", "Hogan", "Moran"],
    ),
    "Wales": (
        ["Alun", "Ceri", "Dyfrig", "Gruffydd", "Gwilym", "Llewelyn", "Owen",
         "Rhys", "Sion", "Steffan", "Tegid", "Wyn", "Dylan", "Ioan"],
        ["Evans", "Williams", "Jones", "Thomas", "Roberts", "Davies", "Lewis",
         "Morgan", "Hughes", "Price", "Harris", "Mills", "James", "Lloyd"],
    ),
    "Greece": (
        ["Nikos", "Yanis", "Tasos", "Fanis", "Babis", "Giannis", "Dimitris",
         "Kostas", "Pavlos", "Stefanos", "Stelios", "Michalis", "Andreas"],
        ["Papadopoulos", "Papanikolaou", "Papadakis", "Ioannou", "Georgiou",
         "Demetriou", "Nikitidis", "Antoniou", "Vassis", "Melas",
         "Karatzas", "Petridis", "Vlachos"],
    ),
    "Croatia": (
        ["Ivan", "Luka", "Marcio", "Toni", "Miro", "Boris", "Branko", "Dino",
         "Marko", "Vicko", "Antun", "Zvonimir", "Niko"],
        ["Kovacic", "Broja", "Gajic", "Perasic", "Ivanic", "Babic", "Dujak",
         "Novakovic", "Lasic", "Starcevic", "Vlasic", "Moric", "Antonic"],
    ),
    "Switzerland": (
        ["Daniel", "Janik", "Reto", "Yannick", "Silvano", "Fabian", "Nicolas",
         "Francesco", "Diem", "Adrian", "Kevin", "Manuel"],
        ["Keller", "Meier", "Muller", "Schmid", "Brunner", "Wyss", "Baumann",
         "Weber", "Ruch", "Schneider", "Kuster", "Blatter"],
    ),
    "Denmark": (
        ["Anders", "Mathias", "Emil", "Kasper", "Mikkel", "Frederik", "Rasmus",
         "Jonas", "Simon", "Bert", "Christoffer", "Julian"],
        ["Nielsen", "Jensen", "Hansen", "Larsen", "Pedersen", "Andersen",
         "Sorensen", "Iversen", "Rasmussen", "Madsen", "Kjaer", "Lindgren"],
    ),
    "Sweden": (
        ["Alex", "Bjorn", "Carl", "Robin", "Johan", "Linus", "Simon", "Teddy",
         "Emil", "Oskar", "Victor", "Markus", "Gunnar"],
        ["Johansson", "Andersson", "Karlsson", "Nilsson", "Eriksson", "Larsson",
         "Olsson", "Svensson", "Almqvist", "Gustafsson", "Lindberg", "Eklund"],
    ),
    "Norway": (
        ["Andre", "Leif", "Magnus", "Sander", "Marius", "Even", "Ludvig",
         "Henrik", "Aage", "Tore", "Jens", "Hallvard"],
        ["Hansen", "Johansen", "Olsen", "Larsen", "Kristiansen", "Haugen",
         "Andersen", "Nilsen", "Odegard", "Roenberg", "Haugeland", "Kvaal"],
    ),
    "Poland": (
        ["Adam", "Bartosz", "Franciszek", "Kamil", "Lukasz", "Piotr", "Tomasz",
         "Maciej", "Jan", "Wojciech", "Mateusz", "Dominik"],
        ["Nowak", "Kowalski", "Wisniowski", "Wojcik", "Kaminski", "Lewandowski",
         "Zielinski", "Szymanski", "Wozniak", "Krol", "Wieczorek", "Czerwinski"],
    ),
    "Austria": (
        ["Alexander", "David", "Fabian", "Elias", "Luca", "Lukas", "Florian",
         "Matthias", "Oliver", "Tobias", "Valentin", "Paul"],
        ["Berger", "Hofer", "Leitner", "Gruber", "Horvat", "Fuchs", "Pichler",
         "Eder", "Reiter", "Maier", "Haupt", "Steiner"],
    ),
    "Ukraine": (
        ["Andriy", "Oleksandr", "Artem", "Denys", "Taras", "Vitali", "Oleh",
         "Yaroslav", "Mykola", "Volodymyr", "Illya", "Serhiy"],
        ["Shevchenko", "Kyrylenko", "Zinchenko", "Dovbysh", "Yarmolenko", "Malish",
         "Rebrov", "Polonde", "Rotan", "Donets", "Dovbyk", "Boik"],
    ),
    "Russia": (
        ["Vladimir", "Ivan", "Alexander", "Sergei", "Dmitri", "Nikita", "Kirill",
         "Danil", "Viktor", "Pavel", "Yuri", "Maxim"],
        ["Petrov", "Smirnov", "Kuznetsov", "Popov", "Vasis", "Kovalev",
         "Solev", "Nikolaev", "Cheryukha", "Taran", "Salnikov", "Gusev"],
    ),
    "Morocco": (
        ["Youssef", "Mehdi", "Driss", "Hamd", "Zakaria", "Bilal", "Ayoub",
         "Adil", "Farhan", "Karim", "Nadir", "Reda"],
        ["Bahn", "Aliwi", "Hakimi", "Zouhair", "El-Mahdi", "Bennacer", "Anis",
         "Brahimi", "Semra", "Chawqui", "Quitaine", "Najib"],
    ),
    "Egypt": (
        ["Ateya", "Omar", "Ahmed", "Mohamed", "Abdo", "Omega", "Beber",
         "Marwan", "Karatee", "Miran", "Salah", "Hoss"],
        ["El-Arabi", "Abdalla", "Saleh", "Hassan", "Marob", "Zidan", "Fathi",
         "Awad", "Khedr", "Said", "Nourish", "Galal"],
    ),
    "Iceland": (
        ["Gudjon", "Hordur", "Jon", "Kari", "Atli", "Baldur", "Bjarni",
         "Brynjar", "Einar", "Runio", "Valdimar"],
        ["Gudmundsson", "Hallgrimsson", "Sighvatsson", "Sigurdsson", "Steinsson",
         "Vidasgsson", "Alfredsson", "Arason", "Birgisson"],
    ),
}

_LEAGUE_COUNTRY = {
    "Premier League": "England",
    "EFL Championship": "England",
    "La Liga": "Spain",
    "Segunda Division": "Spain",
    "Bundesliga": "Germany",
    "2. Bundesliga": "Germany",
    "Serie A": "Italy",
    "Serie B": "Italy",
    "Ligue 1": "France",
    "Ligue 2": "France",
    "Eredivisie": "Netherlands",
    "Primeira Liga": "Portugal",
    "Turkish Super Lig": "Turkey",
    "Belgian Pro League": "Belgium",
    "Scottish Premiership": "Scotland",
    "Brasileirao": "Brazil",
    "Argentine Primera": "Argentina",
    "Liga MX": "Mexico",
    "MLS": "USA",
    "Saudi Pro League": "Saudi Arabia",
    "J1 League": "Japan",
    "K League 1": "South Korea",
}

DEFAULT_FIRST_NAMES = [
    "Thomas", "Oliver", "Leo", "Oscar", "Arthur", "Harry", "George", "Jack",
    "Noah", "Muhammad", "Elliott", "Elijah", "Jacob", "Daniel", "Alexander",
    "David", "James", "Luca", "Marco", "Antonio", "Tomas", "Adam", "Nico",
    "Ivan", "Farid", "Omar", "Jonas", "Emil", "Hugo", "Ravi",
]
DEFAULT_LAST_NAMES = [
    "Williams", "Walker", "Roberts", "Barnes", "Morgan", "Cooper", "Price",
    "Bennett", "Holmes", "Alvarez", "Roncan", "Sutton", "Potter", "Chamberlain",
    "Saville", "Farrell", "Keogh", "Duffy", "Malone", "Boyle", "Farag", "Seed",
    "Harper", "Salazar", "Vega", "Esposito", "Sousa", "Benedict", "Quinn",
    "Craddock",
]


def _name_pools_for(country):
    """Return (forenames, surnames) for a country, else the fallback pools."""
    if country and country in COUNTRY_NAMES:
        f, l = COUNTRY_NAMES[country]
        if f and l:
            return list(f), list(l)
    return list(DEFAULT_FIRST_NAMES), list(DEFAULT_LAST_NAMES)


def _country_for_team(team_name):
    """Best-effort nationality for an auto-generated club, else None."""
    for lg, teams in CLUB_LEAGUES_DB.items():
        if team_name in teams:
            return _LEAGUE_COUNTRY.get(lg)
    return None


def _real_player_name(country):
    """Return a real footballer full name for a player of a given country."""
    try:
        from football_sim.world.squads import _pick_pool, GENERIC_NAMES
    except Exception:
        _pick_pool = None
        GENERIC_NAMES = []
    if _pick_pool is not None:
        pool = _pick_pool(country)
        if pool:
            return random.choice(pool)
    if GENERIC_NAMES:
        return random.choice(GENERIC_NAMES)
    first, last = _name_pools_for(country)
    return "{0} {1}".format(random.choice(first), random.choice(last))


LOCAL_FIFA_RANKINGS = {
    "Argentina": 95, "France": 94, "Brazil": 93, "England": 92,
    "Spain": 91, "Germany": 90, "Portugal": 90, "Netherlands": 89,
    "Italy": 88, "Belgium": 88, "Croatia": 87, "Uruguay": 86,
    "Mexico": 83, "USA": 82, "Senegal": 82, "Japan": 85,
    "South Korea": 81, "Australia": 80, "Ghana": 77, "Ecuador": 79,
    "Switzerland": 80, "Sweden": 78, "Poland": 78, "Wales": 76,
    "Saudi Arabia": 72, "Iran": 80, "Costa Rica": 73, "Cameroon": 77,
    "Canada": 73, "Morocco": 85, "Serbia": 78, "Denmark": 79,
}

POSITIONS = ["GK", "LB", "CB", "CB", "RB", "CM", "CM", "LW", "ST", "RW", "ST"]

QUALITY_TIERS = [
    (90, "World Class", 88, (0, 6)),
    (85, "Good", 84, (0, 5)),
    (80, "Average", 80, (-2, 3)),
    (75, "Average", 76, (-4, 2)),
    (0, "Weak", 70, (-5, 1)),
]


def create_team(name, rankings):
    team_rating = rankings.get(name, 75)
    if isinstance(team_rating, dict):
        team_rating = max(team_rating.values(), default=75)
    for threshold, quality, rating_base, spread in QUALITY_TIERS:
        if team_rating >= threshold:
            break

    players = []
    used_names = set()
    country = _country_for_team(name)  # v7.3: nationality-aware full names
    for pos in POSITIONS:
        pname = _real_player_name(country)
        while pname in used_names:  # v7.3: unique names within generated squads
            pname = _real_player_name(country)
        used_names.add(pname)
        if pos == "GK":
            ptype = "World Class" if quality == "World Class" else "Average"
            r = rating_base + random.randint(0, 6)
        elif pos in ("ST", "LW", "RW"):
            ptype = random.choice(["Good Striker", "Elite Midfielder"]) if quality in ("World Class", "Good") else "Average"
            r = rating_base + random.randint(0, 5)
        elif pos == "CM":
            ptype = random.choice(["Elite Midfielder", "Average"]) if quality in ("World Class", "Good") else "Average"
            r = rating_base + random.randint(*spread)
        else:
            ptype = "Defender"
            r = rating_base + random.randint(*spread)
        role = random.choice(_PLAYER_ROLES.get(pos, ["Unknown"]))
        players.append(Player(pname, ptype, pos, max(55, min(95, r)), role=role))

    return Team(
        name, players,
        style=random.choice(["balanced", "possession", "counter", "direct"]),
        elo=int(1000 + (team_rating ** 1.5) * 1.2),
    )

BUILT_TEAMS = {name: (lambda n=name: _build_national_team(n)) for name in ALL_NATIONAL_ROSTERS}

ALL_CLUB_ROSTERS = {}
import glob as _glob

def _roster_mean(_roster):
    # v7.3: prefer the stronger roster when teams collide across roster files
    _vals = [r[3] for r in _roster if isinstance(r, (tuple, list)) and len(r) == 4 and isinstance(r[3], (int, float))]
    return (sum(_vals) / len(_vals)) if _vals else 0.0

for _f in sorted(_glob.glob('cl_rosters_*.py') + _glob.glob('roster_*.py')):
    if 'roster_name_map' in _f:
        continue
    try:
        _src = open(_f, encoding='utf-8').read()
        _d = {}
        exec(compile(_src, _f, 'exec'), {'__builtins__': {}}, _d)
        for _k, _v in _d.items():
            if isinstance(_v, dict):
                for _team, _data in _v.items():
                    _roster = None
                    if isinstance(_data, list):
                        _roster = list(_data)
                    elif isinstance(_data, dict):
                        _roster = _data.get('roster') or _data.get('players') or []
                        if _roster:
                            _roster = list(_roster)
                    if not _roster:
                        continue
                    _prev = ALL_CLUB_ROSTERS.get(_team)
                    if _prev is None or _roster_mean(_roster) > _roster_mean(_prev):
                        ALL_CLUB_ROSTERS[_team] = _roster
    except Exception:
        pass

# --- Rename rosters to match CLUB_LEAGUES_DB team names ---
try:
    _map_d = {}
    exec(compile(open('roster_name_map.py', encoding='utf-8').read(), 'roster_name_map.py', 'exec'), {'__builtins__': {}}, _map_d)
    _rnm = _map_d.get('ROSTER_NAME_MAP', {})
    _applied = 0
    for _fkey, _team_map in _rnm.items():
        for _old, _new in _team_map.items():
            if _old != _new and _old in ALL_CLUB_ROSTERS and _new not in ALL_CLUB_ROSTERS:
                ALL_CLUB_ROSTERS[_new] = ALL_CLUB_ROSTERS.pop(_old)
                _applied += 1
except Exception:
    pass

def create_random_team(label="Random"):
    name = random.choice(list(ALL_NATIONAL_ROSTERS.keys()))
    return _build_national_team(name)


CONFEDERATIONS = {
    "UEFA": {"France","England","Spain","Germany","Portugal","Netherlands","Belgium","Italy","Croatia",
             "Switzerland","Denmark","Austria","Scotland","Norway","Sweden","Serbia","Poland",
             "Czech Republic","Hungary","Romania","Ukraine","Iceland","Finland","Wales","Ireland",
             "Northern Ireland","Bosnia and Herzegovina","Albania","North Macedonia","Montenegro",
             "Slovakia","Slovenia","Belarus","Bulgaria","Georgia","Armenia","Azerbaijan","Kazakhstan",
             "Cyprus","Kosovo","Moldova","Latvia","Lithuania","Estonia","Luxembourg","Malta",
             "Faroe Islands","Gibraltar","Andorra","Liechtenstein","San Marino","Russia","Israel",
             "Greece","Turkey"},
    "CONMEBOL": {"Argentina","Brazil","Uruguay","Colombia","Chile","Ecuador","Paraguay","Peru",
                 "Bolivia","Venezuela"},
    "CAF": {"Morocco","Senegal","Nigeria","Egypt","Cameroon","Ghana","Algeria","Mali","Tunisia",
            "Ivory Coast","Burkina Faso","DR Congo","South Africa","Guinea","Cape Verde","Uganda",
            "Benin","Gabon","Mozambique","Zambia","Madagascar","Kenya","Libya","Tanzania","Sudan",
            "Angola","Togo","Niger","Gambia","Rwanda","Equatorial Guinea","Comoros","Congo",
            "Sierra Leone","Namibia","Liberia","Malawi","Botswana","Lesotho","Eswatini","Burundi",
            "Mauritania","Chad","Central African Republic","Djibouti","Seychelles","Somalia","Eritrea",
            "South Sudan","Mauritius","Guinea-Bissau","Ethiopia","Zimbabwe","Sao Tome and Principe"},
    "AFC": {"Japan","South Korea","Iran","Australia","Saudi Arabia","Qatar","Iraq","UAE","China",
            "Uzbekistan","Jordan","Oman","Bahrain","Palestine","Lebanon","Thailand","Vietnam",
            "Philippines","India","Tajikistan","Kyrgyzstan","Turkmenistan","Myanmar",
            "Afghanistan","Bangladesh","Pakistan","Indonesia","Malaysia","Singapore","Chinese Taipei",
            "Hong Kong","Guam","Macao","Brunei","Timor-Leste","Sri Lanka","Nepal","Cambodia","Laos",
            "Yemen","Syria","Maldives"},
    "CONCACAF": {"United States","Mexico","Canada","Costa Rica","Jamaica","Panama","Honduras",
                 "El Salvador","Trinidad and Tobago","Haiti","Suriname","Guatemala",
                 "Martinique","Guadeloupe","Bermuda","Cuba","Dominican Republic",
                 "Grenada","Saint Kitts and Nevis","Antigua and Barbuda","Saint Lucia",
                 "Barbados","Dominica","Aruba","Bahamas","Puerto Rico","Turks and Caicos Islands",
                 "Nicaragua","Belize"},
    "OFC": {"New Zealand","Papua New Guinea","Fiji","Solomon Islands","New Caledonia","Tahiti",
            "Vanuatu","Samoa","Tonga","Cook Islands","American Samoa"},
}

@lru_cache(maxsize=256)
def _get_confederation(team_name):
    for conf, teams in CONFEDERATIONS.items():
        if team_name in teams:
            return conf
    return "OTHER"

def create_world_cup_teams():
    ranked = sorted(NATIONAL_TEAMS_DB.items(), key=lambda x: x[1], reverse=True)
    top32 = [name for name, _ in ranked[:32]]
    return [BUILT_TEAMS[name]() for name in top32 if name in BUILT_TEAMS]

# ====================================================================
# COMPLETE TEAM DATABASES
# ====================================================================

NATIONAL_TEAMS_DB = {
    # UEFA (Europe) - 55 teams
    "France": 94, "England": 92, "Spain": 91, "Germany": 90, "Portugal": 90,
    "Netherlands": 89, "Belgium": 88, "Italy": 88, "Croatia": 87, "Turkey": 74,
    "Switzerland": 80, "Denmark": 79, "Austria": 75, "Scotland": 75, "Norway": 75,
    "Sweden": 78, "Serbia": 78, "Poland": 78, "Czech Republic": 73, "Hungary": 73,
    "Romania": 73, "Ukraine": 73, "Iceland": 73, "Finland": 69, "Wales": 76,
    "Ireland": 73, "Northern Ireland": 70, "Bosnia and Herzegovina": 70,
    "Albania": 68, "North Macedonia": 70, "Montenegro": 67, "Slovakia": 70,
    "Slovenia": 70, "Belarus": 65, "Bulgaria": 66, "Georgia": 69, "Armenia": 68,
    "Azerbaijan": 68, "Kazakhstan": 63, "Cyprus": 60, "Kosovo": 67, "Moldova": 67,
    "Latvia": 60, "Lithuania": 60, "Estonia": 60, "Luxembourg": 55, "Malta": 55,
    "Faroe Islands": 58, "Gibraltar": 52, "Andorra": 48, "Liechtenstein": 50,
    "San Marino": 38, "Russia": 72, "Israel": 70, "Greece": 72,

    # CONMEBOL (South America) - 10 teams
    "Argentina": 95, "Brazil": 93, "Uruguay": 86, "Colombia": 85, "Chile": 77,
    "Ecuador": 79, "Paraguay": 75, "Peru": 75, "Bolivia": 70, "Venezuela": 68,

    # CAF (Africa) - 54 teams
    "Morocco": 85, "Senegal": 82, "Nigeria": 78, "Egypt": 78, "Cameroon": 77,
    "Ghana": 77, "Algeria": 76, "Mali": 76, "Tunisia": 75, "Ivory Coast": 75,
    "Burkina Faso": 75, "DR Congo": 74, "South Africa": 74, "Guinea": 74,
    "Cape Verde": 73, "Uganda": 70, "Benin": 70, "Gabon": 70, "Mozambique": 70,
    "Zambia": 70, "Madagascar": 68, "Kenya": 68, "Libya": 70, "Tanzania": 68,
    "Sudan": 69, "Angola": 69, "Togo": 69, "Niger": 69, "Gambia": 69,
    "Rwanda": 69, "Equatorial Guinea": 68, "Comoros": 68, "Congo": 68,
    "Sierra Leone": 64, "Namibia": 64, "Liberia": 64, "Malawi": 65, "Botswana": 65,
    "Lesotho": 64, "Eswatini": 64, "Burundi": 64, "Mauritania": 63, "Chad": 63,
    "Central African Republic": 63, "Djibouti": 62, "Seychelles": 55, "Somalia": 58,
    "Eritrea": 55, "South Sudan": 52, "Mauritius": 55, "Guinea-Bissau": 62,
    "Ethiopia": 64, "Zimbabwe": 63, "Sao Tome and Principe": 50,

    # AFC (Asia) - 47 teams
    "Japan": 85, "South Korea": 81, "Iran": 80, "Australia": 80, "Saudi Arabia": 72,
    "Qatar": 72, "Iraq": 72, "UAE": 71, "China": 71, "Uzbekistan": 71,
    "Jordan": 71, "Oman": 68, "Bahrain": 69, "Palestine": 69, "Lebanon": 70,
    "Syria": 70, "Kyrgyzstan": 60, "Tajikistan": 60, "Vietnam": 67, "Thailand": 67,
    "North Korea": 67, "India": 67, "Indonesia": 66, "Philippines": 66, "Myanmar": 67,
    "Turkmenistan": 67, "Malaysia": 62, "Afghanistan": 55, "Bangladesh": 66,
    "Singapore": 64, "Hong Kong": 60, "Chinese Taipei": 65, "Yemen": 55,
    "Cambodia": 60, "Laos": 63, "Mongolia": 58, "Nepal": 66, "Brunei": 60,
    "Macau": 60, "Maldives": 60, "Guam": 55, "Kuwait": 65, "Timor-Leste": 51,
    "Bhutan": 50, "Sri Lanka": 58, "Pakistan": 65,

    # CONCACAF (North/Central America) - 35 teams
    "USA": 82, "Mexico": 83, "Canada": 73, "Costa Rica": 73, "Honduras": 73,
    "Panama": 70, "Jamaica": 70, "Trinidad and Tobago": 69, "El Salvador": 69,
    "Haiti": 60, "Cuba": 60, "Guatemala": 62, "Curacao": 67, "Suriname": 58,
    "Guyana": 67, "Bermuda": 61, "Barbados": 61, "Antigua and Barbuda": 65,
    "Saint Kitts and Nevis": 62, "Dominica": 60, "Saint Lucia": 57,
    "Saint Vincent and the Grenadines": 56, "Grenada": 62, "Belize": 65,
    "Puerto Rico": 61, "Martinique": 62, "Aruba": 52, "Bahamas": 52,
    "Dominican Republic": 58, "Montserrat": 55, "Cayman Islands": 54,
    "US Virgin Islands": 54, "Turks and Caicos Islands": 53, "Nicaragua": 58,

    # OFC (Oceania) - 11 teams
    "New Zealand": 65, "Papua New Guinea": 59, "Fiji": 59, "Solomon Islands": 58,
    "Tahiti": 58, "Samoa": 57, "Tonga": 56, "Vanuatu": 56,
    "American Samoa": 50, "Cook Islands": 49, "Kiribati": 45,
}

CLUB_LEAGUES_DB = {
    "Premier League": {
        "Manchester City": 91, "Arsenal": 89, "Liverpool": 88, "Chelsea": 85,
        "Tottenham": 84, "Newcastle": 83, "Manchester United": 84, "Aston Villa": 83,
        "Brighton": 82, "West Ham": 81, "Wolves": 79, "Fulham": 78,
        "Bournemouth": 78, "Crystal Palace": 77, "Brentford": 77, "Everton": 76,
        "Nottingham Forest": 76, "Burnley": 72, "Luton Town": 70, "Sheffield United": 69,
    },
    "La Liga": {
        "Real Madrid": 92, "Barcelona": 88, "Atletico Madrid": 85, "Athletic Bilbao": 82,
        "Real Sociedad": 83, "Villarreal": 82, "Real Betis": 80, "Girona": 81,
        "Sevilla": 80, "Valencia": 79, "Osasuna": 77, "Celta Vigo": 77,
        "Mallorca": 77, "Getafe": 76, "Rayo Vallecano": 76, "Las Palmas": 76,
        "Alaves": 76, "Cadiz": 74, "Granada": 73, "Almeria": 72,
    },
    "Bundesliga": {
        "Bayern Munich": 90, "Bayer Leverkusen": 88, "Borussia Dortmund": 86,
        "RB Leipzig": 84, "Stuttgart": 83, "Frankfurt": 80, "Freiburg": 79,
        "Hoffenheim": 79, "Wolfsburg": 78, "Monchengladbach": 78, "Mainz": 77,
        "Union Berlin": 77, "Werder Bremen": 77, "Cologne": 76, "Augsburg": 76,
        "Heidenheim": 74, "Bochum": 74, "Darmstadt": 73,
    },
    "Serie A": {
        "Inter Milan": 87, "AC Milan": 85, "Napoli": 84, "Juventus": 84,
        "Atalanta": 84, "Roma": 83, "Lazio": 82, "Bologna": 82,
        "Fiorentina": 81, "Torino": 79, "Monza": 77, "Genoa": 77,
        "Lecce": 76, "Cagliari": 76, "Udinese": 76, "Empoli": 75,
        "Sassuolo": 74, "Verona": 74, "Frosinone": 73, "Salernitana": 73,
    },
    "Ligue 1": {
        "PSG": 89, "Monaco": 83, "Lille": 82, "Lens": 81, "Lyon": 80,
        "Marseille": 80, "Nice": 80, "Brest": 80, "Rennes": 79, "Toulouse": 78,
        "Strasbourg": 77, "Nantes": 77, "Montpellier": 77, "Reims": 77,
        "Le Havre": 75, "Metz": 74, "Lorient": 74, "Clermont": 73,
    },
    "Eredivisie": {
        "PSV": 82, "Feyenoord": 81, "Ajax": 80, "Twente": 79, "AZ Alkmaar": 78,
        "Utrecht": 76, "Heerenveen": 75, "Go Ahead Eagles": 74, "NEC": 74,
        "Sparta Rotterdam": 74, "Groningen": 73, "Vitesse": 73, "Fortuna Sittard": 72,
        "Heracles": 72, "PEC Zwolle": 72, "Waalwijk": 72, "Almere City": 70, "Emmen": 70,
    },
    "Primeira Liga": {
        "Benfica": 84, "Porto": 83, "Sporting CP": 83, "Braga": 78,
        "Vitoria Guimaraes": 77, "Casa Pia": 74, "Moreirense": 74, "Estoril": 73,
        "Famalicao": 73, "Arouca": 73, "Gil Vicente": 72, "Santa Clara": 72,
        "Boavista": 72, "Estrela": 71, "Rio Ave": 71, "Farense": 71,
        "Chaves": 70, "Portimonense": 70,
    },
    "Turkish Super Lig": {
        "Galatasaray": 82, "Fenerbahce": 81, "Besiktas": 79, "Trabzonspor": 78,
        "Istanbul Basaksehir": 76, "Adana Demirspor": 75, "Antalyaspor": 74,
        "Konyaspor": 74, "Kayserispor": 73, "Kasimpasa": 73, "Sivasspor": 72,
        "Hatayspor": 72, "Gaziantep": 72, "Goztepe": 71, "Samsunspor": 71,
        "Rizespor": 71, "Ankaragucu": 70, "Pendikspor": 69, "Bodrum": 70,
    },
    "Belgian Pro League": {
        "Club Brugge": 79, "Anderlecht": 77, "Union SG": 77, "Genk": 76,
        "Antwerp": 76, "Gent": 75, "Standard Liege": 74, "Mechelen": 73,
        "Sint-Truiden": 72, "Cercle Brugge": 72, "Charleroi": 72, "OH Leuven": 71,
        "Kortrijk": 70, "RWDM": 69, "Beerschot": 68, "Dender": 67,
    },
    "Scottish Premiership": {
        "Celtic": 80, "Rangers": 79, "Hearts": 74, "Aberdeen": 74,
        "Hibernian": 73, "Dundee United": 72, "Kilmarnock": 71, "St. Mirren": 71,
        "Motherwell": 70, "Ross County": 69, "St. Johnstone": 69, "Livingston": 68,
    },
    "Brasileirao": {
        "Palmeiras": 83, "Flamengo": 82, "Botafogo": 80, "Fluminense": 79,
        "Sao Paulo": 79, "Internacional": 78, "Atletico MG": 78, "Corinthians": 78,
        "Gremio": 78, "Cruzeiro": 77, "Athletico PR": 77, "Santos": 77,
        "Bahia": 76, "Fortaleza": 76, "Vasco da Gama": 75, "Goias": 74,
        "Cuiaba": 74, "Juventude": 73, "Criciuma": 72, "Atletico GO": 72,
    },
    "Argentine Primera": {
        "River Plate": 80, "Boca Juniors": 79, "Racing Club": 78, "Estudiantes": 76,
        "Velez": 76, "Independiente": 76, "San Lorenzo": 76, "Talleres": 75,
        "Defensa y Justicia": 75, "Godoy Cruz": 74, "Argentinos Juniors": 74,
        "Lanus": 74, "Rosario Central": 73, "Atletico Tucuman": 73,
        "Union de Santa Fe": 73, "Instituto": 72, "Belgrano": 72, "Tigre": 72,
        "Platense": 72, "Central Cordoba": 72,
    },
    "Liga MX": {
        "Club America": 80, "Monterrey": 79, "Cruz Azul": 78, "Tigres UANL": 79,
        "Guadalajara": 77, "Toluca": 76, "Leon": 76, "Pumas": 76, "Pachuca": 76,
        "Santos Laguna": 74, "San Luis": 74, "Atlas": 73, "Tijuana": 73,
        "Puebla": 73, "Mazatlan": 72, "Necaxa": 72, "Queretaro": 72, "Juarez": 71,
    },
    "MLS": {
        "Inter Miami": 81, "LAFC": 79, "Columbus Crew": 79, "FC Cincinnati": 78,
        "Seattle Sounders": 77, "Philadelphia Union": 78, "Nashville": 77,
        "St. Louis City": 77, "Atlanta United": 77, "LA Galaxy": 77,
        "New York Red Bulls": 76, "NYCFC": 76, "Orlando City": 76, "FC Dallas": 76,
        "Real Salt Lake": 76, "Houston Dynamo": 75, "Minnesota United": 75,
        "Portland Timbers": 75, "Charlotte": 75, "Vancouver Whitecaps": 75,
        "CF Montreal": 74, "Toronto FC": 74, "New England Revolution": 76,
        "Austin FC": 74, "Colorado Rapids": 74, "Chicago Fire": 73,
        "DC United": 73, "San Jose Earthquakes": 73,
    },
    "Saudi Pro League": {
        "Al Hilal": 84, "Al Nassr": 82, "Al Ittihad": 81, "Al Ahli": 80,
        "Al Shabab": 77, "Al Taawon": 75, "Ettifaq": 75, "Al Fayha": 74,
        "Al Fateh": 73, "Damac": 72, "Al Wehda": 71, "Al Riyadh": 70,
        "Al Akhdoud": 70, "Abha": 70, "Al Hazm": 69, "Al Tai": 69,
        "Neom": 68, "Al Kholood": 67,
    },
    "J1 League": {
        "Vissel Kobe": 79, "Kawasaki Frontale": 78, "Yokohama F. Marinos": 78,
        "Kashima Antlers": 78, "Urawa Red Diamonds": 77, "FC Tokyo": 77,
        "Cerezo Osaka": 76, "Nagoya Grampus": 76, "Sanfrecce Hiroshima": 76,
        "Gamba Osaka": 74, "Kashiwa Reysol": 75, "Albirex Niigata": 74,
        "Sagan Tosu": 73, "Shimizu S-Pulse": 73, "Machida Zelvia": 73,
        "Consadole Sapporo": 72, "Jubilo Iwata": 72, "Shonan Bellmare": 72,
        "Tokyo Verdy": 71, "Fagiano Okayama": 70,
    },
    "K League 1": {
        "Ulsan HD": 80, "Jeonbuk Hyundai": 78, "Pohang Steelers": 77,
        "FC Seoul": 76, "Suwon Samsung": 75, "Gwangju": 75, "Daejeon": 74,
        "Incheon United": 74, "Gangwon": 73, "Jeju United": 73, "Daegu": 73,
        "Gimcheon Sangmu": 72,
    },
    "EFL Championship": {
        "Leeds United": 78, "Southampton": 78, "Leicester City": 77, "Ipswich Town": 76,
        "West Brom": 76, "Norwich City": 75, "Hull City": 74, "Sunderland": 74,
        "Middlesbrough": 74, "Coventry City": 74, "Watford": 73, "Preston": 73,
        "Bristol City": 72, "Millwall": 72, "Blackburn": 72, "Swansea City": 71,
        "Stoke City": 71, "Birmingham City": 71, "Cardiff City": 70, "Plymouth": 70,
        "Rotherham": 68, "Huddersfield": 68, "QPR": 68, "Sheffield Wednesday": 67,
    },
    "Serie B": {
        "Parma": 76, "Como": 75, "Venezia": 74, "Palermo": 73, "Bari": 72,
        "Catanzaro": 72, "Cremonese": 72, "Sampdoria": 71, "Modena": 71,
        "Brescia": 71, "Cesena": 70, "Cittadella": 70, "Reggiana": 70,
        "Ternana": 69, "Pisa": 69, "Perugia": 69, "Cosenza": 68, "Ascoli": 68,
        "Feralpisalbo": 67, "Südtirol": 66,
    },
    "2. Bundesliga": {
        "St. Pauli": 75, "Holstein Kiel": 74, "Fortuna Dusseldorf": 74,
        "Hamburg": 74, "Nurnberg": 73, "Greuther Furth": 73, "Hannover": 73,
        "Paderborn": 72, "Kaiserslautern": 72, "Braunschweig": 71, "Karlsruhe": 71,
        "Magdeburg": 70, "Sandhausen": 69, "Elversberg": 69, "Wehen": 68,
        "Osnabruck": 68, "Erzgebirge Aue": 67, "Jahn Regensburg": 66,
    },
    "Ligue 2": {
        "Saint-Etienne": 74, "Auxerre": 74, "Angers": 73, "Dunkerque": 72,
        "Caen": 72, "Amiens": 72, "Laval": 71, "Troyes": 71, "Pau FC": 70,
        "Sochaux": 70, "Ajaccio": 70, "Paris FC": 70, "Annecy": 69,
        "Grenoble": 69, "Valenciennes": 69, "Rodez": 68, "Concarneau": 68,
        "Quevilly": 67,
    },
    "Segunda Division": {
        "Eibar": 74, "Leganes": 74, "Valladolid": 73, "Elche": 73,
        "Racing Santander": 72, "Burgos": 72, "Tenerife": 71, "Oviedo": 71,
        "Eldense": 70, "Cartagena": 70, "Albacete": 70, "Mirandes": 69,
        "Ferrol": 69, "Cordoba": 69, "Malaga": 69, "Huesca": 68,
        "Castellon": 68, "Real Zaragoza": 68, "Amorebieta": 67, "AD Alcorcon": 67,
        "Racing Ferrol": 67, "Cultural Leonesa": 66,
    },
}

ALL_CLUB_TEAMS_DB = {}
for _league, _teams in CLUB_LEAGUES_DB.items():
    ALL_CLUB_TEAMS_DB.update(_teams)

for _extra_file in ['world_leagues_europe.py', 'world_leagues_world.py']:
    try:
        _src = open(_extra_file, encoding='utf-8').read()
        _d = {}
        exec(compile(_src, _extra_file, 'exec'), {'__builtins__': {}}, _d)
        for _k, _v in _d.items():
            if isinstance(_v, dict):
                CLUB_LEAGUES_DB.update(_v)
                for _lg, _teams in _v.items():
                    if isinstance(_teams, dict):
                        ALL_CLUB_TEAMS_DB.update(_teams)
    except Exception:
        pass

# ====================================================================
# TEAM BROWSER
# ====================================================================

def _browse_list(items, page_size=12):
    pages = [items[i:i + page_size] for i in range(0, len(items), page_size)]
    page = 0
    while True:
        start = page * page_size + 1
        end = start + len(pages[page]) - 1
        print("\n  Showing {0}-{1} of {2}:".format(start, end, len(items)))
        for i, (name, rating) in enumerate(pages[page], start):
            print("    {0:3d}. {1:<30s} ({2})".format(i, name, rating))
        nav = []
        if page > 0:
            nav.append("[P]rev")
        if page < len(pages) - 1:
            nav.append("[N]ext")
        nav.append("[0] Back")
        print("  {0}".format('  '.join(nav)))
        try:
            choice = input("  Select number, name, or command: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not choice:
            continue
        if choice.upper() == "N" and page < len(pages) - 1:
            page += 1
            continue
        if choice.upper() == "P" and page > 0:
            page -= 1
            continue
        if choice == "0":
            return None
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(items):
                return items[idx][0]
        except ValueError:
            pass
        for name, _ in items:
            if name.lower() == choice.lower():
                return name
        print("  Not found. Try again.")


_REGION_MAP = {
    "Europe": [
        "Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1",
        "Eredivisie", "Primeira Liga", "Super Lig", "Belgian Pro League",
        "Scottish Premiership", "EFL Championship", "Serie B", "2. Bundesliga",
        "Ligue 2", "Segunda Division", "EFL League One", "EFL League Two",
        "Championship", "League One", "League Two",
        "Liga Portugal 2", "TFF 1. Lig",
        "Danish Superliga", "Allsvenskan", "Eliteserien", "Veikkausliiga",
        "Superettan", "OBOS-ligaen", "Ykkosliiga", "Icelandic Besta deild",
        "Swiss Super League", "Swiss Challenge League", "Austrian Bundesliga",
        "Austrian 2. Liga",
        "Greek Super League", "Greek Super League 2", "Cypriot First Division",
        "Cypriot Second Division",
        "Czech National Football League", "Chance Liga",
        "Niké Liga", "Slovak 1. Liga", "Slovenian PrvaLiga",
        "Hungarian NB I", "NB I", "NB II",
        "Romanian SuperLiga", "Liga II", "SuperLiga Romania",
        "Bulgarian First League", "Serbian SuperLiga", "Serbian First League",
        "North Macedonian First League", "Montenegrin First League",
        "Kosovo Superliga", "Kosovo First League",
        "Albanian Superiore", "Bosnian Premier League",
        "Ukrainian Premier League", "Ukrainian First League",
        "Belarusian Higher League", "Moldovan Super Liga", "Moldovan Liga 1",
        "Russian Premier League", "Russian First League",
        "Armenian Premier League", "Azerbaijan Premier League",
        "Azerbaijan First Division", "Georgian Erovnuli Liga",
        "Lithuanian A Lyga", "Latvian Virsliga", "Estonian Premium Liiga",
        "Cymru Premier", "NIFL Premiership", "League of Ireland",
        "League of Ireland Premier Division", "League of Ireland First Division",
        "Maltese Premier League", "Luxembourg BGL Ligue",
        "Gibraltar Premier Division", "Andorran Primera Divisio",
        "San Marino Campionato", "Monaco Challenge",
        "Faroese Premier League",
        "Guernsey Priaulx League", "Jersey Football Combination",
        "Isle of Man Premier League",
    ],
    "British Isles": [
        "Premier League", "EFL Championship", "EFL League One", "EFL League Two",
        "Scottish Premiership", "Scottish Championship", "Scottish League One", "Scottish League Two",
        "National League", "Cymru Premier", "NIFL Premiership",
        "League of Ireland", "League of Ireland Premier Division", "League of Ireland First Division",
        "Guernsey Priaulx League", "Jersey Football Combination", "Isle of Man Premier League",
    ],
    "Iberia": [
        "La Liga", "Segunda Division", "Primera Federacion", "Segunda Federacion",
        "Primeira Liga", "Liga Portugal 2",
    ],
    "France": [
        "Ligue 1", "Ligue 2", "Championnat National", "Championnat National 2 - Representative",
    ],
    "Germany": [
        "Bundesliga", "2. Bundesliga", "3. Liga",
    ],
    "Italy": [
        "Serie A", "Serie B", "Serie C", "Serie D - Representative",
    ],
    "Benelux": [
        "Eredivisie", "Eerste Divisie", "Belgian Pro League",
        "Luxembourg BGL Ligue",
    ],
    "Nordics": [
        "Danish Superliga", "Danish 1st Division",
        "Allsvenskan", "Superettan",
        "Eliteserien", "OBOS-ligaen",
        "Veikkausliiga", "Ykkosliiga",
        "Icelandic Besta deild", "Faroese Premier League",
    ],
    "Eastern Europe": [
        "SuperLiga Romania", "Liga II", "SuperLiga Romania",
        "Bulgarian First League", "Serbian SuperLiga", "Serbian First League",
        "North Macedonian First League", "Montenegrin First League",
        "Kosovo Superliga", "Kosovo First League",
        "Albanian Superiore", "Bosnian Premier League",
        "Czech National Football League", "Chance Liga",
        "Niké Liga", "Slovak 1. Liga", "Slovenian PrvaLiga",
        "Hungarian NB I", "NB I", "NB II",
        "Ukrainian Premier League", "Ukrainian First League",
        "Belarusian Higher League", "Moldovan Super Liga", "Moldovan Liga 1",
        "Russian Premier League", "Russian First League",
        "Armenian Premier League", "Azerbaijan Premier League",
        "Azerbaijan First Division", "Georgian Erovnuli Liga",
        "Lithuanian A Lyga", "Latvian Virsliga", "Estonian Premium Liiga",
        "Greek Super League", "Greek Super League 2", "Cypriot First Division",
        "Cypriot Second Division",
    ],
    "South America": [
        "Brasileirao", "Argentine Primera", "Colombian Liga BetPlay",
        "Chilean Primera Division", "Chilean Primera B", "Ecuadorian Serie A",
        "Ecuadorian Serie B", "Peruvian Liga 1", "Peruvian Liga 2",
        "Uruguayan Primera Division", "Uruguayan Segunda Division",
        "Paraguayan Primera Division", "Paraguayan Division Intermedia",
        "Venezuelan Primera Division", "Bolivian Primera Division",
    ],
    "North & Central America": [
        "MLS", "USL Championship", "Liga MX", "Liga de Expansión MX",
        "Canadian Premier League", "Costa Rican Liga FPD",
        "Liga Nacional Guatemala", "Honduran Liga Nacional",
        "Salvadoran Primera Division", "Nicaraguan Liga Primera",
        "Panamanian Liga Panamena", "Liga Dominicana",
        "Jamaican Premier League", "Trinidad Premier Football League",
        "Haitian Championnat National",
    ],
    "Africa": [
        "Botola Pro", "Botola 2", "Egyptian Premier League", "Egyptian Second Division",
        "Tunisian Ligue 1", "Ivorian Ligue 1", "Senegalese Ligue 1",
        "Ghana Premier League", "Nigerian NPFL", "Algerian Ligue 1",
        "DR Congo Linafoot", "Angolan Girabola",
        "South African Premiership", "South African Championship",
        "Kenyan Premier League", "Tanzanian Premier League",
        "Ugandan Premier League", "Zambian Super League",
        "Zimbabwe Premier Soccer League", "Malawian Super League",
        "Botswana Premier League", "Namibian Premier League",
        "Burundian Ligue A", "Rwandan Premier League",
        "Mali Premier League", "Burkina Faso Premier League",
        "Benin Premier Division", "Niger Premier League",
        "Togolese Championnat", "Gambia GFA League",
        "Sierra Leone Premier League", "Guinea-Bissau Championship",
        "Guinean Championnat National", "Congo Ligue 1",
        "Mozambican Moçambola", "Libyan Premier League",
        "Sudanese Premier League", "Liberia First Division",
        "Ethiopian Premier League", "Eritrean Premier League",
        "Djibouti Premier League", "Somalia First Division",
        "South Sudan Champions League", "Comoros Premier League",
        "Equatorial Guinea Primera", "Cape Verde Championship",
        "Mauritania Ligue 1", "Mauritius Premier League",
        "Madagascar Orange Pro League", "Seychelles Premier League",
        "Eswatini Premier League", "Lesotho Premier League",
        "Gabon Championnat National", "São Tome Championship",
    ],
    "Middle East": [
        "Saudi Pro League", "Qatar Stars League", "UAE Pro League",
        "Oman Professional League", "Bahraini Premier League",
        "Kuwait Premier League", "Jordanian Pro League",
        "Lebanese Premier League", "Iraq Stars League", "Iranian Pro League",
        "Syrian Premier League", "Yemen League", "Palestine Premier League",
        "Israel Premier League", "Liga Leumit",
        "Afghan Premier League",
    ],
    "East Asia": [
        "J1 League", "Chinese Super League", "Chinese League One",
        "K League 1", "Hong Kong Premier League", "Singapore Premier League",
        "Taiwan Premier League", "Macau Premier League", "North Korea Liga 1",
        "Mongolia Premier League", "Guam Soccer League",
        "Timor-Leste Liga",
    ],
    "Southeast Asia": [
        "Indonesia Liga 1", "Malaysia Super League",
        "Philippines Football League", "Thai League 1", "V.League 1",
        "Myanmar National League", "Cambodia Premier League",
        "Lao League 1", "Brunei Super League",
    ],
    "South & Central Asia": [
        "I-League", "Indian Super League", "Bangladesh Premier League",
        "Pakistan Premier League", "Nepal A-Division",
        "Sri Lanka Super League", "Maldives Premier League",
        "Bhutan Premier League", "Kazakhstan Premier League",
        "Kazakhstan First Division", "Uzbekistan Super League",
        "Kyrgyzstan Premier League", "Tajikistan Higher League",
        "Turkmenistan High League",
    ],
    "Oceania": [
        "New Zealand National League", "New Caledonia Super Ligue",
        "Tahiti Ligue 1", "Fiji Premier League",
        "Solomon Islands S-League", "Papua New Guinea NSL",
        "Samoa National League", "Vanuatu Port Vila Premier",
        "Tonga Major League", "Cook Islands Round Cup",
    ],
    "Oceania & Caribbean": [
        "New Zealand National League", "New Caledonia Super Ligue",
        "Tahiti Ligue 1", "Fiji Premier League",
        "Solomon Islands S-League", "Papua New Guinea NSL",
        "Samoa National League", "Vanuatu Port Vila Premier",
        "Tonga Major League", "Cook Islands Round Cup",
        "Trinidad Premier Football League", "Jamaican Premier League",
        "Haitian Championnat National", "Liga Dominicana",
        "Guam Soccer League", "Greenland Championship",
        "Bermuda Premier League", "Suriname Topklasse",
        "Aruba Division di Honor", "Curaçao Sekshon Pagá",
        "Bonaire Division Honor",
    ],
}


def _search_all_teams(query, db_dict):
    q = query.lower().strip()
    results = []
    if not q:
        return results
    pat = None
    if re is not None and " " in q:
        words = [w for w in q.split() if w]
        try:
            pat = re.compile("".join("(?=.*" + re.escape(w) + ")" for w in words),
                             re.IGNORECASE)
        except Exception:
            pat = None
    for name, rating in sorted(db_dict.items(), key=lambda x: -x[1]):
        if pat is not None:
            if pat.search(name):
                results.append((name, rating))
        elif q in name.lower():
            results.append((name, rating))
    return results


def _select_team_from_list(items):
    if not items:
        print("  No matches found.")
        return None
    if len(items) == 1:
        print("  Found: {0} ({1})".format(items[0][0], items[0][1]))
        return items[0][0]
    items = sorted(items, key=lambda x: -x[1])
    return _browse_list(items)


def _club_league_search():
    query = input("  Search league name: ").strip()
    if not query:
        return
    q = query.lower()
    matches = [(lg, teams) for lg, teams in CLUB_LEAGUES_DB.items() if q in lg.lower()]
    if not matches:
        print("  No leagues found.")
        return None, None
    if len(matches) == 1:
        lg, teams = matches[0]
        items = sorted(teams.items(), key=lambda x: -x[1])
        name = _browse_list(items)
        if name:
            return name, CLUB_LEAGUES_DB[lg]
        return None, None
    print("\n  Found {0} leagues:".format(len(matches)))
    for i, (lg, teams) in enumerate(sorted(matches, key=lambda x: -len(x[1])), 1):
        print("    {0:2d}. {1} ({2} teams)".format(i, lg, len(teams)))
    print("    0. Back")
    try:
        sel = input("  Select league: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None, None
    if sel == "0":
        return None, None
    try:
        idx = int(sel) - 1
        if 0 <= idx < len(matches):
            lg = sorted(matches, key=lambda x: -len(x[1]))[idx][0]
            items = sorted(CLUB_LEAGUES_DB[lg].items(), key=lambda x: -x[1])
            name = _browse_list(items)
            if name:
                return name, CLUB_LEAGUES_DB[lg]
    except (ValueError, IndexError):
        pass
    return None, None


def _club_browse_region(region_name, league_list):
    cl_teams = {name: rating for name, rating, _ in create_cl_teams()}
    available = []
    seen = set()
    for lg in league_list:
        if lg in CLUB_LEAGUES_DB:
            available.append((lg, CLUB_LEAGUES_DB[lg]))
            seen.add(lg)
        elif lg == "Champions League" or lg not in seen:
            if any(name for name in cl_teams):
                available.append(("Champions League", cl_teams))
                seen.add(lg)
    if not available:
        print("  No leagues in this region.")
        return None, None
    print("\n  {0} Leagues ({1}):".format(region_name, len(available)))
    for i, (lg, teams) in enumerate(available, 1):
        print("    {0:2d}. {1:<35s} ({2} teams)".format(i, lg, len(teams)))
    print("    0. Back")
    try:
        sel = input("  Select league: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None, None
    if sel == "0":
        return None, None
    try:
        idx = int(sel) - 1
        if 0 <= idx < len(available):
            lg, teams = available[idx]
            items = sorted(teams.items(), key=lambda x: -x[1])
            name = _browse_list(items)
            if name:
                return name, teams
    except (ValueError, IndexError):
        pass
    return None, None


def _club_global_search():
    query = input("  Search team name: ").strip()
    if not query:
        return None, None
    q = query.lower()
    results = []
    for lg, teams in CLUB_LEAGUES_DB.items():
        for name, rating in teams.items():
            if q in name.lower():
                results.append((name, rating, lg))
    cl_teams = {name: rating for name, rating, _ in create_cl_teams()}
    for name, rating in cl_teams.items():
        if q in name.lower():
            results.append((name, rating, "Champions League"))
    if not results:
        print("  No teams found.")
        return None, None
    results.sort(key=lambda x: -x[1])
    print("\n  Found {0} teams:".format(len(results)))
    for i, (name, rating, lg) in enumerate(results[:30], 1):
        print("    {0:3d}. {1:<30s} ({2})  [{3}]".format(i, name, rating, lg))
    if len(results) > 30:
        print("    ... and {0} more. Showing top 30.".format(len(results)-30))
    print("    {0}Type a team name to pick it, or 0 to go back".format(' '*3))
    try:
        sel = input("  Select: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None, None
    if sel == "0" or not sel:
        return None, None
    try:
        idx = int(sel) - 1
        if 0 <= idx < min(30, len(results)):
            name, rating, lg = results[idx]
            return name, CLUB_LEAGUES_DB.get(lg, cl_teams)
    except (ValueError, IndexError):
        pass
    for name, rating, lg in results:
        if name.lower() == sel.lower():
            return name, CLUB_LEAGUES_DB.get(lg, cl_teams)
    print("  Not found.")
    return None, None


def select_any_team(prompt="Select a team"):
    while True:
        print("\n{0}".format('=' * 55))
        print("  {0}".format(prompt))
        print("{0}".format('=' * 55))
        print("  1. National Teams")
        print("  2. Club Teams - Browse by Region")
        print("  3. Club Teams - Search Team Name")
        print("  4. Club Teams - Search League Name")
        print("  5. Champions League")
        print("  6. Back")
        try:
            choice = input("  Select: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None, None
        if choice == "1":
            items = sorted(NATIONAL_TEAMS_DB.items(), key=lambda x: -x[1])
            name = _browse_list(items)
            if name:
                return name, NATIONAL_TEAMS_DB
        elif choice == "2":
            region_names = [r for r in _REGION_MAP if r not in (
                "Europe", "British Isles", "Iberia", "France", "Germany",
                "Italy", "Benelux", "Nordics", "Eastern Europe",
                "Oceania & Caribbean",
            )]
            print("\n  Regions:")
            for i, r in enumerate(region_names, 1):
                lg_count = len([l for l in _REGION_MAP[r] if l in CLUB_LEAGUES_DB])
                print("    {0:2d}. {1}".format(i, r))
            print("    0. Back")
            try:
                sel = input("  Select region: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return None, None
            if sel == "0":
                continue
            try:
                idx = int(sel) - 1
                if 0 <= idx < len(region_names):
                    region = region_names[idx]
                    result = _club_browse_region(region, _REGION_MAP[region])
                    if result[0]:
                        return result
            except (ValueError, IndexError):
                pass
        elif choice == "3":
            result = _club_global_search()
            if result[0]:
                return result
        elif choice == "4":
            result = _club_league_search()
            if result[0]:
                return result
        elif choice == "5":
            cl_teams = {name: rating for name, rating, _ in create_cl_teams()}
            items = sorted(cl_teams.items(), key=lambda x: -x[1])
            name = _browse_list(items)
            if name:
                return name, cl_teams
        elif choice == "6":
            return None, None
    return None, None


# ====================================================================
# MATCH DATABASE
# ====================================================================

class MatchDatabase:
    def __init__(self):
        self.matches = []

    def add_match(self, team1_name, team2_name, goals1, goals2, stage):
        self.matches.append({
            "team1": team1_name, "team2": team2_name,
            "goals1": goals1, "goals2": goals2,
            "stage": stage, "timestamp": datetime.now(),
        })

    def get_team_matches(self, team_name):
        return [m for m in self.matches if m["team1"] == team_name or m["team2"] == team_name]

    def as_dataframe(self):
        return pd.DataFrame(self.matches)

# ====================================================================
# MATCH SIMULATION
# ====================================================================

def _record_result(team1, team2, goals1, goals2):
    if goals1 > goals2:
        team1.wins += 1; team1.points += 3
        team2.losses += 1
    elif goals2 > goals1:
        team2.wins += 1; team2.points += 3
        team1.losses += 1
    else:
        team1.draws += 1; team1.points += 1
        team2.draws += 1; team2.points += 1
    team1.gf += goals1; team1.ga += goals2
    team2.gf += goals2; team2.ga += goals1


def _update_elo(team1, team2, goals1, goals2, elo_system):
    if elo_system:
        elo_system.update(team1, team2, goals1, goals2)
        team1.elo = elo_system.get_rating(team1.name)
        team2.elo = elo_system.get_rating(team2.name)


def _record_db(team1, team2, goals1, goals2, match_db, stage):
    if match_db:
        match_db.add_match(team1.name, team2.name, goals1, goals2, stage)


def _predict_prematch_xg(team1, team2):
    """Forecast pre-match xG from team quality and Elo, decoupled from the
    actual match outcome (v9.0: the header used to echo the post-match xG).
    The engine's xG output scales with absolute team quality (a mid-quality
    tie scores far less than Brazil-Argentina), so the total is fitted to
    quality, then split by Elo strength."""
    q1 = team1.get_technical_avg() + team1.get_mental_avg() + team1.get_physical_avg()
    q2 = team2.get_technical_avg() + team2.get_mental_avg() + team2.get_physical_avg()
    # v9.2: recalibrated against realized engine output (fitted over 600
    # national-team matches: total = 0.0303*q + 2.015, Elo split k ~ 300).
    # The old 0.05*q + 0.435 formula under-forecast totals by ~40% (1.72
    # predicted vs 2.77 realized).
    # v12.4: the old total rose with q1+q2 alone, so it put its biggest
    # number on the two best squads (3.6 for Argentina-France) while the
    # engine plays those games tight (2.4 realised). Two strong sides
    # cancel each other out: the quality sum now pulls the total DOWN and
    # only the gap between them pushes it up. Fitted on 12 fixtures x 12
    # matches, R2 0.67.
    total = 3.338 - 0.02236 * (q1 + q2) + 0.05029 * abs(q1 - q2)
    total = float(np.clip(total, 1.8, 4.2))
    share1 = 1.0 / (1.0 + np.exp(-(team1.elo - team2.elo) / 300.0))
    return total * share1, total * (1.0 - share1)


def _print_header(team1, team2, xg1, xg2):
    print("\n" + "=" * 60)
    print("  {0} vs {1}".format(team1.name, team2.name))
    print("=" * 60)
    print("  Elo: {0} - {1}".format(int(team1.elo), int(team2.elo)))
    print("  Pre-match xG: {0:.2f} - {1:.2f}".format(xg1, xg2))
    _print_form_line(team1)
    _print_form_line(team2)
    print("=" * 60)


def _print_form_line(team):
    bits = []
    if team.win_streak >= 3:
        bits.append("{0}-game winning streak".format(team.win_streak))
    elif team.loss_streak >= 3:
        bits.append("{0}-game losing streak".format(team.loss_streak))
    else:
        bits.append("form streak {0:+d}".format(team.form_streak))
    if team.last_result is not None:
        bits.append("last result: {0}".format(team.last_result))
    print("  {0}: {1}".format(team.name, ", ".join(bits)))


@lru_cache(maxsize=512)
def _fmt_minute(m):
    m = int(round(m))
    if m > 90:
        return "90+{0}".format(m - 90)
    return str(m)


def _parse_goal_entry(gs):
    """Normalise a goal_summary entry from any historical layout to a single
    shape: (minute:int, scorer_name:str, is_pen:bool, is_og:bool,
    assist_name:str|None, is_sub:bool).

    goal_summary has been written three different ways over the years:
      - engine live goals:  (minute, scorer_name, tag, assist_str)
      - score-fill goals:   (scorer_name, minute, tag, assist_str)
      - Team.add_goal:      (player, minute, is_pen, is_og, assist, is_sub)
    Sorting those raw tuples together pushes a player name into the minute slot
    and crashes the display (int vs str)."""
    if not gs:
        return 0, "Unknown", False, False, None, False
    if len(gs) == 6:
        player, m, is_pen, is_og, assist, is_sub = gs
        name = getattr(player, "name", str(player))
        return int(round(m)), name, bool(is_pen), bool(is_og), \
            (assist.name if assist is not None else None), bool(is_sub)
    if len(gs) == 4:
        a, b, tag, assist_str = gs
        if isinstance(a, (int, float)):
            m, name = a, b
        else:
            m, name = b, a
        tag = tag or ""
        is_pen = "pen" in tag.lower() or "penalty" in tag.lower() or "pen" in tag
        is_og = "(og)" in tag.lower() or "own goal" in tag.lower()
        a_name = None
        if assist_str and str(assist_str).startswith(" a/s "):
            a_name = str(assist_str)[len(" a/s "):]
        return int(round(m)), name, is_pen, is_og, a_name, False
    return 0, "Unknown", False, False, None, False


def _print_match_summary(team1, team2):
    """Compact post-match summary line, e.g.:

        Inter Milan 2-1 Juventus
        M. Thuram 21', 90+2'      Yildiz 54'
    """
    def _scorer_blocks(team):
        from collections import OrderedDict
        agg = OrderedDict()
        for gs in team.goal_summary:
            m, name, is_pen, is_og, a_name, is_sub = _parse_goal_entry(gs)
            if name == "Unknown":
                continue
            mod = ""
            if is_og:
                mod = " (og)"
            elif is_pen:
                mod = " (pen)"
            agg.setdefault(name, []).append((m, mod))
        blocks = []
        for scorer, rows in agg.items():
            markers = []
            for m, mod in sorted(rows, key=lambda x: x[0]):
                markers.append("{0}'{1}".format(_fmt_minute(m), mod))
            blocks.append("{0} {1}".format(scorer, ", ".join(markers)))
        return blocks

    g1, g2 = team1.goals, team2.goals
    print("\n  {0} {1}-{2} {3}".format(team1.name, g1, g2, team2.name))
    left = _scorer_blocks(team1)
    right = _scorer_blocks(team2)
    left_str = "  ".join(left)
    right_str = "  ".join(right)
    if left_str or right_str:
        team2_col = len("{0} {1}-{2} ".format(team1.name, g1, g2))
        pad = max(1, team2_col - len(left_str))
        print("  {0}{1}{2}".format(left_str, " " * (pad if left_str else 0), right_str))


def _print_goals(team1, team2, reds=None):
    # goal_summary format: (player, minute, is_pen, is_og, assist, is_sub)
    def _fmt_goal(gs, tname):
        m, name, is_pen, is_og, a_name, is_sub = _parse_goal_entry(gs)
        tag = " (pen)" if is_pen else " (og)" if is_og else ""
        return (m, name, tag)
    
    all_goals = (
        [(m, scorer_name, team1.name, penalty) for m, scorer_name, penalty in [_fmt_goal(gs, team1.name) for gs in team1.goal_summary]] +
        [(m, scorer_name, team2.name, penalty) for m, scorer_name, penalty in [_fmt_goal(gs, team2.name) for gs in team2.goal_summary]]
    )
    all_events = list(all_goals)
    if reds:
        for team_name, minute, player_name in reds:
            all_events.append((minute, "RED CARD: {0}".format(str(player_name)), team_name, ""))
    # v10.7: substitutions are not listed here - the commentary already prints
    # "SUBSTITUTION: ..." for each one, so this block printed them twice.
    all_events.sort()
    if all_events:
        for minute, scorer, tname, penalty in all_events:
            # v9.2: an own goal is logged on the benefiting team's summary but
            # the scorer plays for the other side - label him with his real team.
            shown = tname
            if penalty == " (og)":
                shown = team2.name if tname == team1.name else team1.name
            print("  {0:>5}' {1} ({2}){3}".format(_fmt_minute(minute), scorer, shown, penalty))
    else:
        print("  No goals scored.")


def _print_stats(team1, team2, xg1, xg2, corners1=None, corners2=None,
                 woodwork1=None, woodwork2=None, offsides1=None, offsides2=None,
                 own_goals1=None, own_goals2=None):
    print("\n  {0:20s} {1:>14s}  {2:>14s}".format('', team1.name, team2.name))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Shots', team1.shots, team2.shots))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('On target', team1.shots_on_target, team2.shots_on_target))
    print("  {0:20s} {1:>13.1f}%  {2:>13.1f}%".format('Possession', team1.possession, team2.possession))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Fouls', team1.fouls, team2.fouls))
    if corners1 is not None and corners2 is not None:
        print("  {0:20s} {1:>14d}  {2:>14d}".format('Corners', corners1, corners2))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Yellow cards', team1.yellow_cards, team2.yellow_cards))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Red cards', team1.red_cards, team2.red_cards))
    print("  {0:20s} {1:>14.2f}  {2:>14.2f}".format('xG', xg1, xg2))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Woodwork', woodwork1 or 0, woodwork2 or 0))
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Offsides', offsides1 or 0, offsides2 or 0))
    if own_goals1 is not None and own_goals2 is not None:
        print("  {0:20s} {1:>14d}  {2:>14d}".format('Own goals', own_goals1, own_goals2))


def _print_match_context(team1, team2, r):
    print("\n  Match context:")
    print("  {0:20s} {1:>13.2f}  pressure {2:.2f} vs {3:.2f}".format('Importance', r.get('importance', 0.5), r['pressure'][0], r['pressure'][1]))
    bs = r.get("ball_states") or {}
    print("  {0:20s} loose {1} | rebound {2} | deflection {3} | second ball {4}".format('Ball states', bs.get('LOOSE', 0), bs.get('REBOUND', 0), bs.get('DEFLECTION', 0), bs.get('SECOND_BALL', 0)))
    tf = r.get("tactical_fouls") or [0, 0]
    print("  {0:20s} {1:>14d}  {2:>14d}".format('Tactical fouls', tf[0], tf[1]))
    mmt = r.get("momentum") or [0.0, 0.0]
    mw = r.get("momentum_waves") or []
    print("  {0:20s} {1}: {2:+.2f}   {3}: {4:+.2f}".format('Momentum', team1.name, mmt[0], team2.name, mmt[1]))
    if mw:
        parts = []
        for s, e, t in mw:
            parts.append("{0}'–{1}' {2}".format(s, e, team1.name if t == 0 else team2.name))
        print("  {0:20s} {1} ({2})".format('Waves', len(mw), ', '.join(parts)))
    mm = r.get("marker_map") or {}
    if mm:
        for team, opp in ((team1, team2), (team2, team1)):
            cands = [p for p in team.on_pitch() if p.position in ("ST", "LW", "RW")]
            atk = max(cands, key=lambda p: p.rating) if cands else None
            if atk and mm.get(atk.name):
                print("  {0} ({1}) man-marked by {2} ({3})".format(atk.name, team.name, mm[atk.name], opp.name))

    print("  {0:20s} {1}".format('Weather', r.get('weather', 'Clear'))
          + ("  (neutral venue)" if r.get("neutral_venue") else "")
          + ("  (DERBY)" if r.get("derby") else ""))
    if r.get("occasion"):
        print("  {0:20s} {1}".format('Occasion', r['occasion']))
    if r.get("attendance"):
        print("  {0:20s} {1:,}".format('Attendance', r['attendance']))
    sk = r.get("skill_events") or []
    if sk:
        print("  {0:20s} {1}".format('Skill moments', ', '.join(
            "{0}' {1} ({2})".format(m, p, k.split("SKILL_")[-1].replace("_", " ").title())
            for m, p, _phase, k in sk[:6])))
    talks = r.get("ht_talks") or []
    if talks:
        for tidx, diff, plan in talks:
            who = team1.name if tidx == 0 else team2.name
            print("  HT talk ({0} {1:+d}): {2}".format(who, diff, plan))
    for i, lab in ((0, "vs " + team2.name), (1, "vs " + team1.name)):
        if r.get("matchup" + str(i)):
            print("  {0:20s} {1}: {2}".format('Matchup', team1.name if i == 0 else team2.name, r['matchup' + str(i)]))
    inj = r.get("injuries") or []
    if inj:
        for minute, tname, pname, sev in inj:
            print("  Injury {0}' {1} ({2}) - {3}".format(minute, pname, tname, sev))
    varc = r.get("var_checks") or []
    if varc:
        for minute, t_idx, upheld in varc:
            who = team1.name if t_idx == 0 else team2.name
            print("  VAR {0}': {1} goal ({2})".format(minute, 'disallowed' if upheld else 'upheld', who))
    stp = r.get("stoppage") or [0, 0]
    # v12.4: the first half ends at 45' with no added minutes, so the old
    # "3' + 7'" line claimed a first-half stoppage the clock never played.
    print("  {0:20s} {1}'".format('Added time (2nd half)', stp[1]))


def _compute_match_ratings(team, goals_conceded):
    """Rate each player on what he did in THIS match (v11.4).

    The old model started every player from his squad rating, so a strong side
    that lost still out-rated the winners, and a keeper with a clean sheet
    could sit below the keeper he beat. Result, saves, cards and the minutes
    actually played now decide more of the score than reputation does.
    """
    ratings = []
    clean_sheet = goals_conceded == 0
    off_names = {e[1] for e in team.subs_events}
    on_names = {e[2] for e in team.subs_events}
    starters = [p for p in team.players[:11]]
    subs_on = [p for p in team.players[11:] if p.name in on_names]
    played = starters + subs_on
    team_avg = team.avg_rating()
    # v11.4: the scoreline is part of every performance.  A winning side gets
    # a small lift, a losing side a small drag; a heavy defeat drags more.
    margin = team.goals - goals_conceded
    if margin > 0:
        result_bonus = 0.25 + min(0.10, (margin - 1) * 0.05)
    elif margin < 0:
        result_bonus = -0.28 - min(0.10, (-margin - 1) * 0.05)
    else:
        result_bonus = 0.0
    for p in played:
        # Reputation is only a small anchor now: most players start near 6.2.
        base = 6.15 + (p.rating - 72) / 42.0
        performance = 0.0
        performance += min(0.25, p.key_passes * 0.05)
        performance += min(0.20, (p.tackles_won + p.interceptions) * 0.015)
        if p.position == "GK":
            # v11.5: a busy keeper earns more.  The old cap (0.45) flattened a
            # seven-save night into the same bonus as two saves, so a quiet
            # clean sheet could out-rate a keeper who had actually worked.
            performance += min(1.10, p.saves * 0.12)
            # v11.8: a shootout is part of the night.  A keeper who saves two
            # spot kicks gets a small lift; the saves stay out of p.saves so the
            # match save count and clean-sheet logic do not change.
            performance += min(0.60, getattr(p, "shootout_saves", 0) * 0.25)
        quality_bonus = (team_avg - 75) / 250.0
        performance += quality_bonus
        if p.goals > 0:
            performance += 0.65 * p.goals
        if p.assists > 0:
            performance += 0.40 * p.assists
        if p.passes_attempted > 0:
            pass_acc = p.passes_completed / p.passes_attempted
            performance += (pass_acc - 0.80) * 0.35
        if p.tackles_won + p.tackles_lost > 0:
            tack_rate = p.tackles_won / (p.tackles_won + p.tackles_lost)
            performance += (tack_rate - 0.50) * 0.3
        if p.interceptions > 3:
            performance += 0.10
        if p.dribbles_attempted > 0:
            drib_rate = p.dribbles_completed / p.dribbles_attempted
            performance += (drib_rate - 0.40) * 0.2
        fatigue_penalty = (100 - p.stamina) / 400.0
        performance -= fatigue_penalty
        if p.position == "GK":
            if clean_sheet:
                # v11.5: the clean sheet is worth less on its own and a little
                # more when the keeper also made saves.  One save plus a clean
                # sheet no longer beats a seven-save shutout.
                performance += 0.30 + min(0.15, p.saves * 0.03)
            else:
                performance -= 0.20 * goals_conceded
        elif p.position in ("CB", "LB", "RB"):
            if clean_sheet:
                performance += 0.12
            else:
                performance -= 0.06 * goals_conceded
        # v11.4: a booking and a sending-off are part of the performance.
        performance -= 0.04 * p.yellow_cards
        if p.red_cards:
            performance -= 0.75
        performance += result_bonus
        final = float(np.clip(base + performance, 4.0, 10.0))
        tag_parts = []
        if p.name in off_names:
            tag_parts.append("off")
        elif p.name in on_names:
            tag_parts.append("sub")
        if p.red_cards:
            tag_parts.append("red")
        achievements = []
        if p.goals >= 3:
            achievements.append("Hat-trick")
        elif p.goals == 2:
            achievements.append("Brace")
        elif p.goals == 1:
            achievements.append("Goal")
        if p.assists >= 2:
            achievements.append("{0} Assists".format(p.assists))
        elif p.assists == 1:
            achievements.append("Assist")
        if p.position == "GK" and clean_sheet:
            achievements.append("Clean Sheet")
        elif p.position in ("CB", "LB", "RB") and clean_sheet:
            achievements.append("Clean Sheet")
        if p.position == "GK" and p.saves > 0:
            achievements.append("{0} save{1}".format(p.saves, "" if p.saves == 1 else "s"))
        if achievements:
            tag_parts.extend(achievements)
        if tag_parts:
            tag = " (" + ", ".join(tag_parts) + ")"
        else:
            tag = ""
        ratings.append((p.name + tag, p.position, round(final, 1)))
    ratings.sort(key=lambda x: -x[2])
    return ratings


def _print_ratings(team, goals_conceded):
    ratings = _compute_match_ratings(team, goals_conceded)
    print("\n  PLAYER RATINGS — {0}".format(team.name))
    print("  {0:<20s} {1:>4s}  {2:>6s}".format('Player', 'Pos', 'Rating'))
    print("  {0}".format('-'*34))
    for name, pos, r in ratings:
        bar = "#" * int(r)
        print("  {0:<20s} {1:>4s}  {2:>5.1f}  {3}".format(name, pos, r, bar))
    return ratings


def _compute_awards(team1, team2, engine, goals1, goals2, ratings=None):
    awards = {}
    all_players = []
    gc1 = goals2
    gc2 = goals1
    on1 = {e[2] for e in team1.subs_events}
    on2 = {e[2] for e in team2.subs_events}
    # v11.4: a player taken off still had a match, so he stays eligible for the
    # end-of-match awards.  The old list dropped every substituted starter,
    # which let a losing forward win Best Attacker over a subbed-off brace.
    for p in team1.players[:11]:
        all_players.append((p, team1.name, gc1))
    for p in team1.players[11:]:
        if p.name in on1:
            all_players.append((p, team1.name, gc1))
    for p in team2.players[:11]:
        all_players.append((p, team2.name, gc2))
    for p in team2.players[11:]:
        if p.name in on2:
            all_players.append((p, team2.name, gc2))

    ratings = ratings if ratings is not None else (
        _compute_match_ratings(team1, gc1) + _compute_match_ratings(team2, gc2))
    if ratings:
        best = max(ratings, key=lambda x: x[2])
        # v11.4: show the plain player name - the achievement tag belongs in
        # the ratings table, not between the name and the position.
        awards["MOTM"] = "{0} ({1}) — {2}".format(best[0].split(" (")[0], best[1], best[2])

    if engine.goal_details:
        def goal_quality(g):
            if g["is_penalty"] or g.get("is_own_goal"):
                return -10
            xg_score = -g["xg"] * 10
            chain_bonus = g["chain_length"] * 2
            type_bonus = {"top_corner": 5, "long_range": 4, "volley": 4,
                          "chip": 3, "header_far": 3, "header_mid": 2,
                          "header_close": 1, "one_on_one": 3,
                          "finesse": 3, "power_strike": 2,
                          "close_range": 1, "penalty": -10,
                          "tap_in": 0}.get(g["shot_type"], 0)
            return xg_score + chain_bonus + type_bonus
        # v11.4: an own goal is never Goal of the Match - the scorer plays for
        # the side that conceded it, so the award had the wrong team as well.
        scored_goals = [g for g in engine.goal_details
                        if not g.get("is_own_goal") and not g.get("is_penalty")]
        best_goal = max(scored_goals, key=goal_quality) if scored_goals else None
        if best_goal is not None:
            assist_str = " (assist: {0})".format(best_goal['assist']) if best_goal["assist"] else ""
            route_str = ", {0}".format(best_goal['route'].replace('_', ' ')) if best_goal.get("route") and best_goal["route"] != "open_play" and best_goal["route"] != best_goal.get("shot_type") else ""
            minute_text = (str(best_goal["minute"]) if best_goal.get("extra_time")
                           else _fmt_minute(best_goal['minute']))
            # v12.4: do not advertise the xG of a goal that barely had a
            # chance. A 0.02 "goal of the match" is really the only goal.
            if best_goal['xg'] >= 0.05:
                detail = "({0:.2f} xG, {1}-pass move)".format(
                    best_goal['xg'], best_goal['chain_length'])
            else:
                detail = "(a rare strike, {0}-pass move)".format(best_goal['chain_length'])
            awards["GOTM"] = (
                "{0} ({1}) — {2}{3} in {4}' {5}{6}".format(best_goal['scorer'], best_goal['team'], best_goal['shot_type'].replace('_', ' '), route_str, minute_text, detail, assist_str)
            )

    def defensive_score(p, gc):
        score = 0.0
        score += p.tackles_won * 3.0
        score += p.interceptions * 2.5
        score += p.aerials_won * 1.5
        # v11.7: a defender under siege can pile up tackles and headers while his
        # side concedes three, so volume alone made him Best Defender too often.
        # Each goal conceded now costs the back line and keeper part of the score.
        if p.position in ("CB", "LB", "RB") and gc > 0:
            score -= 5.0 * gc
        elif p.position in ("CM", "CDM", "CAM") and gc > 0:
            # v12.4: a midfielder who concedes five can no longer win Best
            # Defender on tackle volume alone (Tchouaméni, 33 pts, 0-5 loss).
            score -= 3.0 * gc
        elif p.position == "GK" and gc > 0:
            score -= 3.0 * gc
        if p.position in ("CB", "LB", "RB") and gc == 0:
            score += 8.0
        elif p.position == "GK":
            score += p.saves * 2.5
            if gc == 0:
                score += 6.0
        elif p.position in ("CM", "CDM"):
            score += p.interceptions * 1.0
            score += p.tackles_won * 1.0
        if p.position in ("CB", "LB", "RB", "CDM", "CM", "GK"):
            score += p.passes_completed * 0.05
        if p.minutes_played > 0:
            score *= (p.minutes_played / 90.0)
        return score

    def attacking_score(p):
        score = 0.0
        score += p.goals * 5.0
        score += p.assists * 3.5
        score += p.shots_on_target * 1.5
        score += p.shots * 0.5
        score += p.key_passes * 2.0
        score += p.dribbles_completed * 1.0
        if p.minutes_played > 0:
            score *= (p.minutes_played / 90.0)
        return score

    bdp_candidates = [(p, tn, gc, defensive_score(p, gc))
                      for p, tn, gc in all_players
                      if p.position in ("GK", "CB", "LB", "RB", "CDM", "CM")
                      and defensive_score(p, gc) > 0 and p.red_cards == 0]
    if bdp_candidates:
        bdp = max(bdp_candidates, key=lambda x: x[3])
        awards["BDPOTM"] = "{0} ({1}) — {2} [{3:.1f} pts]".format(bdp[0].name, bdp[0].position, bdp[1], bdp[3])

    # v10.7: only attackers can win this - a left-back used to take it on
    # pass volume alone while every forward stayed on zero.
    bap_candidates = [(p, tn, attacking_score(p))
                      for p, tn, gc in all_players
                      if p.position in ("ST", "LW", "RW", "CM", "CAM", "CF", "SS")
                      and attacking_score(p) > 0 and p.red_cards == 0]
    if bap_candidates:
        bap = max(bap_candidates, key=lambda x: x[2])
        contributions = []
        if bap[0].goals > 0:
            contributions.append("{0}G".format(bap[0].goals))
        if bap[0].assists > 0:
            contributions.append("{0}A".format(bap[0].assists))
        if bap[0].shots_on_target > 0:
            contributions.append("{0} SoT".format(bap[0].shots_on_target))
        if bap[0].key_passes > 0:
            contributions.append("{0} KP".format(bap[0].key_passes))
        contrib_str = ", ".join(contributions) if contributions else ""
        contrib_suffix = " ({0})".format(contrib_str) if contrib_str else ""
        awards["BAPOTM"] = "{0} ({1}) — {2} [{3:.1f} pts]{4}".format(bap[0].name, bap[0].position, bap[1], bap[2], contrib_suffix)

    return awards


def _print_awards(awards):
    if not awards:
        return
    print("\n" + "=" * 60)
    print("  POST-MATCH AWARDS")
    print("=" * 60)
    labels = [
        ("MOTM", "MAN OF THE MATCH"),
        ("GOTM", "GOAL OF THE MATCH"),
        ("BDPOTM", "BEST DEFENSIVE PLAYER"),
        ("BAPOTM", "BEST ATTACKING PLAYER"),
    ]
    for key, label in labels:
        if key in awards:
            print("  {0}: {1}".format(label, awards[key]))
    print("=" * 60)



def simulate_match(team1, team2, commentate=True, tournament_mode=False,
                   elo_system=None, match_db=None, stage="Group Stage",
                   knockout=False, pressure_override=None, visuals=None):
    team1.reset_match_stats(tournament_mode=tournament_mode, rest_days=2)
    team2.reset_match_stats(tournament_mode=tournament_mode, rest_days=2)

    engine = RealisticMatchEngine()
    r = engine.simulate_match(team1, team2, stage, pressure_override=pressure_override)
    # v11.6: keep the regulation goal details on the teams.  A knockout tie
    # goes to a fresh extra-time engine, which had no goal list, so Goal of the
    # Match disappeared from every shootout report.
    for t in (team1, team2):
        t._last_goal_details = list(engine.goal_details)

    goals1, goals2 = r["goals1"], r["goals2"]

    # substitutions are handled live inside the engine (v7.3)
    engine.substitutions = list(team1.subs_events) + list(team2.subs_events)

    # v11.4: the engine already drained stamina and counted minutes block by
    # block, only for the men on the pitch.  The old loop added a second 90
    # minutes to everyone, so a 10-minute substitute was rated and paid for a
    # full match.  Leave the live totals alone; just tidy the float minutes.
    for p in team1.players + team2.players:
        p.minutes_played = int(round(p.minutes_played))

    if tournament_mode:
        for p in team1.players:
            p.match_load = p.minutes_played
            p.tournament_stamina = p.stamina
        for p in team2.players:
            p.match_load = p.minutes_played
            p.tournament_stamina = p.stamina

    team1.shots = r["shots1"]
    team2.shots = r["shots2"]
    team1.shots_on_target = r["sot1"]
    team2.shots_on_target = r["sot2"]
    team1.possession = r["poss1"]
    team2.possession = r["poss2"]
    team1.fouls = r["fouls1"]
    team2.fouls = r["fouls2"]
    team1.yellow_cards = r["cards1"]
    team2.yellow_cards = r["cards2"]
    team1.red_cards = r["red1"]
    team2.red_cards = r["red2"]

    # Team goals and goal_summary already synced in engine._build_result
    # Ensure local variables match
    goals1, goals2 = team1.goals, team2.goals

    gk1 = team1.get_gk()
    gk2 = team2.get_gk()

    reds = []
    for rc_minute, rc_name, rc_team in engine.red_card_log:
        reds.append((rc_team, int(rc_minute), rc_name))

    _record_result(team1, team2, goals1, goals2) if not (knockout and goals1 == goals2) else None
    if not (knockout and goals1 == goals2):
        _update_elo(team1, team2, goals1, goals2, elo_system)
    _record_db(team1, team2, goals1, goals2, match_db, stage)

    if commentate and not tournament_mode:
        pxg1, pxg2 = _predict_prematch_xg(team1, team2)
        _print_header(team1, team2, pxg1, pxg2)
        if engine.events:
            print("\n  MATCH COMMENTARY:")
            for ev_minute, ev_text in sorted(engine.events, key=lambda e: e[0]):
                print("  {0:>5}' {1}".format(_fmt_minute(ev_minute), ev_text))
        _print_goals(team1, team2, reds)

    if goals1 == goals2:
        if commentate and not tournament_mode:
            print("\n  90' RESULT: {0} {1} - {2} {3}".format(team1.name, goals1, goals2, team2.name))
            _print_match_summary(team1, team2)
            _print_stats(team1, team2, r["xg1"], r["xg2"], r["corners1"], r["corners2"],
                         r["woodwork"][0], r["woodwork"][1], r["offsides"][0], r["offsides"][1],
                         r["own_goals"][0], r["own_goals"][1])
            _print_match_context(team1, team2, r)
        # v8.1: a knockout draw means extra time is coming - hold the final
        # ratings until the extra-time goals are recorded or they'd miss goals
        if commentate and not knockout:
            ratings_all = _print_ratings(team1, goals2) + _print_ratings(team2, goals1)
            awards = _compute_awards(team1, team2, engine, goals1, goals2, ratings_all)
            _print_awards(awards)
        if visuals:
            _render_visuals(r, team1, team2, visuals)
        return None

    if commentate and not tournament_mode:
        print("\n  FT: {0} {1} - {2} {3}".format(team1.name, goals1, goals2, team2.name))
        winner = team1.name if goals1 > goals2 else team2.name
        print("  {0} win!".format(winner))
        _print_match_summary(team1, team2)
        _print_stats(team1, team2, r["xg1"], r["xg2"], r["corners1"], r["corners2"],
                     r["woodwork"][0], r["woodwork"][1], r["offsides"][0], r["offsides"][1],
                     r["own_goals"][0], r["own_goals"][1])
        _print_match_context(team1, team2, r)
    if commentate:
        ratings_all = _print_ratings(team1, goals2) + _print_ratings(team2, goals1)
        awards = _compute_awards(team1, team2, engine, goals1, goals2, ratings_all)
        _print_awards(awards)

    if visuals:
        _render_visuals(r, team1, team2, visuals)

    return team1 if goals1 > goals2 else team2


def _render_visuals(r, team1, team2, mode):
    """Optional post-match visuals (v10.5). Lazily imports soccer_visuals so
    the text sim never depends on matplotlib/pygame being installed."""
    try:
        from soccer_visuals import render_static_strip, render_pygame_replay
    except Exception:
        print("\n  [soccer_visuals.py not found - skipping visuals]")
        return
    if mode in ("static", "both"):
        render_static_strip(r, team1, team2)
    if mode in ("replay", "both"):
        render_pygame_replay(r, team1, team2)


def simulate_extra_time(team1, team2, commentate=True, elo_system=None,
                        match_db=None):
    if commentate:
        print("\n  EXTRA TIME (30 min)")

    engine = RealisticMatchEngine()

    base_xg1 = 0.0
    base_xg2 = 0.0
    elo_diff = team1.elo - team2.elo
    share1 = 1.0 / (1.0 + np.exp(-elo_diff / 200.0))
    # v9.2: real extra time is rarely decisive. Of World Cup knockout games
    # that reach ET (full 30-min era, no golden goal), 61-65% still finish
    # level and go to penalties - tired teams produce very few goals (real ET
    # averages ~0.6 total xG for an even tie, not the ~0.9-1.0 that an
    # unscaled 30-minute rate implies). The old 1.3 (v8.1) over-corrected by
    # treating "half the 90-minute rate" as the whole story; it made ET decide
    # far more games than it does in real life. Target ~0.30 xg per team for
    # an even tie so ~60% of ET games stay level.
    base_xg1 = 0.80 * share1 * 0.90
    base_xg2 = 0.80 * (1 - share1) * 0.90

    fat1 = team1.avg_fatigue()
    fat2 = team2.avg_fatigue()
    xg1 = base_xg1 * fat1
    xg2 = base_xg2 * fat2

    goals1_et = int(stats.poisson.rvs(max(0.15, xg1)))
    goals2_et = int(stats.poisson.rvs(max(0.15, xg2)))

    t1 = team1; t2 = team2
    # NB: goals are added below via assign_scorers() -> Team.add_goal(),
    # which already increments team.goals - do NOT add them here again.
    # v8.9: snapshot where regulation ended so the ET listing below only
    # prints goals scored during the 30 minutes, never stoppage-time ones.
    et_start1 = len(t1.goal_summary)
    et_start2 = len(t2.goal_summary)

    times1 = sorted([random.randint(91, 120) for _ in range(goals1_et)])
    times2 = sorted([random.randint(91, 120) for _ in range(goals2_et)])

    # v11.6: build goal details for extra time too, then merge them with the
    # regulation list so awards (Goal of the Match) survive extra time and the
    # penalty shootout.  Extra-time chances have no shot model, so use a
    # typical value; the old code lost every goal by starting a fresh engine.
    et_details = []

    def _add_et_goal(team, opp, n_goals, times):
        for player, minute, is_pen, is_og, assist, is_sub in engine.assign_scorers(team, n_goals, times, opp):
            team.add_goal(player, minute, is_pen, is_og, assist, is_sub)
            et_details.append({
                "minute": int(round(minute)), "scorer": player.name,
                "team": team.name, "xg": 0.80 if is_pen else 0.30,
                "shot_type": "penalty" if is_pen else "open_play_mid",
                "chain_length": 3,
                "assist": (assist.name if assist else None) if not is_og else None,
                "is_penalty": is_pen,
                "route": "penalty" if is_pen else "open_play",
                "is_own_goal": is_og, "is_sub": bool(is_sub),
                "sub_goal": bool(is_sub),
                # v11.6: 91-120 is extra time, not regulation stoppage, so the
                # Goal of the Match line must not print it as "90+28".
                "extra_time": True,
            })

    _add_et_goal(t1, t2, goals1_et, times1)
    _add_et_goal(t2, t1, goals2_et, times2)
    engine.goal_details = list(getattr(t1, "_last_goal_details", []) or []) + et_details

    team1.drain_all_stamina(30)
    team2.drain_all_stamina(30)

    if commentate:
        print("  ET goals: +{0}-{1}  (agg {2}-{3})".format(goals1_et, goals2_et, t1.goals, t2.goals))
        # v8.9 fix: only list goals actually scored during extra time. A
        # regulation stoppage-time goal (e.g. 90+5' recorded as minute 95) must
        # NOT be re-printed as an ET goal just because its minute is > 90.
        for gs in t1.goal_summary[et_start1:]:
            m, s, is_pen, is_og, a_name, is_sub = _parse_goal_entry(gs)
            tag = " (pen)" if is_pen else " (og)" if is_og else ""
            print("  {0}' {1} ({2}){3}".format(m, s, t1.name, tag))
        for gs in t2.goal_summary[et_start2:]:
            m, s, is_pen, is_og, a_name, is_sub = _parse_goal_entry(gs)
            tag = " (pen)" if is_pen else " (og)" if is_og else ""
            print("  {0}' {1} ({2}){3}".format(m, s, t2.name, tag))

    _update_elo(t1, t2, t1.goals, t2.goals, elo_system)
    _record_db(t1, t2, t1.goals, t2.goals, match_db, "Knockout-ET")

    # v8.1: player ratings/awards are computed AFTER extra-time goals so a
    if t1.goals > t2.goals:
        if commentate:
            print("  {0} win in extra time!".format(t1.name))
            ratings_all = _print_ratings(t1, t2.goals) + _print_ratings(t2, t1.goals)
            awards = _compute_awards(t1, t2, engine, t1.goals, t2.goals, ratings_all)
            _print_awards(awards)
        return t1
    elif t2.goals > t1.goals:
        if commentate:
            print("  {0} win in extra time!".format(t2.name))
            ratings_all = _print_ratings(t1, t2.goals) + _print_ratings(t2, t1.goals)
            awards = _compute_awards(t1, t2, engine, t1.goals, t2.goals, ratings_all)
            _print_awards(awards)
        return t2
    else:
        if commentate:
            print("  Still level — penalties!")
        winner = simulate_penalties(t1, t2, commentate, reg_g1=t1.goals, reg_g2=t2.goals)
        if commentate:
            ratings_all = _print_ratings(t1, t2.goals) + _print_ratings(t2, t1.goals)
            awards = _compute_awards(t1, t2, engine, t1.goals, t2.goals, ratings_all)
            _print_awards(awards)
        return winner
def simulate_penalties(team1, team2, commentate=True, reg_g1=None, reg_g2=None):
    if commentate:
        print("\n  PENALTY SHOOTOUT")

    # Sort takers so forwards and attacking midfielders take penalties before defenders
    pos_priority = {
        "ST": 5, "CF": 5, "LW": 4, "RW": 4,
        "CAM": 4, "CM": 3, "LM": 3, "RM": 3,
        "CDM": 2, "LB": 1, "RB": 1, "LWB": 1, "RWB": 1, "CB": 0
    }
    takers1 = sorted(
        team1.outfield(),
        # v12.4: players store their role as .position, not .pos.  The old
        # getattr(p, "pos", "") never matched, so every taker scored the same
        # priority and the shootout fell back to a pure rating order: a centre
        # half could kick first while strikers waited.
        key=lambda p: (pos_priority.get(getattr(p, "position", ""), 2), getattr(p, "rating", 75)),
        reverse=True
    )
    takers2 = sorted(
        team2.outfield(),
        key=lambda p: (pos_priority.get(getattr(p, "position", ""), 2), getattr(p, "rating", 75)),
        reverse=True
    )

    gk1 = team1.get_gk()
    gk2 = team2.get_gk()
    gk1_name = gk1.name if gk1 else team1.name + " GK"
    gk2_name = gk2.name if gk2 else team2.name + " GK"
    gk1_rating = gk1.rating if gk1 else 75
    gk2_rating = gk2.rating if gk2 else 75
    score1 = score2 = 0

    penalty_attempts = {1: {}, 2: {}}

    def take_penalty(taker, team_name, round_num, opp_gk_name, gk_rating, pressure, is_sudden_death=False, sd_round=0, opp_gk=None):
        if is_sudden_death:
            base = stats.beta.rvs(a=7, b=2.5)
            if sd_round <= 2:
                round_penalty = 1.0
            elif sd_round == 3:
                round_penalty = 0.9
            elif sd_round == 4:
                round_penalty = 0.8
            elif sd_round == 5:
                round_penalty = 0.7
            else:
                round_penalty = 0.6
            base *= round_penalty
        else:
            base = stats.beta.rvs(a=8, b=2.5)

        adj = (taker.rating - 80) / 150.0
        gk_save = (gk_rating - 75) / 300.0

        team_idx = 1 if taker in team1.players else 2
        attempts = penalty_attempts.get(team_idx, {}).get(taker.name, 0)
        fatigue_penalty = attempts * 0.03

        if is_sudden_death:
            pressure_mod = 1.0 - pressure * 0.5 - (attempts * 0.10)
        else:
            pressure_mod = 1.0 - pressure * 0.06

        p = float(np.clip((base + adj - gk_save) * pressure_mod * (1.0 - fatigue_penalty), 0.05, 0.95))
        penalty_attempts[team_idx][taker.name] = attempts + 1
        scored = stats.bernoulli.rvs(p) == 1
        if scored:
            label = "GOAL"
        else:
            saved = stats.bernoulli.rvs(0.65) == 1
            label = "SAVED by {0}".format(opp_gk_name) if saved else "MISS (wide/over)"
            # v11.8: credit the keeper for a shootout save so the match rating
            # can recognise a shootout win.  A wide miss is not a save.
            if saved and opp_gk is not None:
                opp_gk.shootout_saves += 1
        if commentate:
            print("  R{0} {1} ({2}): {3}".format(round_num, taker.name, team_name, label))
        return scored

    for i in range(5):
        r = i + 1
        pressure = i / 4.0

        # Team 1 kick
        s1 = take_penalty(takers1[i % len(takers1)], team1.name, r, gk2_name, gk2_rating, pressure, is_sudden_death=False, opp_gk=gk2)
        if s1:
            score1 += 1
        # Check if shootout is mathematically over BEFORE Team 2 kicks
        rem1 = 5 - (i + 1)
        rem2 = 5 - i
        if score1 > score2 + rem2 or score2 > score1 + rem1:
            if commentate:
                print("         {0} {1} - {2} {3}".format(team1.name, score1, score2, team2.name))
            break

        # Team 2 kick
        s2 = take_penalty(takers2[i % len(takers2)], team2.name, r, gk1_name, gk1_rating, pressure, is_sudden_death=False, opp_gk=gk1)
        if s2:
            score2 += 1
        if commentate:
            print("         {0} {1} - {2} {3}".format(team1.name, score1, score2, team2.name))
        rem2 = 5 - (i + 1)
        if score1 > score2 + rem2 or score2 > score1 + rem1:
            break

    if score1 == score2:
        if commentate:
            print("\n  SUDDEN DEATH")
        sd_round = 0
        while score1 == score2:
            sd_round += 1
            if sd_round > 5:
                if np.random.random() < 0.5:
                    score1 += 1
                else:
                    score2 += 1
                break
            pressure = min(1.0, 0.3 + sd_round * 0.3)
            idx = (4 + sd_round) % len(takers1)
            t1 = takers1[idx]
            t2 = takers2[(4 + sd_round) % len(takers2)]
            s1 = take_penalty(t1, team1.name, 5 + sd_round, gk2_name, gk2_rating, pressure, is_sudden_death=True, sd_round=sd_round, opp_gk=gk2)
            s2 = take_penalty(t2, team2.name, 5 + sd_round, gk1_name, gk1_rating, pressure, is_sudden_death=True, sd_round=sd_round, opp_gk=gk1)
            if s1: score1 += 1
            if s2: score2 += 1
            if commentate:
                print("         {0} {1} - {2} {3}".format(team1.name, score1, score2, team2.name))

    if commentate:
        winner = team1.name if score1 > score2 else team2.name
        if reg_g1 is not None and reg_g2 is not None:
            print("\n  FINAL: {0} {1} - {2} {3} ({4} - {5} pens)".format(
                team1.name, reg_g1, reg_g2, team2.name, score1, score2
            ))
        else:
            print("\n  FINAL: {0} {1} - {2} {3} (on pens)".format(team1.name, score1, score2, team2.name))
        print("  {0} win on penalties!".format(winner))

    return team1 if score1 > score2 else team2


# ====================================================================
# TOURNAMENT
# ====================================================================

def create_world_cup_groups(teams):
    teams.sort(key=lambda t: t.elo, reverse=True)
    pots = [teams[i*8:(i+1)*8] for i in range(4)]
    groups = [[] for _ in range(8)]
    for pot_idx, pot in enumerate(pots):
        random.shuffle(pot)
        for j, t in enumerate(pot):
            if pot_idx % 2 == 0:
                groups[j].append(t)
            else:
                groups[7 - j].append(t)
    return groups


def _print_group_table(group, letter):
    print("\n  GROUP {0}".format(letter))
    print("  {0:<16s} {1:>3s} {2:>3s} {3:>3s} {4:>3s} {5:>3s} {6:>3s} {7:>4s} {8:>4s}".format('Team', 'P', 'W', 'D', 'L', 'GF', 'GA', 'GD', 'Pts'))
    print("  " + "-" * 54)
    for t in group:
        played = t.wins + t.draws + t.losses
        gd = t.gf - t.ga
        print("  {0:<16s} {1:>3d} {2:>3d} {3:>3d} {4:>3d} {5:>3d} {6:>3d} {7:>+4d} {8:>4d}".format(t.name, played, t.wins, t.draws, t.losses, t.gf, t.ga, gd, t.points))


def play_group_stage(groups, match_db=None, elo_system=None):
    print("\n" + "=" * 60)
    print("  WORLD CUP GROUP STAGE")
    print("=" * 60)

    winners, runners = [], []

    for i, group in enumerate(groups):
        for t in group:
            t.reset_group_stats()

        h2h_goals = {}
        for t in group:
            h2h_goals[t.name] = {}
        if itertools is not None:
            fixtures = list(itertools.combinations(group, 2))
        else:
            fixtures = [(group[j], group[k])
                        for j in range(len(group))
                        for k in range(j + 1, len(group))]
        for t1, t2 in fixtures:
            simulate_match(t1, t2, commentate=False,
                           tournament_mode=True, elo_system=elo_system,
                           match_db=match_db, stage="Group Stage")
            h2h_goals[t1.name][t2.name] = (t1.goals, t2.goals)
            h2h_goals[t2.name][t1.name] = (t2.goals, t1.goals)

        def sort_key(t):
            tied_teams = [x for x in group if x.points == t.points]
            if len(tied_teams) > 1:
                h2h_pts = 0
                h2h_gd = 0
                h2h_gs = 0
                for opp in tied_teams:
                    if opp.name == t.name:
                        continue
                    gf, ga = h2h_goals[t.name].get(opp.name, (0, 0))
                    gof, goa = h2h_goals[opp.name].get(t.name, (0, 0))
                    if gf > ga:
                        h2h_pts += 3
                    elif gf == ga:
                        h2h_pts += 1
                    h2h_gd += (gf - ga)
                    h2h_gs += gf
                return (t.points, h2h_pts, h2h_gd, h2h_gs, t.gf - t.ga, t.gf)
            return (t.points, 0, 0, 0, t.gf - t.ga, t.gf)

        group.sort(key=sort_key, reverse=True)
        _print_group_table(group, chr(65 + i))

        group[0].group_winner = True
        winners.append(group[0])
        runners.append(group[1])

    return winners, runners


KNOCKOUT_ROUNDS = ["Round of 16", "Quarter-final", "Semi-final", "Final"]


def play_knockout_stage(teams, commentate=True, match_db=None, elo_system=None):
    print("\n" + "=" * 60)
    print("  KNOCKOUT STAGE")
    print("=" * 60)

    for round_idx, round_name in enumerate(KNOCKOUT_ROUNDS):
        if len(teams) < 2:
            break
        print("\n  --- {0} ---".format(round_name.upper()))
        next_round = []

        for i in range(0, len(teams), 2):
            t1, t2 = teams[i], teams[i + 1]
            if commentate:
                print("\n  {0} vs {1}".format(t1.name, t2.name))

            winner = simulate_match(t1, t2, commentate=commentate,
                                    tournament_mode=True, elo_system=elo_system,
                                    match_db=match_db, stage=round_name,
                                    knockout=True)
            if winner is None:
                winner = simulate_extra_time(t1, t2, commentate, elo_system, match_db)
            _record_result(t1, t2, t1.goals, t2.goals)
            next_round.append(winner)

        teams = next_round
        if commentate:
            print("\n  {0} winners:".format(round_name))
            for t in teams:
                print("    {0}".format(t.name))

    print("\n" + "=" * 60)
    print("  WORLD CUP WINNER: {0}".format(teams[0].name))
    print("=" * 60)
    return teams[0]


def _print_top_scorers(all_teams):
    seen = {}
    for team in all_teams:
        for p in team.players:
            if p.tournament_goals > 0:
                key = "{0} ({1})".format(p.name, team.name)
                seen[key] = max(seen.get(key, 0), p.tournament_goals)
    if not seen:
        print("  No goals scored.")
        return
    ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
    print("\n  TOP SCORERS:")
    for i, (name, g) in enumerate(ranked[:10], 1):
        print("    {0}. {1} — {2} goals".format(i, name, g))


def simulate_world_cup(commentate=True):
    print("\n" + "=" * 60)
    print("  FIFA WORLD CUP")
    print("=" * 60)

    elo = EloRating()
    db = MatchDatabase()

    teams = create_world_cup_teams()
    for t in teams:
        elo.ratings[t.name] = t.elo

    groups = create_world_cup_groups(teams)
    winners, runners = play_group_stage(groups, db, elo)

    bracket = [
        (winners[0], runners[1]), (winners[2], runners[3]),
        (winners[4], runners[5]), (winners[6], runners[7]),
        (winners[1], runners[0]), (winners[3], runners[2]),
        (winners[5], runners[4]), (winners[7], runners[6]),
    ]
    knockout_teams = [t for pair in bracket for t in pair]

    champion = play_knockout_stage(knockout_teams, commentate, db, elo)

    _print_top_scorers(teams)

    print("\n  FINAL ELO TOP 10:")
    for i, (name, rating) in enumerate(
        sorted(elo.ratings.items(), key=lambda x: x[1], reverse=True)[:10], 1
    ):
        print("    {0}. {1}: {2:.0f}".format(i, name, rating))

    print("\n  Total matches: {0}".format(len(db.matches)))
    return champion


def create_cl_teams():
    all_clubs = []
    for league, teams in CLUB_LEAGUES_DB.items():
        for name, rating in teams.items():
            all_clubs.append((name, rating, league))
    all_clubs.sort(key=lambda x: -x[1])
    return all_clubs[:32]


def simulate_champions_league(commentate=True):
    print("\n" + "=" * 60)
    print("  UEFA CHAMPIONS LEAGUE")
    print("=" * 60)

    cl_teams_raw = create_cl_teams()

    print("\n  Qualified teams:")
    for i, (name, rating, league) in enumerate(cl_teams_raw, 1):
        print("    {0:2d}. {1:<25s} ({2}) [{3}]".format(i, name, rating, league))

    try:
        swap = input("\n  Swap a team? Enter number to replace (0 to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        swap = "0"

    if swap != "0":
        try:
            idx = int(swap) - 1
            if 0 <= idx < len(cl_teams_raw):
                print("\n  Replacing {0}...".format(cl_teams_raw[idx][0]))
                print("  Leagues:")
                league_names = list(CLUB_LEAGUES_DB.keys())
                for i, lg in enumerate(league_names, 1):
                    print("    {0:2d}. {1}".format(i, lg))
                try:
                    lg_choice = int(input("  Select league: ").strip()) - 1
                except (EOFError, KeyboardInterrupt, ValueError):
                    lg_choice = -1
                if 0 <= lg_choice < len(league_names):
                    league = league_names[lg_choice]
                    items = sorted(CLUB_LEAGUES_DB[league].items(), key=lambda x: -x[1])
                    for i, (n, r) in enumerate(items, 1):
                        print("    {0:2d}. {1:<25s} ({2})".format(i, n, r))
                    try:
                        t_choice = int(input("  Select team: ").strip()) - 1
                    except (EOFError, KeyboardInterrupt, ValueError):
                        t_choice = -1
                    if 0 <= t_choice < len(items):
                        new_name, new_rating = items[t_choice]
                        cl_teams_raw[idx] = (new_name, new_rating, league)
                        print("  {0} replaces {1}!".format(new_name, cl_teams_raw[idx][0]))
        except ValueError:
            pass

    teams = []
    for name, rating, league in cl_teams_raw:
        if name in ALL_CLUB_ROSTERS:
            t = _build_club_team(name)
        else:
            t = create_team(name, ALL_CLUB_TEAMS_DB)
            t.name = name
        teams.append(t)

    elo = EloRating()
    db = MatchDatabase()
    for t in teams:
        elo.ratings[t.name] = t.elo

    random.shuffle(teams)
    groups = [teams[i*4:(i+1)*4] for i in range(8)]
    winners, runners = play_group_stage(groups, db, elo)

    bracket = [
        (winners[0], runners[1]), (winners[2], runners[3]),
        (winners[4], runners[5]), (winners[6], runners[7]),
        (winners[1], runners[0]), (winners[3], runners[2]),
        (winners[5], runners[4]), (winners[7], runners[6]),
    ]
    knockout_teams = [t for pair in bracket for t in pair]

    champion = play_knockout_stage(knockout_teams, commentate, db, elo)

    _print_top_scorers(teams)

    print("\n  FINAL ELO TOP 10:")
    for i, (name, rating) in enumerate(
        sorted(elo.ratings.items(), key=lambda x: x[1], reverse=True)[:10], 1
    ):
        print("    {0}. {1}: {2:.0f}".format(i, name, rating))

    print("\n  Total matches: {0}".format(len(db.matches)))
    return champion


# ====================================================================
# CUSTOM CUP (v11.0)
# ====================================================================

def _cup_team_from_name(name, db=None):
    """Build a team object from a typed name, or return None if unknown."""
    if name in BUILT_TEAMS:
        return BUILT_TEAMS[name]()
    if name in ALL_CLUB_ROSTERS:
        return _build_club_team(name)
    pool = db if db else {}
    pool = dict(pool)
    pool.update(NATIONAL_TEAMS_DB)
    pool.update(ALL_CLUB_TEAMS_DB)
    for known, rating in pool.items():
        if known.lower() == name.lower():
            t = create_team(known, pool)
            t.name = known
            return t
    return None


def _cup_pick_eight():
    """Ask for eight teams and pad from the national pool if needed."""
    nations = sorted(NATIONAL_TEAMS_DB.keys())
    print("\n  Enter up to 8 team names, separated by commas.")
    print("  National teams and club teams both work. Press Enter for 8 random nations.")
    try:
        raw = input("  Teams: ").strip()
    except (EOFError, KeyboardInterrupt):
        return []
    picked, seen = [], set()
    if raw:
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            team = _cup_team_from_name(part)
            if team is None:
                print("  Not found: {0} - skipped.".format(part))
                continue
            if team.name in seen:
                continue
            seen.add(team.name)
            picked.append(team)
    while len(picked) < 8:
        name = random.choice(nations)
        if name in seen:
            continue
        seen.add(name)
        picked.append(_build_national_team(name))
    return picked[:8]


def _cup_group_table(groups, results):
    """Print tables for a list of groups. results maps (a, b) -> (ga, gb)."""
    tables = []
    for gi, group in enumerate(groups):
        rows = {t.name: {"w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0,
                         "gd": 0, "pts": 0, "played": 0} for t in group}
        for a in group:
            for b in group:
                if a.name >= b.name:
                    continue
                ga, gb = results[(a.name, b.name)]
                for s, gf, gaa in ((rows[a.name], ga, gb), (rows[b.name], gb, ga)):
                    s["played"] += 1
                    s["gf"] += gf
                    s["ga"] += gaa
                if ga > gb:
                    rows[a.name]["pts"] += 3; rows[a.name]["w"] += 1; rows[b.name]["l"] += 1
                elif ga == gb:
                    rows[a.name]["pts"] += 1; rows[b.name]["pts"] += 1
                    rows[a.name]["d"] += 1; rows[b.name]["d"] += 1
                else:
                    rows[b.name]["pts"] += 3; rows[b.name]["w"] += 1; rows[a.name]["l"] += 1
        for s in rows.values():
            s["gd"] = s["gf"] - s["ga"]
        ordered = sorted(rows.items(), key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))
        _print_league_table(ordered, "GROUP {0}".format(chr(65 + gi)))
        tables.append(ordered)
    return tables


def _cup_play_tie(t1, t2, label, db, elo):
    print("\n  --- {0} ---".format(label.upper()))
    print("  {0} vs {1}".format(t1.name, t2.name))
    winner = simulate_match(t1, t2, commentate=False, tournament_mode=True,
                            elo_system=elo, match_db=db, stage=label, knockout=True)
    if winner is None:
        winner = simulate_extra_time(t1, t2, commentate=False, elo_system=elo, match_db=db)
    print("  {0} {1} - {2} {3}".format(t1.name, t1.goals, t2.goals, t2.name))
    if t1.goals == t2.goals:
        print("  Level after extra time - penalties decided it.")
    print("  {0} go through.".format(winner.name if winner else "Nobody"))
    return winner


def simulate_custom_cup():
    """v11.0: an 8-team cup with two groups and a knockout, any teams."""
    teams = _cup_pick_eight()
    if len(teams) < 8:
        return None
    print("\n" + "=" * 60)
    print("  CUSTOM CUP - 8 TEAMS")
    print("=" * 60)
    for t in teams:
        print("    {0:<28s} {1}".format(t.name, t.rating_line() if hasattr(t, "rating_line") else ""))

    elo = EloRating()
    db = MatchDatabase()
    for t in teams:
        elo.ratings[t.name] = t.elo

    shuffled = list(teams)
    random.shuffle(shuffled)
    groups = [shuffled[:4], shuffled[4:]]
    results = {}
    for group in groups:
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                simulate_match(a, b, commentate=False, tournament_mode=True,
                               elo_system=elo, match_db=db, stage="Group Stage")
                key = (a.name, b.name) if a.name < b.name else (b.name, a.name)
                results[key] = (a.goals, b.goals) if key[0] == a.name else (b.goals, a.goals)
                print("  {0:<26s} {1}-{2} {3}".format(a.name, a.goals, b.goals, b.name))

    tables = _cup_group_table(groups, results)
    a1, a2 = tables[0][0][0], tables[0][1][0]
    b1, b2 = tables[1][0][0], tables[1][1][0]
    by_name = {t.name: t for t in teams}

    semi1 = _cup_play_tie(by_name[a1], by_name[b2], "Semi-final", db, elo)
    semi2 = _cup_play_tie(by_name[b1], by_name[a2], "Semi-final", db, elo)
    final = _cup_play_tie(semi1, semi2, "Final", db, elo)

    print("\n" + "=" * 60)
    print("  CUSTOM CUP WINNER: {0}".format(final.name))
    print("=" * 60)
    _print_top_scorers(teams)
    return final


# ====================================================================
# MAIN MENU
# ====================================================================

def main_menu():
    while True:
        print("\n" + "=" * 50)
        print("  SOCCER SIMULATOR {0}".format(VERSION))
        print("=" * 50)
        print("  1. World Cup Final (Argentina vs France)")
        print("  2. Random Match")
        print("  3. Pick Any Team Match")
        print("  4. Full World Cup Tournament")
        print("  5. Champions League Tournament")
        print("  6. Penalty Shootout (pick both teams)")
        print("  7. Run 5 Test Matches")
        print("  8. Simulate a League Season")
        print("  9. Multi-Season League Aggregate")
        print("  10. Career Mode (run a club season by season)")
        print("  11. Ecosystem Analyzer (all leagues x seasons)")
        print("  13. Match + Visuals (recap + live replay)")
        print("  14. Custom Cup (pick 8 teams, groups + knockout)")
        print("  12. Exit")
        print("=" * 50)

        try:
            choice = input("  Select (1-14): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n")
            break

        if not choice:
            continue
        if choice == "1":
            # v12.4: the menu calls this the World Cup Final, but the old call
            # used the default group stage - importance 0.45, a "dead rubber"
            # occasion and a home gate. A final is a knockout tie at a neutral
            # tournament venue, so it can no longer end in a draw either.
            # v12.4: the call threw the winner away. A 0-0 Final printed the
            # 90-minute stats and then stopped dead - no extra time, no
            # penalties, no ratings, no champion. Keep both teams and finish
            # the tie like every other knockout path does.
            final_fr = BUILT_TEAMS["France"]()
            final_ar = BUILT_TEAMS["Argentina"]()
            winner = simulate_match(final_ar, final_fr, stage="Final", knockout=True)
            if winner is None:
                winner = simulate_extra_time(final_ar, final_fr)
        elif choice == "2":
            simulate_match(create_random_team("Home"), create_random_team("Away"))
        elif choice == "3":
            print("\n  === HOME TEAM ===")
            name1, db1 = select_any_team("Pick Home Team")
            if not name1:
                continue
            print("\n  === AWAY TEAM ===")
            name2, db2 = select_any_team("Pick Away Team")
            if not name2:
                continue
            t1 = BUILT_TEAMS[name1]() if name1 in BUILT_TEAMS else _build_club_team(name1) if name1 in ALL_CLUB_ROSTERS else create_team(name1, db1)
            t2 = BUILT_TEAMS[name2]() if name2 in BUILT_TEAMS else _build_club_team(name2) if name2 in ALL_CLUB_ROSTERS else create_team(name2, db2)
            print("\n  Match Options:")
            print("    1. 90-minute match (draw = draw)")
            print("    2. Extra Time + Penalties (if drawn after 90')")
            print("    3. Straight to Penalty Shootout")
            try:
                mode = input("  Select (1-3): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            pressure_override = None
            if mode in ("1", "2"):
                try:
                    p_input = input("  Pressure slider (0.01-0.99, blank = auto): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
                if p_input:
                    try:
                        pv = float(p_input)
                        if 0.01 <= pv <= 0.99:
                            pressure_override = pv
                        else:
                            print("  Pressure must be between 0.01 and 0.99 - using auto.")
                    except ValueError:
                        print("  Invalid pressure - using auto.")
            if mode == "3":
                simulate_penalties(t1, t2)
            elif mode == "2":
                winner = simulate_match(t1, t2, knockout=True, tournament_mode=False,
                                        pressure_override=pressure_override)
                if winner is None:
                    winner = simulate_extra_time(t1, t2)
            else:
                simulate_match(t1, t2, pressure_override=pressure_override)
        elif choice == "4":
            simulate_world_cup(commentate=True)
        elif choice == "5":
            simulate_champions_league(commentate=True)
        elif choice == "6":
            print("\n  === TEAM 1 ===")
            name1, db1 = select_any_team("Pick Team 1")
            if not name1:
                continue
            print("\n  === TEAM 2 ===")
            name2, db2 = select_any_team("Pick Team 2")
            if not name2:
                continue
            t1 = BUILT_TEAMS[name1]() if name1 in BUILT_TEAMS else _build_club_team(name1) if name1 in ALL_CLUB_ROSTERS else create_team(name1, db1)
            t2 = BUILT_TEAMS[name2]() if name2 in BUILT_TEAMS else _build_club_team(name2) if name2 in ALL_CLUB_ROSTERS else create_team(name2, db2)
            winner = simulate_penalties(t1, t2)
        elif choice == "13":
            print("\n  === HOME TEAM ===")
            name1, db1 = select_any_team("Pick Home Team")
            if not name1:
                continue
            print("\n  === AWAY TEAM ===")
            name2, db2 = select_any_team("Pick Away Team")
            if not name2:
                continue
            t1 = BUILT_TEAMS[name1]() if name1 in BUILT_TEAMS else _build_club_team(name1) if name1 in ALL_CLUB_ROSTERS else create_team(name1, db1)
            t2 = BUILT_TEAMS[name2]() if name2 in BUILT_TEAMS else _build_club_team(name2) if name2 in ALL_CLUB_ROSTERS else create_team(name2, db2)
            print("\n  Match Options:")
            print("    1. 90-minute match (draw = draw)")
            print("    2. Extra Time + Penalties (if drawn after 90')")
            try:
                mode = input("  Select (1-2): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            if mode == "2":
                winner = simulate_match(t1, t2, knockout=True, tournament_mode=False,
                                        visuals="both")
                if winner is None:
                    winner = simulate_extra_time(t1, t2)
            else:
                simulate_match(t1, t2, visuals="both")
        elif choice == "7":
            print("\n  Running 5 test matches...\n")
            results = {"Argentina": 0, "France": 0, "Draw": 0}
            for i in range(5):
                print("  --- Match {0} ---".format(i + 1))
                w = simulate_match(BUILT_TEAMS["Argentina"](), BUILT_TEAMS["France"](), commentate=True)
                if w is None:
                    results["Draw"] += 1
                else:
                    results[w.name] += 1
            print("\n  Argentina: {0}  |  France: {1}  |  Draws: {2}".format(results['Argentina'], results['France'], results['Draw']))
        elif choice == "8":
            league_names = list(CLUB_LEAGUES_DB.keys())
            print("\n  Select a league:")
            for i, lg in enumerate(league_names, 1):
                print("    {0:2d}. {1}".format(i, lg))
            print("    0. Back")
            try:
                sel = input("  League: ").strip()
            except (EOFError, KeyboardInterrupt):
                sel = "0"
            if sel == "0":
                continue
            try:
                idx = int(sel) - 1
                if not (0 <= idx < len(league_names)):
                    print("Invalid choice.")
                    continue
            except ValueError:
                print("Invalid choice.")
                continue
            simulate_league_season(league_names[idx], commentate=False)
        elif choice == "9":
            league_names = list(CLUB_LEAGUES_DB.keys())
            print("\n  Select a league:")
            for i, lg in enumerate(league_names, 1):
                print("    {0:2d}. {1}".format(i, lg))
            print("    0. Back")
            try:
                sel = input("  League: ").strip()
            except (EOFError, KeyboardInterrupt):
                sel = "0"
            if sel == "0":
                continue
            try:
                idx = int(sel) - 1
                if not (0 <= idx < len(league_names)):
                    print("Invalid choice.")
                    continue
            except ValueError:
                print("Invalid choice.")
                continue
            try:
                nseas = input("  Seasons (default 10): ").strip()
                nseas = int(nseas) if nseas else 10
            except ValueError:
                nseas = 10
            simulate_seasons(league_names[idx], num_seasons=max(1, nseas), commentate=False)
        elif choice == "10":
            play_career()
        elif choice == "11":
            try:
                inp = input("  Seasons per league (default 100): ").strip()
                seasons = int(inp) if inp else 100
            except ValueError:
                seasons = 100
            analyze_ecosystem(seasons=max(10, seasons))
        elif choice == "14":
            simulate_custom_cup()
        elif choice == "12":
            print("Thanks for playing!")
            break
        else:
            print("Invalid choice.")

# ====================================================================
# LEAGUE SEASON
# ====================================================================

def build_league_teams(league_name):
    teams_db = CLUB_LEAGUES_DB.get(league_name, {})
    teams = []
    for name, rating in teams_db.items():
        if name in ALL_CLUB_ROSTERS:
            t = _build_club_team(name)
        else:
            t = create_team(name, ALL_CLUB_TEAMS_DB)
            t.name = name
        teams.append(t)
    if teams:
        _init_team_identity(teams)
    return teams

def _round_robin_fixtures(teams):
    n = len(teams)
    if n < 3:
        return [[(teams[0], teams[1])]]
    pool = list(teams) + ([None] if n % 2 else [])
    m = len(pool)
    rounds = []
    for r in range(m - 1):
        pairings = []
        for i in range(m // 2):
            a, b = pool[i], pool[m - 1 - i]
            if a is None or b is None:
                continue
            pairings.append((a, b) if r % 2 == 0 else (b, a))
        rounds.append(pairings)
        pool = [pool[0]] + [pool[-1]] + pool[1:-1]
    return rounds


def _sort_standings(standings):
    return sorted(standings.items(), key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))


def _print_league_table(standings, title=""):
    if title:
        print("\n  {0}".format(title))
    print("  {0:>3s} {1:<25s} {2:>3s} {3:>3s} {4:>3s} {5:>3s} {6:>4s} {7:>4s} {8:>4s} {9:>4s}".format('#', 'Team', 'P', 'W', 'D', 'L', 'GF', 'GA', 'GD', 'Pts'))
    print("  " + "-" * 60)
    for i, (name, s) in enumerate(standings, 1):
        print("  {0:3d} {1:<25s} {2:3d} {3:3d} {4:3d} {5:3d} {6:4d} {7:4d} {8:4d} {9:4d}".format(i, name, s['played'], s['w'], s['d'], s['l'], s['gf'], s['ga'], s['gd'], s['pts']))


def simulate_season(teams, commentate=False):
    standings = {t.name: {"team": t, "pts": 0, "w": 0, "d": 0, "l": 0,
                          "gf": 0, "ga": 0, "gd": 0, "played": 0} for t in teams}
    rounds = _round_robin_fixtures(teams)
    legs = rounds + [[(away, home) for home, away in r] for r in rounds]
    total_rounds = len(legs)
    table_every = max(1, total_rounds // 4)

    for rn, round_matches in enumerate(legs, 1):
        print("\n  ROUND {0}".format(rn))
        for t1, t2 in round_matches:
            simulate_match(t1, t2, commentate=commentate)
            g1, g2 = t1.goals, t2.goals
            s1, s2 = standings[t1.name], standings[t2.name]
            for s in (s1, s2):
                s["played"] += 1
            s1["gf"] += g1
            s1["ga"] += g2
            s2["gf"] += g2
            s2["ga"] += g1
            if g1 > g2:
                s1["pts"] += 3; s1["w"] += 1; s2["l"] += 1
            elif g1 == g2:
                s1["pts"] += 1; s2["pts"] += 1; s1["d"] += 1; s2["d"] += 1
            else:
                s2["pts"] += 3; s2["w"] += 1; s1["l"] += 1
            print("    {0:<25s} {1} - {2} {3}".format(t1.name, g1, g2, t2.name))
        for s in standings.values():
            s["gd"] = s["gf"] - s["ga"]
        if rn % table_every == 0 or rn == total_rounds:
            _print_league_table(_sort_standings(standings), "STANDINGS AFTER ROUND {0}".format(rn))

    return _sort_standings(standings)


def simulate_league_season(league_name, commentate=False):
    teams = build_league_teams(league_name)
    if len(teams) < 2:
        print("  Not enough teams in {0}".format(league_name))
        return None
    n = len(teams)
    print("\n{0}".format('=' * 60))
    print("  {0} SEASON".format(league_name.upper()))
    print("{0}".format('=' * 60))
    print("  {0} teams | double round-robin | {1} rounds | {2} matches".format(n, (n - 1) * 2, n * (n - 1)))
    standings = simulate_season(teams, commentate=commentate)
    _print_top_scorers(teams)
    print("\n  Champion: {0} ({1} pts)".format(standings[0][0], standings[0][1]['pts']))
    return standings

# ====================================================================
# SPEED SIM + CAREER / ECOSYSTEM LAYER
# ====================================================================

FAST_LUCK = 0.85
FORM_SIGMA = 3.0
STYLE_BONUS = {"possession": 0.5, "counter": 0.0, "direct": 0.2, "balanced": 0.0}


def _league_form_sigma(teams):
    ratings = sorted(squad_rating(t) for t in teams)
    n = len(ratings)
    gap = ratings[-1] - ratings[max(0, n // 2)]
    return max(1.0, min(4.0, 4.0 - 0.30 * gap))


def _init_team_identity(teams):
    fs = _league_form_sigma(teams)
    for team in teams:
        if not hasattr(team, "identity"):
            team.identity = squad_rating(team)
        team.identity_base = team.identity
        team.league_sigma = fs
        if not hasattr(team, "gains_net"):
            team.gains_net = 0.0
    return teams
STYLES = ["balanced", "possession", "counter", "direct"]


def _order_player_lineup(players):
    def slot_pos(pos):
        return "CM" if pos in ("DM", "AM") else pos
    slots = ['GK', 'LB', 'CB', 'CB', 'RB', 'CM', 'CM', 'LW', 'RW', 'ST', 'ST']
    by_pos = {}
    for p in players:
        by_pos.setdefault(slot_pos(p.position), []).append(p)
    used = set()
    used_names = set()
    def take(pos):
        cands = [p for p in by_pos.get(pos, []) if id(p) not in used and p.name not in used_names]
        if not cands:
            return None
        best = max(cands, key=lambda p: p.rating)
        used.add(id(best))
        used_names.add(best.name)
        return best
    xi = []
    for pos in slots:
        p = take(pos)
        if p is None:
            leftover = [p for p in players if id(p) not in used and p.name not in used_names and p.position != 'GK']
            if leftover:
                p = max(leftover, key=lambda p: p.rating)
                used.add(id(p))
                used_names.add(p.name)
        if p:
            xi.append(p)
    rest = [p for p in players if id(p) not in used]
    return xi + rest


def squad_rating(team):
    xi = team.players[:11]
    if not xi:
        return 70.0
    return sum(p.rating for p in xi) / 11.0


def _draw_overdispersed(lam, luck):
    if lam < 0.01:
        return 0
    if luck < 0.02:
        return 0
    disp = 1.0 + luck * 0.9
    if disp <= 1.0:
        return int(np.random.poisson(lam))
    p = 1.0 / disp
    n = lam / (disp - 1.0)
    return int(np.random.negative_binomial(n, p))


def fast_match_goals(r1, r2, home=True, luck=FAST_LUCK, base=1.18, k=0.05, home_adv=6.0, pressure=False):
    if random.random() < 1.0 / 60.0:
        r1 += 2.5
    if random.random() < 1.0 / 60.0:
        r2 += 2.5
    if pressure and abs(r1 - r2) > 2.0:
        if r1 > r2:
            r1 -= random.uniform(0.5, 2.0) * luck
        else:
            r2 -= random.uniform(0.5, 2.0) * luck
    eff = max(-15.0, min(15.0, r1 - r2)) + (home_adv if home else -home_adv)
    lam1 = base * math.exp(eff * k)
    lam2 = base * math.exp(-eff * k)
    if luck < 0.02:
        winner = 0 if lam1 >= lam2 else 1
        margin = max(1, int(round(abs(lam1 - lam2) * 2)))
        return (margin, 0) if winner == 0 else (0, margin)
    g1 = _draw_overdispersed(lam1, luck)
    g2 = _draw_overdispersed(lam2, luck)
    if g1 > g2 and random.random() < luck * 0.015:
        g2 += 1
    elif g2 > g1 and random.random() < luck * 0.015:
        g1 += 1
    if random.random() < luck * 0.02:
        g1 += 1
    return g1, g2


def _assign_goals(team, n):
    if n <= 0:
        return
    on = team.players[:11]
    attackers = [p for p in on if p.position in ("ST", "LW", "RW", "CM")]
    if not attackers:
        attackers = [p for p in on if p.position != "GK"]
    w = np.array([p.attrs.get("finishing", 8) + 1.0 for p in attackers], dtype=float)
    if w.sum() <= 0:
        return
    w = w / w.sum()
    for _ in range(n):
        scorer = attackers[np.random.choice(len(attackers), p=w)]
        scorer.goals += 1
        scorer.tournament_goals += 1


def fast_simulate_season(teams, luck=FAST_LUCK, collect_goals=True):
    fs = getattr(teams[0], "league_sigma", None)
    if fs is None:
        fs = _init_team_identity(teams)[0].league_sigma
    for team in teams:
        team.points = 0
        team.wins = 0
        team.draws = 0
        team.losses = 0
        team.gf = 0
        team.ga = 0
        team.form = _gauss(0.0, fs)
        if collect_goals:
            for p in team.players:
                p.goals = 0
                p.assists = 0
                p.tournament_goals = 0
    rounds = _round_robin_fixtures(teams)
    legs = rounds + [[(a, b) for b, a in r] for r in rounds]
    total_rounds = len(rounds)
    for rnd_idx, rnd in enumerate(legs):
        lead_pts = max(t.points for t in teams)
        low_pts = sorted(t.points for t in teams)[:2]
        deadline = rnd_idx >= total_rounds - 3
        for t1, t2 in rnd:
            pressure = False
            if deadline:
                if t1.points >= lead_pts - 3 or t1.points <= low_pts[1]:
                    pressure = True
                if t2.points >= lead_pts - 3 or t2.points <= low_pts[1]:
                    pressure = True
            g1, g2 = fast_match_goals(squad_rating(t1) + t1.form + STYLE_BONUS.get(t1.style, 0.0),
                                      squad_rating(t2) + t2.form + STYLE_BONUS.get(t2.style, 0.0),
                                      home=True, luck=luck, pressure=pressure)
            if g1 > g2:
                t1.wins += 1; t1.points += 3; t2.losses += 1
            elif g1 == g2:
                t1.draws += 1; t2.draws += 1; t1.points += 1; t2.points += 1
            else:
                t2.wins += 1; t2.points += 3; t1.losses += 1
            t1.gf += g1; t1.ga += g2
            t2.gf += g2; t2.ga += g1
            if collect_goals:
                _assign_goals(t1, g1)
                _assign_goals(t2, g2)
    for t in teams:
        t.gd = t.gf - t.ga
    return sorted(teams, key=lambda t: (-t.points, -t.gd, -t.gf))


def _shift_player_rating(player, d):
    if not d:
        return
    attr_d = d / 3.8
    for a in _ATTR_NAMES:
        player.attrs[a] = max(1, min(20, round(player.attrs[a] + attr_d)))
    player.base_attrs = dict(player.attrs)
    player.rating = max(40, min(95, round(player.rating + d)))


def _dev_delta(player):
    age = player.age
    if age <= 21:
        d = float(np.random.normal(0.7, 0.5))
    elif age <= 23:
        d = float(np.random.normal(0.5, 0.4))
    elif age <= 27:
        d = float(np.random.normal(0.1, 0.4))
    elif age <= 30:
        d = float(np.random.normal(-0.4, 0.5))
    elif age <= 33:
        d = float(np.random.normal(-0.9, 0.5))
    else:
        d = float(np.random.normal(-1.4, 0.5))
    if player.position == "GK" and age <= 32:
        d += 0.5
    if player.goals >= 10 or player.assists >= 10:
        d += 0.5
    if player.rating >= 88 and age > 30:
        d -= 0.4
    if player.rating <= 55 and age <= 25:
        d += 0.5
    return max(-3.0, min(3.5, d))


def _is_retiring(player):
    age = player.age
    if player.position == "GK":
        p = 0.0 if age < 35 else min(1.0, (age - 34) * 0.35)
    else:
        p = 0.0 if age < 33 else min(1.0, (age - 32) * 0.35)
    if player.rating <= 52 and age >= 31:
        p = max(p, 0.3)
    return random.random() < p


def _generate_youth(club_rating, squad, used_names, identity=None, country=None):
    age = random.randint(16, 19)
    if identity is None:
        identity = club_rating
    base = float(max(42.0, min(90.0, 0.6 * identity + 0.4 * club_rating - 3 + random.uniform(-3, 4))))
    counts = collections.Counter(p.position for p in squad)
    pos = min(counts, key=counts.get) if random.random() < 0.7 else random.choice(list(counts))
    while True:
        name = _real_player_name(country)  # v7.3: nationality-aware full names
        if name not in used_names:
            break
    ptype = "Good Striker" if pos == "ST" else ("Elite Midfielder" if pos in ("CM", "LW", "RW") else "Average")
    return Player(name, ptype, pos, int(round(base)), age=age)


def _run_transfers(teams, move_rate=0.12):
    moves = 0
    upgrades = 0
    gains = collections.Counter()
    move_log = []
    by_rating = sorted(teams, key=lambda t: -squad_rating(t))
    candidates = [(p, t) for t in teams for p in t.players
                  if p.position != "GK" and p.age <= 31 and p.rating >= 66]
    for p, t in candidates:
        if random.random() > move_rate:
            continue
        my_r = squad_rating(t)
        dests = []
        for c in by_rating:
            if c is t or len(c.players) >= 26:
                continue
            cr = squad_rating(c)
            if cr - 3 <= p.rating <= cr + 4:
                dests.append(c)
        if not dests:
            continue
        weights = []
        for c in dests:
            cr = squad_rating(c)
            w = max(0.2, cr - p.rating + 3.0) * (1.4 if p.age <= 22 else 1.0)
            weights.append(w)
        if sum(weights) <= 0:
            continue
        dest = random.choices(dests, weights=weights, k=1)[0]
        if squad_rating(dest) > my_r + 0.5:
            upgrades += 1
        t.players.remove(p)
        dest.players.append(p)
        moves += 1
        gains[t.name] -= p.rating
        gains[dest.name] += p.rating
        move_log.append((p, t, dest))
    return moves, upgrades, gains, move_log


def _tactics_drift(teams):
    ranked = sorted(teams, key=lambda t: -t.points)
    leaders = [t.style for t in ranked[:3]]
    for t in teams:
        if random.random() < 0.10:
            t.style = random.choice(leaders)
        elif random.random() < 0.03:
            t.style = random.choice(STYLES)
    return dict(collections.Counter(t.style for t in teams))


def advance_season(teams):
    retirements = 0
    retired_log = []
    for team in teams:
        keep = []
        for p in team.players:
            p.age += 1
            d = _dev_delta(p)
            if d:
                _shift_player_rating(p, d)
            if _is_retiring(p):
                retirements += 1
                retired_log.append((team.name, p.name, p.position, p.age, p.rating))
            else:
                keep.append(p)
        team.players = keep
    moves, upgrades, gains, move_log = _run_transfers(teams)
    in_map = collections.defaultdict(list)
    out_map = collections.defaultdict(list)
    for p, src, dest in move_log:
        out_map[src.name].append((p.name, p.position, p.rating))
        in_map[dest.name].append((p.name, p.position, p.rating))
    intakes = 0
    intake_map = collections.defaultdict(list)
    for team in teams:
        if not hasattr(team, "identity"):
            team.identity = squad_rating(team)
        if len(team.players) < 24:
            n_youth = min(2, 24 - len(team.players))
        else:
            n_youth = 1 if random.random() < 0.4 else 0
        used_names = {p.name for p in team.players}
        for _ in range(n_youth):
            y = _generate_youth(squad_rating(team), team.players, used_names,
                                team.identity, _country_for_team(team.name))
            team.players.append(y)
            used_names.add(y.name)
            intakes += 1
            intake_map[team.name].append((y.name, y.position, y.rating, y.age))
    for team in teams:
        if not hasattr(team, "identity"):
            team.identity = squad_rating(team)
        if not hasattr(team, "identity_base"):
            team.identity_base = team.identity
        if not hasattr(team, "gains_net"):
            team.gains_net = 0.0
        team.gains_net += gains.get(team.name, 0)
        team.identity = max(team.identity_base - 7.0, min(team.identity_base + 7.0,
                                                          team.identity + gains.get(team.name, 0) * 0.02))
        pull = (team.identity - squad_rating(team)) * 0.12
        if abs(pull) > 0.05:
            for p in team.players:
                _shift_player_rating(p, pull)
    for team in teams:
        team.players = _order_player_lineup(team.players)
    dist = _tactics_drift(teams)
    return {"retirements": retirements, "transfers": moves,
            "upgrades": upgrades, "intakes": intakes, "tactics": dist,
            "retired": retired_log, "in": dict(in_map), "out": dict(out_map),
            "intake": dict(intake_map)}


def calibrate_luck(matches=40000):
    print("\n  Calibrating luck across {0} fast matches (rating 82 vs 70)...".format(matches))
    print("  {0:>6s} {1:>7s} {2:>7s} {3:>7s} {4:>6s}".format('luck', 'favW%', 'Draw%', 'Upset%', 'Goals'))
    results = {}
    for luck in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        fw = dr = up = 0
        goals = 0
        for _ in range(matches):
            g1, g2 = fast_match_goals(82, 70, home=True, luck=luck)
            goals += g1 + g2
            if g1 > g2:
                fw += 1
            elif g1 == g2:
                dr += 1
            else:
                up += 1
        m = matches
        results[luck] = (fw / m, dr / m, up / m, goals / m)
        print("  {0:6.2f} {1:6.1f}% {2:6.1f}% {3:6.1f}% {4:6.2f}".format(luck, fw/m*100, dr/m*100, up/m*100, goals/m))
    return results


# ====================================================================
# ECOSYSTEM ANALYZER
# ====================================================================

def _style_entropy(teams):
    counts = list(collections.Counter(t.style for t in teams).values())
    total = sum(counts)
    e = 0.0
    for c in counts:
        p = c / total
        if p > 0:
            e -= p * math.log(p)
    return e


def _spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    rx = [sorted(xs).index(v) for v in xs]
    ry = [sorted(ys).index(v) for v in ys]
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) ** 0.5) * (sum((b - my) ** 2 for b in ry) ** 0.5)
    return num / den if den else 0.0


def analyze_ecosystem(leagues=None, seasons=100):
    """Run the speed-sim over many leagues and report ecosystem verdicts."""
    if leagues is None:
        leagues = list(CLUB_LEAGUES_DB.keys())
    t_start = time.time()
    agg = {"leagues": 0, "teams": 0, "dynasties": 0, "dynasty_teams": [],
           "underdog_titles": 0, "underdog_teams": [],
           "emergent_stars": 0, "old_decliners": 0, "young_risers": 0,
           "transfer_corr": [], "entropy_start": [], "entropy_end": [],
           "avg_goals": [], "retirements": 0, "transfers": 0,
           "upgrades": 0, "intakes": 0, "distinct_champs": []}
    all_champ_lists = {}
    for li, L in enumerate(leagues):
        teams = build_league_teams(L)
        identity = {t.name: squad_rating(t) for t in teams}
        sorted_id = sorted(identity.items(), key=lambda kv: -kv[1])
        bottom_names = {n for n, r in sorted_id[len(sorted_id) // 2:]}
        champ_seq = []
        stars = {}
        gains = {t.name: 0.0 for t in teams}
        pts_acc = {t.name: 0.0 for t in teams}
        entropy_first = _style_entropy(teams)
        ent0 = entropy_first
        ret = tra = upg = inte = goals = matches = 0
        for s in range(seasons):
            standings = fast_simulate_season(teams, luck=FAST_LUCK, collect_goals=False)
            champ_seq.append(standings[0].name)
            goals += sum(t.gf for t in teams)
            matches += sum(t.wins for t in teams) + sum(t.draws for t in teams) // 2
            for i, t in enumerate(standings):
                pts_acc[t.name] += t.points
            for t in teams:
                for p in t.players:
                    if p.rating >= 68:
                        k = (t.name, p.name)
                        e = stars.get(k)
                        if e is None:
                            stars[k] = [p.age, p.rating, p.rating]
                        else:
                            if p.rating < e[1]:
                                e[1] = p.rating
                            if p.rating > e[2]:
                                e[2] = p.rating
            r = advance_season(teams)
            ret += r["retirements"]; tra += r["transfers"]
            upg += r["upgrades"]; inte += r["intakes"]
        for t in teams:
            gains[t.name] = t.gains_net
        entropy_last = _style_entropy(teams)
        rank_names = sorted(pts_acc.keys(), key=lambda n: -pts_acc[n])
        avg_rank = {n: i + 1 for i, n in enumerate(rank_names)}
        final_pts = {t.name: t.points for t in teams}
        champ_names = sorted(set(champ_seq))
        distinct = len(champ_names)
        max_run = cur = 0
        prev = None
        for c in champ_seq:
            cur = cur + 1 if c == prev else 1
            prev = c
            max_run = max(max_run, cur)
        top_share = max(champ_seq.count(n) for n in champ_names) / seasons if champ_names else 0
        dynasty = max_run >= 5 or top_share >= 0.6
        dynasty_team = None
        if max_run >= 5 or top_share >= 0.6:
            dynasty_team = max(champ_names, key=lambda n: champ_seq.count(n))
        underdogs = [c for c in champ_names if c in bottom_names]
        underdog_wins = sum(1 for c in champ_seq if c in bottom_names)
        emergent = 0
        old_decline = 0
        young_rise = 0
        for (tn, pn), (a0, mn, mx) in stars.items():
            if mn <= 72 and mx >= 80:
                emergent += 1
            if a0 >= 30 and mn < mx - 4:
                old_decline += 1
            if a0 <= 22 and mx >= 78:
                young_rise += 1
        rank_by_gain = None
        names = list(gains.keys())
        corr = _spearman([gains[n] for n in names], [pts_acc[n] for n in names])
        all_champ_lists[L] = champ_seq
        agg["leagues"] += 1
        agg["teams"] += len(teams)
        agg["dynasties"] += 1 if dynasty else 0
        if dynasty_team:
            agg["dynasty_teams"].append((L, dynasty_team, max_run, round(top_share * 100)))
        agg["underdog_titles"] += underdog_wins
        agg["underdog_teams"].extend((L, u) for u in underdogs)
        agg["emergent_stars"] += emergent
        agg["old_decliners"] += old_decline
        agg["young_risers"] += young_rise
        agg["transfer_corr"].append(corr)
        agg["entropy_start"].append(ent0)
        agg["entropy_end"].append(entropy_last)
        agg["avg_goals"].append(goals / max(1, matches))
        agg["retirements"] += ret
        agg["transfers"] += tra
        agg["upgrades"] += upg
        agg["intakes"] += inte
        agg["distinct_champs"].append(distinct)
        if li % 25 == 0 or li == len(leagues) - 1:
            el = time.time() - t_start
            print("  [{0}/{1}] {2}: dyn={3} underdog_titles={4} emergent={5} tcorr={6:+.2f} ({7:.0f}s elapsed)".format(li+1, len(leagues), L, dynasty, len(underdogs), emergent, corr, el))
    print_ecosystem_report(agg, seasons)
    return agg


def print_ecosystem_report(agg, seasons):
    L = agg["leagues"]
    print("\n" + "=" * 62)
    print("  ECOSYSTEM REPORT  ({} leagues x {} seasons, {} teams)".format(L, seasons, agg["teams"]))
    print("=" * 62)
    gpg = sum(agg["avg_goals"]) / max(1, L)
    print("\n  MATCH WORLD: {0:.2f} goals/game (real ~2.6)".format(gpg))
    print("  Retirements {0} | Transfers {1} ({2} upgrades) | Youth intakes {3}".format(agg['retirements'], agg['transfers'], agg['upgrades'], agg['intakes']))
    print("\n  DYNASTIES (>=5 straight or >=60% of titles):")
    for Ln, tn, run, share in sorted(agg["dynasty_teams"], key=lambda x: -x[3])[:12]:
        print("    {0}: {1} — best run {2}, {3}% of titles".format(Ln, tn, run, share))
    if not agg["dynasty_teams"]:
        print("    none (healthy churn)")
    print("\n  UNDERDOG CHAMPIONS: {0} cases across {1} leagues".format(len(agg['underdog_teams']), L))
    for Ln, u in agg["underdog_teams"][:8]:
        print("    {0}: {1}".format(Ln, u))
    print("\n  PLAYER WORLD: {0} rising stars (started <=74, reached >=80)".format(agg['emergent_stars']))
    print("  {0} young risers (<=22 -> >=78), {1} aging decliners (30+ dropped 4+)".format(agg['young_risers'], agg['old_decliners']))
    tc = agg["transfer_corr"]
    print("\n  TRANSFER IMPACT: mean rank-correlation gain vs table {0:+.2f} (+ => buying talent correlates with finishing higher)".format(sum(tc)/max(1,len(tc))))
    es = agg["entropy_start"]; ee = agg["entropy_end"]
    print("  TACTICAL EVOLUTION: style entropy {0:.3f} -> {1:.3f} (max {2:.3f})".format(sum(es)/max(1,len(es)), sum(ee)/max(1,len(ee)), math.log(4)))
    dc = agg["distinct_champs"]
    print("  COMPETITIVENESS: avg {0:.1f} distinct champions per league (across {1} leagues)".format(sum(dc)/max(1,len(dc)), len(dc)))
    return agg


# ====================================================================
# CAREER MODE
# ====================================================================

def _pick_league(prompt="  Select a league:"):
    league_names = list(CLUB_LEAGUES_DB.keys())
    print("\n{0}".format(prompt))
    for i, lg in enumerate(league_names, 1):
        print("    {0:2d}. {1}".format(i, lg))
    print("    0. Back")
    try:
        sel = input("  League: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if sel == "0":
        return None
    try:
        idx = int(sel) - 1
        if 0 <= idx < len(league_names):
            return league_names[idx]
    except ValueError:
        pass
    print("  Invalid choice.")
    return None


def _best_player(team):
    if not team.players:
        return None
    return max(team.players, key=lambda p: p.rating)


def _top_scorer(teams):
    players = [p for t in teams for p in t.players if p.goals]
    if not players:
        return None
    return max(players, key=lambda p: p.goals)


def play_career():
    league = _pick_league("\n  Career Mode — pick a league to manage in:")
    if not league:
        return
    teams = build_league_teams(league)
    ranked = sorted(teams, key=lambda t: -squad_rating(t))
    print("\n  {0} clubs by strength:".format(league))
    for i, t in enumerate(ranked, 1):
        print("    {0:2d}. {1}  (rating {2:.1f})".format(i, t.name, squad_rating(t)))
    print("    0. Back")
    try:
        sel = input("\n  Pick your club: ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if sel == "0":
        return
    try:
        idx = int(sel) - 1
        if not (0 <= idx < len(ranked)):
            print("  Invalid choice.")
            return
    except ValueError:
        print("  Invalid choice.")
        return
    club = ranked[idx]
    others = [t for t in teams if t is not club]
    print("\n  You're in charge of {0} ({1}). Good luck!".format(club.name, league))
    season_no = 0
    year = 2025
    club_titles = 0
    while True:
        season_no += 1
        year += 1
        standings = fast_simulate_season(teams, luck=FAST_LUCK, collect_goals=True)
        log = advance_season(teams)
        position = next(i for i, t in enumerate(standings, 1) if t.name == club.name)
        champion = standings[0]
        if champion is club:
            club_titles += 1
        print("\n" + "=" * 62)
        print("  {0:>2}. {1} — {2}".format(season_no, year, league.upper()))
        print("=" * 62)
        print("  CHAMPION: {0} ({1} pts, GD {2:+d})".format(champion.name, champion.points, champion.gd))
        print("  YOUR CLUB: {0} — {1}{2} ({3} pts, {4}W {5}D {6}L, GD {7:+d})".format(club.name, position, 'st' if position==1 else 'nd' if position==2 else 'rd' if position==3 else 'th', club.points, club.wins, club.draws, club.losses, club.gd))
        top_sc = _top_scorer(teams)
        if top_sc:
            sc_team = next((t.name for t in teams if top_sc in t.players), "?")
            print("  TOP SCORER: {0} ({1}) — {2} goals".format(top_sc.name, sc_team, top_sc.goals))
        best = _best_player(club)
        if best:
            print("  YOUR BEST PLAYER: {0} ({1}) rating {2}, age {3}".format(best.name, best.position, best.rating, best.age))
        # club transfers
        ins = log["in"].get(club.name) or []
        outs = log["out"].get(club.name) or []
        if ins:
            print("  SIGNED: " + ", ".join("{0} ({1})".format(n, r) for n, pos, r in sorted(ins, key=lambda x: -x[2])[:5]))
        if outs:
            print("  SOLD/LEFT: " + ", ".join("{0} ({1})".format(n, r) for n, pos, r in sorted(outs, key=lambda x: -x[2])[:5]))
        cl_ret = [x for x in log["retired"] if x[0] == club.name]
        for name, pos, age, r in [x[1:] for x in cl_ret]:
            print("  RETIRED: {0} ({1}, age {2}, peak-ish {3})".format(name, pos, age, r))
        cl_int = log["intake"].get(club.name) or []
        if cl_int:
            print("  ACADEMY: " + ", ".join("{0} ({1}, {2}, {3})".format(n, pos, r, a) for n, pos, r, a in sorted(cl_int, key=lambda x: -x[2])[:3]))
        print("  SQUAD: rating {0:.1f}, size {1}, avg age {2:.1f}".format(squad_rating(club), len(club.players), sum(p.age for p in club.players)/len(club.players)))
        print("=" * 62)
        if position == 1:
            print("  🏆 CHAMPIONS! ({0} career title{1} with {2})".format(club_titles, 's' if club_titles != 1 else '', club.name))
        try:
            cont = input("\n  Continue to next season? (Enter = yes, q = quit) ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cont == "q":
            break
    print("\n  Career ended: {0} seasons with {1} — {2} title{3}.".format(season_no, club.name, club_titles, 's' if club_titles != 1 else ''))


# ====================================================================
# REALITY BENCHMARK
# ====================================================================

def run_benchmark(matches=10000, commentate=False):
    print("\nRunning {0}-match benchmark...".format(matches))
    total = {"goals": 0, "shots": 0, "sot": 0, "fouls": 0, "cards": 0,
             "home_wins": 0, "draws": 0, "away_wins": 0, "corners": 0}
    league_teams_cache = {}
    n_teams = len(ALL_NATIONAL_ROSTERS)
    team_names = list(ALL_NATIONAL_ROSTERS.keys())
    t0 = time.time()
    for i in range(matches):
        t1 = _build_national_team(random.choice(team_names))
        t2 = _build_national_team(random.choice(team_names))
        engine = RealisticMatchEngine()
        r = engine.simulate_match(t1, t2)
        total["goals"] += r["goals1"] + r["goals2"]
        total["shots"] += r["shots1"] + r["shots2"]
        total["sot"] += r["sot1"] + r["sot2"]
        total["fouls"] += r["fouls1"] + r["fouls2"]
        total["cards"] += r["cards1"] + r["cards2"]
        total["corners"] += r["corners1"] + r["corners2"]
        if r["goals1"] > r["goals2"]:
            total["home_wins"] += 1
        elif r["goals1"] == r["goals2"]:
            total["draws"] += 1
        else:
            total["away_wins"] += 1
        if (i+1) % (max(1, matches // 20)) == 0:
            elapsed = time.time() - t0
            rate = (i+1) / elapsed if elapsed > 0 else 0
            print("  ...{0}/{1} ({2:.0f}/s)".format(i+1, matches, rate))
    elapsed = time.time() - t0
    print("\n{0}".format('=' * 50))
    print("  BENCHMARK RESULTS ({0} matches, {1:.0f}s)".format(matches, elapsed))
    print("{0}".format('=' * 50))
    m = max(1, matches)
    print("  Goals/game:       {0:.2f}  (ref: 2.2-3.2)".format(total['goals']/m))
    print("  Shots/game:       {0:.1f}  (ref: 22-32)".format(total['shots']/m))
    print("  SoT/game:         {0:.1f}  (ref: 8-13)".format(total['sot']/m))
    print("  Fouls/game:       {0:.1f}  (ref: 18-28)".format(total['fouls']/m))
    print("  Yellow cards/game:{0:.1f}  (ref: 2-5)".format(total['cards']/m))
    print("  Corners/game:     {0:.1f}  (ref: 8-12)".format(total['corners']/m))
    print("  Home win %:       {0:.1f}%".format(total['home_wins']/m*100))
    print("  Draw %:           {0:.1f}%".format(total['draws']/m*100))
    print("  Away win %:       {0:.1f}%".format(total['away_wins']/m*100))
    return total

# ====================================================================
# MULTI-SEASON AGGREGATE
# ====================================================================

def simulate_seasons(league_name, num_seasons=100, commentate=False):
    print("Simulating {0} seasons of {1}...".format(num_seasons, league_name))
    champion_counts = {}
    dynasty_squads = {}
    season_goals = []
    t0 = time.time()
    for s in range(num_seasons):
        teams = build_league_teams(league_name)
        standings = simulate_season(teams, commentate=commentate)
        champion = standings[0][0]
        champion_counts[champion] = champion_counts.get(champion, 0) + 1
        if _copy is not None and champion not in dynasty_squads:
            dynasty_squads[champion] = _copy.deepcopy(standings[0][1]["team"])
        avg_goals = sum(s["gf"] + s["ga"] for _, s in standings) / max(1, len(standings))
        season_goals.append(avg_goals)
        print("  Season {0}: {1} ({2} pts)".format(s + 1, champion, standings[0][1]['pts']))
        if (s+1) % max(1, num_seasons // 10) == 0:
            print("  ...{0}/{1} ({2:.0f}s)".format(s+1, num_seasons, time.time()-t0))
    elapsed = time.time() - t0
    print("\n{0}".format('=' * 50))
    print("  {0} SEASONS OF {1} ({2:.0f}s)".format(num_seasons, league_name.upper(), elapsed))
    print("{0}".format('=' * 50))
    print("\n  Title Winners:")
    for i, (team, count) in enumerate(sorted(champion_counts.items(), key=lambda x: -x[1])[:10], 1):
        pct = count / num_seasons * 100
        print("    {0:2d}. {1:<25s} {2:3d} titles ({3:.1f}%)".format(i, team, count, pct))
    print("\n  Dynasty squads (champions with 3+ titles):")
    shown = 0
    for team, count in sorted(champion_counts.items(), key=lambda x: -x[1]):
        if count < 3 or shown >= 5:
            continue
        sq = dynasty_squads.get(team)
        core = ", ".join(p.name for p in sq.players[:6]) if sq else "-"
        print("    {0} ({1} titles): {2}".format(team, count, core))
        shown += 1
    avg_goals = sum(season_goals) / len(season_goals)
    print("\n  Avg goals/team/season: {0:.1f}".format(avg_goals))
    diversity = len(champion_counts) / max(1, num_seasons) * 100
    print("  Unique champions: {0} ({1:.1f}% diversity)".format(len(champion_counts), diversity))
    return champion_counts


if __name__ == "__main__":
    main_menu()
