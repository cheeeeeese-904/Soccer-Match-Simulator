"""Match engine (sections 7-9, 21-24, 27-28, 35-39, 41-44 of the blueprint).

The Match class runs an entire football match as a chain of possessions,
each resolved against concrete attributes, with score-state behaviour,
fatigue, momentum, substitutions, injuries, refereeing and stoppage time
threaded through.  Everything ends up in the event log; statistics and
commentary are read back from it.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

from football_sim.core.match_state import MatchState, MatchContext
from football_sim.core.rng import RandomStream
from football_sim.core import validation
from football_sim.teams import team_strength as ts
from football_sim.teams.team import Team
from football_sim.teams.tactics import Tactic
from football_sim.match.weather import Weather
from football_sim.match.referee import Referee
from football_sim.match import stoppage_time as stg_time
from football_sim.match import penalties as pens
from football_sim.match.var import maybe_var_check
from football_sim.match.injuries import roll_injury, apply_injury
from football_sim.match.substitutions import (perform_substitution,
                                             halftime_substitutions,
                                             sub_worthwhile)
from football_sim.simulation import pitch
from football_sim.simulation import possession as poss
from football_sim.simulation import transitions as trans
from football_sim.simulation import set_pieces as sp
from football_sim.simulation import shooting as shootmod
from football_sim.simulation import defending as defmod
from football_sim.simulation import character as char_mod
from football_sim.tactics import adjustments as adj
from football_sim.tactics import pressing as pressing_mod
from football_sim.tactics import buildup as buildup_mod
from football_sim.tactics import matchups as matchup_mod
from football_sim.players import fatigue as fatigue_mod
from football_sim.players.player import Player
from football_sim.world.squads import _pick_pool, _rand_name

REFEREE_NAMES = (
    "Pierluigi Collina", "Howard Webb", "Pierluigi Pairetto",
    "Slavko Vincic", "Danny Makkelie", "Felix Brych", "Anthony Taylor",
    "Clement Turpin", "Bjorn Kuipers", "Szymon Marciniak", "Wojciech Marciniak",
    "Istvan Kovacs", "Carlos del Cerro", "Jesus Gil Manzano", "Guido Winkmann",
)


# Tactic-diff noise floor.  Two tactics are treated as identical if
# every setting differs by less than this.  Set to 0.04 to align with
# :data:`football_sim.tactics.adjustments.NOISE_FLOOR`, so a single
# checkpoint whose total per-knob moves are below the floor gets
# dropped silently instead of polluting the log.
#
# Realism correction vs the previous 0.02 floor:  the per-knob deltas
# in :func:`tactical_response` are ~0.003-0.006 per call, so with
# 0.02 the diff-gate fires every 3-7 calls, producing
# TACTICAL_CHANGE events for changes of 0.01-0.02 that aren't
# meaningful to a viewer.  0.04 means a change needs to be 0.04
# or more to fire, which is roughly once per 6-13 calls — a more
# broadcast-like cadence.
DIFF_NOISE_FLOOR = 0.04

# One-man advantage multiplies the effective press on the reduced team
# by (1 + 0.10) per spare body.  A man-down side faces noticeably more
# pressure (fewer outlets; the spare defender everywhere), so its
# possessions turn over more and possession share falls — while at 11v11
# the factor is 1.0 and nothing changes.
MAN_GAP_PRESSURE = 0.10

# Team confidence from recent results (feature 8).  Same order of magnitude
# as the morale term above (0.02 across a 100-point morale swing), scaled by
# a recency-weighted -1..+1 confidence signal, so a side in a hot run presses
# and passes a little sharper without turning form into a cheat code.
CONFIDENCE_WEIGHT = 0.015


def _tactic_differs(a: Tactic, b: Tactic) -> bool:
    """True iff two tactics differ in any user-visible way.

    We compare settings (numeric) and formation (dict).  A tactic
    that only differs by floating-point noise is treated as
    identical.  This is the single source of truth for "did anything
    actually change" used by ``_react_tactical`` and
    ``_tactical_checkpoint`` so we don't spam TACTICAL_CHANGE events
    every few minutes.

    Realism correction vs the previous cut:  the settings dict holds
    a mix of numeric 0..1 knobs (``risk``, ``pressing``, ...) *and*
    a handful of string-valued keys (``style``, sometimes
    ``formation``).  Converting every value to ``float`` blew up
    with ``ValueError: could not convert string to float: '4-2-3-1'``
    on the first checkpoint.  We now compare each value as itself
    and only use a numeric tolerance for genuinely numeric entries;
    strings are compared exactly.
    """
    if a.formation() != b.formation():
        return True
    keys = set(a.settings.keys()) | set(b.settings.keys())
    for k in keys:
        av = a.settings.get(k, 0.0)
        bv = b.settings.get(k, 0.0)
        # numeric comparison with the noise floor
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            if abs(float(av) - float(bv)) > DIFF_NOISE_FLOOR:
                return True
        # string / fallback comparison
        elif av != bv:
            return True
    return False


def _max_setting_diff(a: Tactic, b: Tactic) -> float:
    """Return the largest absolute delta across numeric settings."""
    md = 0.0
    for k in set(a.settings.keys()) | set(b.settings.keys()):
        av = a.settings.get(k, 0.0)
        bv = b.settings.get(k, 0.0)
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            md = max(md, abs(float(av) - float(bv)))
    return md


class MatchSim:
    """Live context helper used by the possession code and tactics."""

    def __init__(self, state: MatchState, rng: RandomStream):
        self.state = state
        self.rng = rng
        self._tactics: List[Tactic] = [state.home_team.tactic, state.away_team.tactic]
        self._strengths: List[dict] = [ts.strengths(state.home_team),
                                       ts.strengths(state.away_team)]
        self._matchup: Dict[str, dict] = matchup_mod.matchup(
            self._tactics[0], self._tactics[1], state.home_team, state.away_team)
        self.refresh_tactical_intensity()
        self.refresh_high_line_exposure()
        self._refresh_attack_floor()

    # --- basic accessors ----------------------------------------------
    def team(self, idx: int) -> Team:
        return self.state.team(idx)

    def tactic(self, idx: int) -> Tactic:
        return self._tactics[idx]

    def strength(self, idx: int) -> dict:
        return self._strengths[idx]

    def referee(self) -> Optional[Referee]:
        return self.state.referee

    def momentum_bonus(self, idx: int) -> float:
        from football_sim.simulation.modifiers import momentum_bonus
        return momentum_bonus(self.state, idx)

    def form_bonus(self, idx: int) -> float:
        team = self.state.team(idx)
        bonus = (team.morale - 50) / 100.0 * 0.02
        # Confidence from recent results (feature 8).  Exactly 0.0 without
        # form history, so one-off matches stay on the morale-only baseline.
        conf = team.confidence()
        if conf:
            bonus += conf * CONFIDENCE_WEIGHT
        return bonus

    def home_advantage(self, idx: int) -> float:
        """Crowd/familiarity edge for the home side (0.033) and the small
        travel penalty for the visitors (-0.008) at the default 0.55
        home strength.  Folded into pass success so the home team keeps
        the ball a touch more and turns that into the marginally higher
        chance volume real home sides enjoy.  Previously this helper was
        dead code and home advantage lived only in a token momentum
        bump, which is why even fixtures were settling on draws rather
        than the narrow home wins real football produces."""
        from football_sim.simulation.modifiers import home_advantage
        return home_advantage(self.state, idx)

    def weather(self, key: str) -> float:
        from football_sim.simulation.modifiers import weather_penalty
        return weather_penalty(self.state, key)

    def fatigue_mult(self) -> float:
        return self.state.weather_modifiers.get("fatigue_mult", 1.0)

    def counter_quality(self, recovering_idx: int, losing_idx: int,
                        zone: int) -> float:
        """Quality of a counter chance (0..1).  See
        :func:`football_sim.simulation.transitions.counter_quality`."""
        return trans.counter_quality(
            self.state, self.state.team(recovering_idx),
            self.state.team(losing_idx), zone,
        )

    # --- gap-scaled attack floor --------------------------------------
    # Season-quality compression.  Below ATTACK_FLOOR_START ability
    # points of separation the engine is untouched, so calibration
    # parity fixtures behave byte-identically.  Above it the possession
    # battle is progressively compressed in both directions: the
    # underdog keeps enough of the ball to register a few shots and
    # corners instead of being shut out (previously a 24-point gap left
    # the weaker team with 0 shots in 20-83% of games), while the
    # favourite converts a little less so the game does not open up.
    # FULL is the gap at which the maximum compression applies; MAX caps
    # how much of the quality edge is removed (never flips the
    # favourite).  MAX stays low: too much compression props the weak
    # side up so hard it becomes a co-equal (it was generating ~40 shots
    # against a dominant team), which reads as neither a hammering nor
    # a real contest.
    ATTACK_FLOOR_START = 10.0
    ATTACK_FLOOR_FULL = 30.0
    ATTACK_FLOOR_MAX = 0.30

    # Favourite shot selectivity.  This has its own, shallower ramp
    # (VOLUME_START/FULL) so mild mismatches start self-limiting too,
    # not only the truly lopsided ones.  Their chances arrive against a
    # weak press, so they sail past the ordinary shot-quality gate and
    # turn into 36-47 pot-shots with a ~0.09 xG average (plus the saves
    # / blocks / corners those shots spawn).  Raising the gate makes the
    # strolling favourite pull the trigger only on a proper opening, so
    # blowouts stop reading as shot spam while the outcome is untouched.
    # Zero for the underdog and at parity.
    VOLUME_START = 3.0
    VOLUME_FULL = 26.0
    VOLUME_MAX = 0.55

    # Underdog foul pressure.  Same ramp as the shot selectivity: a side
    # being overrun concedes contact challenges when it finally meets the
    # ball — losing teams pull shirts and lunge to stop attacks, which is
    # where a one-sided game's fouls (and the chasing side's yellows)
    # actually come from.  Zero at parity and for the favourite.
    FOUL_MAX = 0.25

    # Underdog shot desperation.  Same ramp: an overrun side that
    # finally breaks into a chance lets fly instead of passing it back
    # into the siege.  Real parked buses still register their handful
    # of pot-shots (4-8 even in a hammering); without this the rarity
    # of their chances leaves 1-2-shot tail games that real football
    # rarely produces.  Kept small — combined with a compressed
    # possession floor it was handing a minnow 20-40 shots.  It lifts the
    # *attempt* rate only — the chances are still low-quality, so xG/SOT
    # stay honest.  Zero at parity.
    SHOT_DESPERATION_MAX = 0.15

    def _refresh_attack_floor(self) -> None:
        abil = [self.state.team(0).mean_ability(),
                self.state.team(1).mean_ability()]
        self._mean_ability = abil
        span = self.ATTACK_FLOOR_FULL - self.ATTACK_FLOOR_START
        t = (abs(abil[0] - abil[1]) - self.ATTACK_FLOOR_START) / span
        t = max(0.0, min(1.0, t))
        # Single pair-level compression, applied to *both* directions of
        # the possession battle (an overmatched side retains more, and a
        # favourite converts less).  Keeping it symmetric stops extreme
        # gaps from becoming more open / higher-volume for the favourite
        # while the underdog is propped up.
        self._pair_floor = t * self.ATTACK_FLOOR_MAX
        self._gap_suppression = [0.0, 0.0]
        for i in (0, 1):
            if abil[i] < abil[1 - i]:
                self._gap_suppression[i] = self._pair_floor
        # Volume / foul / desperation levers use their own, shallower gap
        # ramp (VOLUME_START/FULL) so *mild* mismatches — where a favourite
        # already over-produces against a soft press — start self-limiting
        # before the scoreline turns into shot spam.  All four stay exactly
        # zero at parity, so balanced fixtures are bit-for-bit unchanged.
        vspan = self.VOLUME_FULL - self.VOLUME_START
        tv = (abs(abil[0] - abil[1]) - self.VOLUME_START) / vspan
        tv = max(0.0, min(1.0, tv))
        # Volume damping applies to the stronger side only.
        self._volume_damping = [0.0, 0.0]
        vs = tv * self.VOLUME_MAX
        for i in (0, 1):
            if abil[i] > abil[1 - i]:
                self._volume_damping[i] = vs
        # Underdog foul pressure likewise zero at parity.
        self._foul_boost = [0.0, 0.0]
        fb = tv * self.FOUL_MAX
        for i in (0, 1):
            if abil[i] < abil[1 - i]:
                self._foul_boost[i] = fb
        # Underdog shot desperation likewise zero at parity.
        self._shot_desperation = [0.0, 0.0]
        sd = tv * self.SHOT_DESPERATION_MAX
        for i in (0, 1):
            if abil[i] < abil[1 - i]:
                self._shot_desperation[i] = sd

    def gap_suppression(self, idx: int) -> float:
        """0..1 (capped) attack-floor relief for team ``idx``.  Non-zero
        only for the weaker side, and zero for gaps under the start
        threshold, so balanced games see no change."""
        return self._gap_suppression[idx]

    def volume_damping(self, idx: int) -> float:
        """0..1 shot-selectivity damping for team ``idx``.  Non-zero only
        for the *stronger* side in a mismatch, raising its shot-quality
        gate so a dominant team stops firing pot-shots from anywhere.
        Zero for the underdog and at parity."""
        return self._volume_damping[idx]

    def foul_boost(self, idx: int) -> float:
        """0..1 extra foul-call pressure enjoyed by team ``idx`` as the
        tackling side.  Non-zero only for the *weaker* side — an
        overrun team commits contact fouls to stop attacks.  Zero at
        parity."""
        return self._foul_boost[idx]

    def shot_desperation(self, idx: int) -> float:
        """0..1 extra willingness for team ``idx`` to shoot on sight when
        it finally creates a chance.  Non-zero only for the *weaker*
        side — real buses still get their pot-shots.  Zero at parity,
        so balanced fixtures draw no extra randomness."""
        return self._shot_desperation[idx]

    def compressed_defender_ability(self, attacker_idx: int) -> float:
        """Opponent mean ability as used in possession contests, with the
        pair's quality gap shrunk by the attack floor.  For the weaker
        attacker the opponent looks less dominant; for the stronger
        attacker the opponent looks harder to play through.  At parity
        this is exactly the raw value."""
        own = self._mean_ability[attacker_idx]
        opp = self._mean_ability[1 - attacker_idx]
        return own + (opp - own) * (1.0 - self._pair_floor)

    # --- fatigue routing ----------------------------------------------
    def refresh_tactical_intensity(self) -> None:
        """Cache the per-team 0..1 tactical intensity on
        :class:`MatchState`.  Reads through
        :meth:`Team.tactical_intensity` so there is one canonical
        definition of the value."""
        self.state.tactical_intensity = [
            self.state.team(0).tactical_intensity(),
            self.state.team(1).tactical_intensity(),
        ]

    def refresh_high_line_exposure(self) -> None:
        """Cache per-team 0..1 high-line exposure.  Same canonical
        helper pattern as tactical intensity."""
        self.state.high_line_exposure = [
            self.state.team(0).high_line_exposure(),
            self.state.team(1).high_line_exposure(),
        ]

    def fatigue_cost(self, team_idx: int, action: str, player: Player) -> float:
        """Compute the fatigue cost of an action for ``player`` on
        ``team_idx``, scaling by the team's current tactical intensity.

        All attribute reads go through ``Player.attr`` / ``Player.age``
        — no more duck typing.
        """
        heat_mult = self.state.weather_modifiers.get("heat_fatigue", 1.0)
        return fatigue_mod.cost(
            action,
            work_rate_attr=player.attr("work_rate"),
            age=player.age,
            heat_multiplier=heat_mult,
            tactical_intensity=self.state.tactical_intensity[team_idx],
        )

    def apply_fatigue(self, team_idx: int, player: Optional[Player],
                      action: str) -> None:
        """Add the routed fatigue cost to ``player``."""
        if player is None or not isinstance(player, Player):
            return
        cost = self.fatigue_cost(team_idx, action, player)
        player.fatigue = fatigue_mod.clamp(player.fatigue + cost)

    # --- positional helpers -------------------------------------------
    def pick_holder(self, idx: int, zone: int):
        team = self.team(idx)
        pitch_players = [p for p in team.on_pitch() if p.current_role != "GK"]
        r = pitch.row(zone)
        if r == pitch.ROW_DEF:
            cand = [p for p in pitch_players if p.current_role in ("CB", "FB", "DM", "CM")]
        elif r == pitch.ROW_MID:
            cand = [p for p in pitch_players if p.current_role in ("CM", "DM", "FB", "AM", "W")]
        else:
            if pitch.is_wide(zone):
                cand = [p for p in pitch_players if p.current_role in ("W", "FB", "AM", "ST")]
            else:
                cand = [p for p in pitch_players if p.current_role in ("ST", "AM", "W", "CM")]
        if not cand:
            cand = pitch_players
        if not cand:
            cand = [p for p in team.squad if p.on_pitch]
        # prefer a player with the ball-playing qualities of the zone
        def score(p):
            role = p.current_role or p.position
            if r == pitch.ROW_ATT:
                base = p.attr("positioning") + p.attr("ball_control") * 0.7
                if role in ("ST", "W", "AM"):
                    base *= 1.35
                elif role in ("CB", "FB", "DM"):
                    base *= 0.75
                return base
            if r == pitch.ROW_MID:
                base = p.attr("passing") + p.attr("ball_control")
                if role in ("AM", "W", "ST"):
                    base *= 1.08
                return base
            return p.attr("composure") + p.attr("ball_control") * 0.5
        probs = [max(0.1, score(p)) for p in cand]
        return self.rng.choices(cand, weights=probs, k=1)[0]

    def spatial_snapshot(self, attacker_idx: int, zone: int,
                         holder=None):
        """2D positional snapshot (see football_sim.simulation.spatial)."""
        from football_sim.simulation.spatial import build_snapshot
        return build_snapshot(self, attacker_idx, zone, holder)

    def nearest_defender(self, idx: int, zone: int, holder=None):
        """Coordinate-nearest defender to the ball (with the positional
        model the marker of the real 1v1 pair comes back first), falling
        back to the role-based :func:`defending.nearest_defender`."""
        def_team = self.team(idx)
        from football_sim.simulation.spatial import build_snapshot, _distance
        snap = build_snapshot(self, 1 - idx, zone, holder)
        if holder is not None:
            marker = snap.pairs.get(id(holder))
            if marker is not None:
                for p in def_team.on_pitch():
                    if id(p) == marker and p.current_role != "GK":
                        return p
        best_p, best_d = None, float("inf")
        for p in def_team.on_pitch():
            if p.current_role == "GK":
                continue
            dxy = snap.def_pos.get(id(p))
            if dxy is None:
                continue
            d = _distance(snap.ball_xy[0], snap.ball_xy[1], dxy[0], dxy[1])
            if d < best_d:
                best_d, best_p = d, p
        if best_p is not None:
            return best_p
        return defmod.nearest_defender(def_team, zone)

    def _defenders_close(self, idx: int, zone: int, holder=None) -> list:
        """Defenders pressing the ball, chosen *positionally*.

        The count keeps the legacy zone semantics (2 attackers pressing
        in the final third, 1 in the middle, 0 in own third) so the
        pressure geometry and shot volume stay calibrated; *who* presses
        now comes from the 2D positional model — the nearest defenders
        to the ball, with the designated 1v1 marker of ``holder``
        always first.
        """
        def_team = self.team(idx)
        from football_sim.simulation.spatial import build_snapshot, _distance
        snap = build_snapshot(self, 1 - idx, zone, holder)
        n = 2 if pitch.is_attacking_third(zone) \
            else (1 if pitch.row(zone) == pitch.ROW_MID else 0)
        if n <= 0:
            return []
        cands = []
        for p in def_team.on_pitch():
            if p.current_role == "GK":
                continue
            dxy = snap.def_pos.get(id(p))
            if dxy is None:
                continue
            d = _distance(snap.ball_xy[0], snap.ball_xy[1], dxy[0], dxy[1])
            cands.append((d, p))
        cands.sort(key=lambda t: t[0])
        ordered = [p for _d, p in cands]
        if holder is not None:
            marker = snap.pairs.get(id(holder))
            if marker is not None:
                for p in def_team.on_pitch():
                    if id(p) == marker and p.current_role != "GK":
                        if p in ordered:
                            ordered.remove(p)
                        ordered.insert(0, p)
                        break
        return ordered[:n]

    def defenders_close(self, idx: int, zone: int, holder=None) -> list:
        return self._defenders_close(idx, zone, holder)

    def block_prob(self, idx: int, zone: int) -> float:
        defs = self.defenders_close(idx, zone)
        p = defmod.shot_block_probability(defs, zone)
        return p * (0.78 + self.momentum_bonus(1 - idx) * 0.30)

    def pressure_on(self, attacker_idx: int, zone: int) -> float:
        defending = 1 - attacker_idx
        p = pressing_mod.effective_press(self, defending, zone)
        # Man-advantage pressure: extra bodies press, not just occupy.
        # A man-down side faces more effective press (fewer outlets, the
        # spare defender chases), and a man-down side pressing has fewer
        # bodies to close down with.  Counts on_pitch (red cards set
        # on_pitch = False), so parity fixtures are untouched.
        n_att = len([x for x in self.team(attacker_idx).on_pitch()])
        n_def = len([x for x in self.team(defending).on_pitch()])
        gap = n_def - n_att
        if gap != 0:
            p *= (1.0 + MAN_GAP_PRESSURE * gap)
        siege = self.state.siege_level(attacker_idx)
        if siege > 0.0:
            # A team that has survived a long sticky spell gets a
            # reprieve while the opposition resets: their effective
            # press against this side relaxes, which gives the pinned
            # team real build-up space (and realistic counter legs)
            # instead of a death spiral where every touch turns over.
            # Gated by the strict siege_level (long drought + a 10+ shot
            # opposition barrage), so parity fixtures never see it.
            p *= (1.0 - 0.20 * siege)
        # Gap-scaled attack floor: an overmatched side is allowed to
        # play through a fraction of the press, so its few possessions
        # survive long enough to reach the final third.  Zero for even
        # or stronger attackers, so parity is untouched.
        p *= (1.0 - self._gap_suppression[attacker_idx])
        delta = self._matchup["home" if attacker_idx == 0 else "away"].get("pressure_boost", 0.0)
        return max(0.05, min(0.95, p + delta))

    # --- tactical changes ----------------------------------------------
    def apply_tactic(self, idx: int, tactic: Tactic, *,
                     log_event: bool = True) -> bool:
        """Apply ``tactic`` to team ``idx`` if it actually differs
        from the current one.  Returns True iff a change was made.

        ``log_event=False`` skips the TACTICAL_CHANGE event for
        bookkeeping-only updates (e.g., strength regen after a
        substitution).  We never call ``regen_strengths`` if the
        tactic is identical, because nothing changed.

        Realism correction vs the previous cut:  the
        :func:`_tactic_differs` gate is the single source of truth
        for "did anything actually change", but the engine used to
        emit a TACTICAL_CHANGE event in the calling code (``_react_tactical``
        / ``_tactical_checkpoint``) whenever the response *function*
        returned, not whenever the diff actually cleared the noise
        floor.  We now compare the new tactic against the current
        tactic and skip the event if the per-setting diffs are all
        below :data:`DIFF_NOISE_FLOOR`, even if the formation
        changed (a formation change *is* a change, so the diff-gate
        already allows it through).
        """
        if not _tactic_differs(self._tactics[idx], tactic):
            return False
        # Defensive guard:  if the only "change" is the formation
        # but the per-setting diffs are all below the noise floor,
        # we still want to log the formation change (it does matter
        # for shape strength), but only if the formation actually
        # differs.  The above gate already handles that, so we just
        # log it.
        self._tactics[idx] = tactic
        self.team(idx).set_tactic(tactic)
        self.team(idx).reassign_roles()
        self.regen_strengths()
        # a fresh tactic often raises or lowers pressing intensity;
        # re-derive the fatigue / high-line caches immediately.
        self.refresh_tactical_intensity()
        self.refresh_high_line_exposure()
        if log_event:
            self.state.add_event("TACTICAL_CHANGE", team=idx,
                                 note=f"{idx}: {tactic.summary()}")
        return True

    def regen_strengths(self) -> None:
        self._strengths = [ts.strengths(self.team(0)), ts.strengths(self.team(1))]
        self._matchup = matchup_mod.matchup(
            self._tactics[0], self._tactics[1], self.team(0), self.team(1))
        self.refresh_tactical_intensity()
        self.refresh_high_line_exposure()
        self._refresh_attack_floor()


class Match:
    """A single football match between two teams."""

    def __init__(self, home: Team, away: Team, context: Optional[MatchContext] = None,
                 seed: Optional[int] = None, debug: bool = False,
                 store_rng: bool = False):
        self.home = home
        self.away = away
        self.context = context or MatchContext()
        if home is away:
            raise ValueError(f"Match {home.name} vs {away.name}: a team cannot play itself")
        self.seed = seed if seed is not None else self._derive_seed(home, away, self.context)
        self.debug = debug or store_rng
        self.rng = RandomStream(self.seed, debug=self.debug)
        self.state = MatchState(home_team=home, away_team=away,
                                context=self.context, seed=self.seed, debug=self.debug)
        self.state.opening_tactics = [home.tactic.copy() if home.tactic else None,
                                      away.tactic.copy() if away.tactic else None]
        self.state.rng = self.rng
        self.sim = MatchSim(self.state, self.rng)
        self._kickoff_next = 0
        self._force = 0.35
        self._last_pen_goal = False
        self._last_player_counts = (11, 11)
        # match character (hidden evolving identity)
        self._char_last: Optional[str] = None
        self._char_pending: Optional[tuple] = None
        self._char_last_eval: Optional[float] = None
        # dedicated substitution cadence (2H windows offered once each)
        self._sub_windows_done = set()
        # Real competitions allow 3 substitution windows per team in normal
        # time (halftime excluded).  Count unique non-halftime minutes in
        # which a substitution happened, so multiple subs in the same stop
        # consume only one window.
        self._team_sub_windows = [0, 0]
        self._team_sub_window_minutes = [set(), set()]
        # prevent cross-team duplicate player names in logs/reports
        self._dedupe_player_names()

    # ------------------------------------------------------------------
    @staticmethod
    def _derive_seed(home, away, context) -> int:
        raw = f"{home.name}|{away.name}|{context.competition}|{home.team_id}|{away.team_id}"
        return int(hashlib.sha1(raw.encode()).hexdigest()[:8], 16)

    # ------------------------------------------------------------------
    def _dedupe_player_names(self) -> None:
        """Rename synthetic players whose full name collides with another
        player in the match.

        Generated squads draw from the same name pools, so two clubs can
        ship an identical "Emre Andersson" and match reports would attribute
        the Away red card to the Home goalscorer.  When a collision is
        found we keep the first instance (preferring a real-roster player
        when one exists — identical real-world names are plausible) and
        give every other instance a fresh generated name.  Names are
        seeded from the match seed, so replays stay byte-identical.
        """
        squads = list(self.home.squad) + list(self.away.squad)
        count: Dict[str, int] = {}
        for p in squads:
            key = p.name.casefold()
            count[key] = count.get(key, 0) + 1
        dup_keys = [k for k, v in count.items() if v > 1]
        if not dup_keys:
            return
        keep_ids = set()
        for k in dup_keys:
            instances = [p for p in squads if p.name.casefold() == k]
            real = [p for p in instances if getattr(p, "real_roster", False)]
            if len(real) == len(instances):
                continue            # all real-roster: keep as-is
            if real:
                keep_ids.add(id(real[0]))
            else:
                keep_ids.add(id(instances[0]))
        name_rng = RandomStream((self.seed * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)
        # case-folded: ``_fresh_name`` compares folded candidates against this
        # set, so holding original-case names made every lookup miss and the
        # "rename" handed players straight back into an existing name.
        used = {p.name.casefold() for p in squads}
        home_ids = {id(p) for p in self.home.squad}
        for p in squads:
            if id(p) in keep_ids or count[p.name.casefold()] < 2:
                continue
            pool = _pick_pool(self.home.country if id(p) in home_ids
                              else self.away.country)
            p.name = self._fresh_name(name_rng, used, pool, p.name)
            p.player_id = f"{p.name}::{p.position}".replace(" ", "_")
            used.add(p.name.casefold())

    # ------------------------------------------------------------------
    @staticmethod
    def _fresh_name(rng: RandomStream, used: set, pool, old: str) -> str:
        for _ in range(200):
            name = _rand_name(rng, pool)
            if name.casefold() not in used:
                return name
        # tiny-pool exhaustion fallback: disambiguate with a suffix
        for i in range(2, 12):
            cand = f"{old} {'I' * i}"
            if cand.casefold() not in used:
                return cand
        return f"{old} Jr"

    # ------------------------------------------------------------------
    def simulate(self, validate: bool = True, finalize: bool = True):
        """Run the full match.  Returns MatchState."""
        st = self.state
        st.home_team.reset_match_state()
        st.away_team.reset_match_state()

        st.weather = Weather.sample(self.rng)
        st.weather_modifiers = build_weather_mods(st.weather)
        st.referee = Referee.sample(self.rng, list(REFEREE_NAMES))
        self.sim.regen_strengths()

        # home advantage flavour
        if st.home_team.home_strength > 0.5:
            st.bump_momentum(0, 0.04)

        # ---- first half ----
        self._play_period(45.0, half_num=1)
        self._half_time()

        # ---- second half ----
        self._play_period(90.0, half_num=2)

        # ---- extra time / penalties for knockout ties ----
        self._maybe_extra_time()

        st.add_event("FULL_TIME", note=f"{st.score[0]}-{st.score[1]}")
        st.clock.phase = "FT"
        st.match_over = True

        if finalize:
            self._finalize()
        if validate:
            problems = validation.validate(st)
            if problems:
                raise ValueError("Match validation failed:\n" +
                                 "\n".join(f"  - {m}" for _, m in problems[:25]))
        return st

    # ------------------------------------------------------------------
    def _play_period(self, end_min: float, half_num: int) -> None:
        st = self.state
        st.clock.period_end = end_min
        st.phase_start_time = st.clock.minute
        st.clock.phase = ("1H" if half_num == 1 else "2H")
        st.add_event("KICKOFF", team=self._kickoff_next,
                     note=f"minute {int(st.clock.minute)}")
        stg_time.reset_triggers(st)
        if half_num == 1:
            self._maybe_character(force=True)

        attacker = self._kickoff_next
        zone = pitch.kickoff_zone()
        counter = False
        counter_quality = 0.0

        while st.clock.minute < end_min:
            self._maybe_checkpoint(half_num)
            self._maybe_substitutions(half_num)

            _shots_before = list(st.shots)
            st.add_event("POSSESSION_START", team=attacker, zone=zone,
                         data={"counter": bool(counter),
                               "counter_quality": counter_quality})
            _clock_before = st.clock.minute
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.credit_minutes(st.clock.minute - _clock_before)
            holder = getattr(result, "holder", None)
            if holder is not None:
                self.sim.apply_fatigue(attacker, holder, "dribble")
                other_idx = 1 - attacker
                for p in st.team(other_idx).on_pitch():
                    self.sim.apply_fatigue(other_idx, p, "hold")
            self._maybe_character()

            # red cards / injuries may have reduced a side to 10 men.
            # Only react tactically if a real change happened (red card
            # or substitution), so the 32' / 47' "symmetric" change
            # bug is gone.
            counts = (len([p for p in st.team(0).on_pitch()]),
                      len([p for p in st.team(1).on_pitch()]))
            if counts != self._last_player_counts:
                for i in range(2):
                    if counts[i] != self._last_player_counts[i]:
                        self._react_tactical(team_filter=i, reason="red_card_or_injury")
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._maybe_character(force=True)

            # update momentum drift
            dr = self.rng.gauss(0.0, 0.02)
            st.momentum = [max(0.0, min(1.0, m + dr)) for m in st.momentum]

            term = result.terminal
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)

            # sync the siege clock: any team that has put up a shot
            # (open play, corner, or free kick) is no longer starved.
            for i in range(2):
                if st.shots[i] > _shots_before[i]:
                    st.last_shot_minute[i] = st.clock.minute
                    st.last_shot_opp_shots[i] = _shots_before[1 - i]

        # ---- stoppage time ----
        period_label = "1H" if half_num == 1 else "2H"
        added = stg_time.compute_stoppage(st, self.rng)
        st.clock.period_end = end_min + added
        st.clock.phase = period_label + "+" if added > 0 else period_label
        while st.clock.minute < end_min + added:
            _shots_before = list(st.shots)
            st.add_event("POSSESSION_START", team=attacker, zone=zone,
                         data={"counter": bool(counter),
                               "counter_quality": counter_quality})
            _clock_before = st.clock.minute
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.credit_minutes(st.clock.minute - _clock_before)
            holder = getattr(result, "holder", None)
            if holder is not None:
                self.sim.apply_fatigue(attacker, holder, "dribble")
                other_idx = 1 - attacker
                for p in st.team(other_idx).on_pitch():
                    self.sim.apply_fatigue(other_idx, p, "hold")
            self._maybe_character()
            counts = (len([p for p in st.team(0).on_pitch()]),
                      len([p for p in st.team(1).on_pitch()]))
            if counts != self._last_player_counts:
                for i in range(2):
                    if counts[i] != self._last_player_counts[i]:
                        self._react_tactical(team_filter=i, reason="red_card_or_injury")
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._maybe_character(force=True)
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)
            for i in range(2):
                if st.shots[i] > _shots_before[i]:
                    st.last_shot_minute[i] = st.clock.minute
                    st.last_shot_opp_shots[i] = _shots_before[1 - i]
        # No clock rewind: a stoppage possession that overruns the
        # nominal ``end_min + added`` finish keeps its true stamped
        # minute (real clocks never go backwards — the event log must
        # stay monotonic).  Stoppage buckets absorb the usual overshoot.
        if half_num == 1:
            self._kickoff_next = 1 - self._kickoff_next

    # ------------------------------------------------------------------
    #  Restart helpers — every helper returns a 2-tuple
    #  ``(attacker, zone)``.  ``_restart_from`` is responsible for
    #  turning each helper's return into the canonical 4-tuple
    #  ``(attacker, zone, counter, counter_quality)`` the main loop
    #  unpacks, so a mistake in one helper can't break the unpack.
    # ------------------------------------------------------------------
    def _restart_from(self, result, attacker):
        """Map a possession terminal to the next 4-tuple
        ``(attacker, zone, counter, counter_quality)``."""
        term = result.terminal
        if term == "turnover":
            return self._on_turnover(attacker, result)
        if term == "kickoff":
            nxt, zone = self._on_goal_scored(attacker)
            return (nxt, zone, False, 0.0)
        if term == "goal_kick":
            nxt = 1 - attacker
            zone = buildup_mod.start_zone_for_restart(
                self.rng, self.sim.tactic(nxt), "goal_kick")
            return (nxt, zone, False, 0.0)
        if term == "clearance":
            nxt = 1 - attacker
            zone = buildup_mod.start_zone_for_restart(
                self.rng, self.sim.tactic(nxt), "goal_kick_received")
            opp_line = self.sim.tactic(attacker).settings.get("defensive_line", 0.5)
            opp_form = str(self.sim.tactic(attacker).settings.get("formation", ""))
            p_counter = 0.22 + (0.10 if opp_line >= 0.55 or opp_form in ("4-2-4", "3-4-3") else 0.0)
            is_counter = self.rng.chance(min(0.45, p_counter), "counter_from_clearance")
            quality = (self.sim.counter_quality(nxt, attacker, zone)
                       if is_counter else 0.0)
            if is_counter and (opp_line >= 0.55 or opp_form in ("4-2-4", "3-4-3")):
                quality = min(1.0, quality + 0.18)
            return (nxt, zone, is_counter, quality)
        if term == "offside":
            self.state.offsides[attacker] += 1
            self.state.add_event("OFFSIDE", team=attacker,
                                 note="caught offside")
            self.state.add_event("FREE_KICK", team=1 - attacker,
                                 zone=pitch.zone(pitch.ROW_MID, 1),
                                 note="indirect offside")
            nxt = 1 - attacker
            return (nxt, pitch.zone(pitch.ROW_MID, 1), False, 0.0)
        if term == "throw_in":
            nxt = 1 - attacker
            zone = buildup_mod.start_zone_for_restart(
                self.rng, self.sim.tactic(nxt), "throw_in")
            return (nxt, zone, False, 0.0)
        if term == "corner":
            nxt, zone, is_counter = self._on_corner(attacker)
            quality = (self.sim.counter_quality(nxt, attacker, zone)
                       if is_counter else 0.0)
            return (nxt, zone, is_counter, quality)
        if term == "penalty":
            nxt, zone = self._on_penalty(attacker)
            return (nxt, zone, False, 0.0)
        if term == "free_kick":
            nxt, zone = self._on_free_kick(attacker, result)
            return (nxt, zone, False, 0.0)
        # default: turnover-shaped restart
        nxt = 1 - attacker
        zone = buildup_mod.start_zone_for_restart(
            self.rng, self.sim.tactic(nxt), "turnover")
        return (nxt, zone, False, 0.0)

    # ------------------------------------------------------------------
    def _on_turnover(self, attacker, result):
        """Ball lost by ``attacker``; decide if opponents counter.

        Returns the canonical 4-tuple
        ``(recovering, zone, counter, counter_quality)``.
        """
        st = self.state
        rng = self.rng
        recovering = 1 - attacker
        z = pitch.zone(pitch.ROW_MID, 1)
        # Counterpress window: before the recovering side gets to
        # settle, the team that just lost the ball can win it straight
        # back with an immediate press.  High-intensity pressing teams
        # win these regains near the halfway line; a possession that
        # should have turned over instead recycles for the presser.
        # Never a counter (the press has committed everyone), never a
        # final-third gift.
        end_zone = getattr(result, "end_zone", None)
        if end_zone is not None:
            p_cp = trans.counterpress_probability(st, attacker, recovering,
                                                  end_zone)
            if p_cp > 0.0 and rng.chance(p_cp, "counterpress_win"):
                # The press wins it straight back, but the block is
                # committed — this is a *regroup* around the halfway
                # line, never a final-third gift (a win-back in the
                # box does not teleport the whole team there).
                z_regain = pitch.zone(pitch.ROW_MID, pitch.col(end_zone))
                st.add_event("COUNTERPRESS", team=attacker, zone=z_regain,
                             note="won back in the press")
                return (attacker, z_regain, False, 0.0)
        if result.events:
            pass
        recovered_in_att = rng.chance(0.5, "turnover_where")
        p_counter = trans.counter_probability(
            st, st.team(recovering), st.team(attacker),
            z if not recovered_in_att else 2 * 3 + 1,
        )
        # A pinned-down side that finally wins the ball throws numbers
        # forward: the siege ends, so a typically-cautious team becomes
        # far more likely to launch a real counter.
        siege = st.siege_level(recovering)
        if siege > 0:
            p_counter = min(0.85, p_counter + 0.30 * siege)

        # Transition trigger: DEFENSIVE/5-4-1 recovers in own third vs high line.
        rec_tac = self.sim.tactic(recovering)
        rec_form = str(rec_tac.settings.get("formation", ""))
        rec_is_def = rec_form in ("5-4-1", "4-5-1", "5-3-2") or rec_tac.settings.get("defensive_line", 0.5) <= 0.35
        opp_line = self.sim.tactic(attacker).settings.get("defensive_line", 0.5)
        opp_form = str(self.sim.tactic(attacker).settings.get("formation", ""))
        opp_high = opp_line >= 0.55 or opp_form in ("4-2-4", "3-4-3")
        own_third_recovery = pitch.row(z) == pitch.ROW_DEF
        if rec_is_def and opp_high and own_third_recovery:
            p_counter = min(0.92, p_counter + 0.22)

        if rng.chance(p_counter, "counter_launch"):
            start = trans.transition_start_zone(z, recovered_in_att)
            quality = trans.counter_quality(
                st, st.team(recovering), st.team(attacker), start)
            # a desperate break is direct and dangerous
            quality = min(1.0, quality + 0.15 * siege)
            if rec_is_def and opp_high and own_third_recovery:
                quality = min(1.0, quality + 0.20)
            return (recovering, start, True, quality)
        zone = buildup_mod.start_zone_for_restart(
            rng, self.sim.tactic(recovering), "turnover")
        return (recovering, zone, False, 0.0)

    def _on_goal_scored(self, attacker):
        """Team that conceded kicks off again (with VAR review except pens).

        Returns ``(attacker, zone)``.

        Realism correction vs the simple base cut:  previously only
        the *conceding* team got a tactical response after a goal,
        so the leading side never logged a TACTICAL_CHANGE in the
        event stream.  That left the analyse output's "Turning
        points / tactical" section reading ``(none logged)`` for
        matches where the scoreline had clearly shifted, and
        prevented the match-character classifier from picking up
        the "DEFENSIVE" label after the first protect-branch
        response.  We now fire a response for *both* teams; the
        :func:`tactical_response` helper picks the right branch
        (chase vs. protect) from ``diff``, so we just need to
        call it for both.
        """
        st = self.state
        if not self._last_pen_goal:
            situation = ("goal_handball" if self.rng.chance(0.4, "var_goal_kind")
                         else "goal_offside")
            v = maybe_var_check(st, situation)
            if v and v["overturn"]:
                disallowed_goal = None
                for e in reversed(st.events.events()):
                    if e.type == "GOAL" and e.team == attacker:
                        disallowed_goal = e
                        break
                st.score[attacker] -= 1
                st.shots_on_target[attacker] = max(0, st.shots_on_target[attacker] - 1)
                st.shots[attacker] = max(0, st.shots[attacker] - 1)
                st.credit_conceded(1 - attacker, -1)
                shot_xg = float((disallowed_goal.xg if disallowed_goal else 0.0) or 0.0)
                st.xg[attacker] = max(0.0, st.xg[attacker] - shot_xg)
                if disallowed_goal and disallowed_goal.player:
                    for p in st.team(attacker).squad:
                        if p.name == disallowed_goal.player:
                            p.count("goals", -1)
                            p.count("shots", -1)
                            p.count("shots_on_target", -1)
                            p.count("xg", -shot_xg)
                            break
                # Mark the underlying SHOT event as overturned so event-mix and
                # per-half/player xG accounting ignore it consistently.
                disallowed_shot = None
                for e in reversed(st.events.events()):
                    if e.type == "SHOT" and e.team == attacker:
                        if disallowed_goal and disallowed_goal.player and e.player == disallowed_goal.player:
                            disallowed_shot = e
                            break
                        if disallowed_goal and e.minute is not None and disallowed_goal.minute is not None and abs(float(e.minute) - float(disallowed_goal.minute)) <= 1.0:
                            disallowed_shot = e
                            break
                if disallowed_shot is not None:
                    disallowed_shot.type = "VAR_OVERTURNED_SHOT"
                    disallowed_shot.outcome = "var_overturned"
                    disallowed_shot.note = ((disallowed_shot.note or "") + f" [var {situation}]").strip()
                st.add_event("VAR_OVERTURN", team=attacker,
                             note=f"goal disallowed ({situation})",
                             data={"xg": shot_xg, "reason": situation,
                                   "player": disallowed_goal.player if disallowed_goal else None})
                if situation == "goal_offside":
                    st.offsides[attacker] += 1
                    st.add_event("OFFSIDE", team=attacker,
                                 note="var disallowed goal (offside)")
                    fk_zone = buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(1 - attacker), "free_kick")
                    st.add_event("FREE_KICK", team=1 - attacker, zone=fk_zone,
                                 note="var offside restart")
                    return (1 - attacker, fk_zone)
                else:
                    st.fouls[attacker] += 1
                    st.add_event("FOUL", team=attacker,
                                 note=f"var disallowed goal ({situation})")
                    fk_zone = buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(1 - attacker), "free_kick")
                    st.add_event("FREE_KICK", team=1 - attacker, zone=fk_zone,
                                 note="var foul restart")
                    return (1 - attacker, fk_zone)
        self._last_pen_goal = False
        conceding = 1 - attacker

        # Determine the correct label for the scorer based on the new score
        new_diff = st.score[attacker] - st.score[conceding]
        if new_diff > 0:
            scorer_reason = "leading"
        elif new_diff < 0:
            scorer_reason = "chasing"
        else:
            scorer_reason = "equalizing"

        if conceding is not None:
            self._react_tactical(team_filter=conceding, reason="conceded")
        if attacker is not None and attacker != conceding:
            self._react_tactical(team_filter=attacker, reason=scorer_reason)
        self._maybe_character(force=True)
        return (conceding, pitch.kickoff_zone())

    def _on_corner(self, attacker):
        """Resolve a corner kick.

        Returns ``(attacker, zone, is_counter)`` — a 3-tuple.  The
        ``is_counter`` flag is non-zero when the cleared corner turns
        into a quick counter; ``_restart_from`` turns it into a
        counter-quality value.
        """
        st = self.state
        st.corners[attacker] += 1
        st.add_event("CORNER", team=attacker)
        c = sp.resolve_corner(self.sim, attacker)
        r = c["result"]
        if r == "chance":
            damp = self.sim.volume_damping(attacker)
            if damp > 0.0 and self.rng.chance(damp, "vol_damp_corner"):
                # Dominant side passes up a low-value set-piece header:
                # the box is cleared and no shot is credited.  Guarded by
                # ``damp > 0`` so parity matches draw no extra randomness.
                return (1 - attacker,
                        buildup_mod.start_zone_for_restart(
                            self.rng, self.sim.tactic(1 - attacker), "clearance"),
                        False)
            out = shootmod.resolve_shot(self.sim, attacker, c["chance"])
            restart = out.get("restart", "goal_kick")
            if restart == "corner":
                return (attacker, pitch.corner_zone(), False)
            if restart == "kickoff":
                nxt, zone = self._on_goal_scored(attacker)
                return (nxt, zone, False)
            return (1 - attacker,
                    buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(1 - attacker), "goal_kick"),
                    False)
        if r == "penalty":
            st.add_event("PENALTY_AWARD", team=attacker, note="foul in box from corner")
            nxt, zone = self._on_penalty(attacker)
            return (nxt, zone, False)
        if r == "own_goal":
            # The spill is turned into his own net by ``target``, who is an
            # ATTACKING player (best aerial on the attacking side - see
            # set_pieces.resolve_corner).  Resolving the attempt for
            # ``attacker`` credited a goal to the team he put it in his own
            # net against: the report read "Beta Rovers goal (their own
            # defender)" and the man was even handed the goals-above-xG
            # credit for it.  The attempt belongs to the other side -- the
            # keeper trying to save it is ``attacker``'s, which is what
            # passing ``1 - attacker`` gives us.
            misdirected = c["chance"].taker
            out = shootmod.resolve_shot(self.sim, 1 - attacker, c["chance"])
            if out.get("outcome") == "GOAL" and misdirected is not None:
                # nobody scores an own goal in their own stat line
                misdirected.count("goals", -1)
            restart = out.get("restart", "goal_kick")
            if restart == "kickoff":
                nxt, zone = self._on_goal_scored(1 - attacker)
                return (nxt, zone, False)
            # ball was going at ``attacker``'s own net, so the goal kick is
            # theirs - the same side as in the pre-fix frame.
            return (attacker,
                    buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(attacker), "goal_kick"),
                    False)
        if r == "claim":
            return (1 - attacker,
                    buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(1 - attacker), "goal_kick_received"),
                    False)
        # cleared
        is_counter = self.rng.chance(0.15, "counter_from_corner_clear")
        return (1 - attacker,
                buildup_mod.start_zone_for_restart(
                    self.rng, self.sim.tactic(1 - attacker), "clearance"),
                is_counter)

    def _on_penalty(self, attacker):
        """Resolve a penalty.

        Returns ``(attacker, zone)``.
        """
        st = self.state
        v = maybe_var_check(st, "box_foul")
        if v and v["overturn"]:
            st.add_event("VAR_OVERTURN", team=1 - attacker,
                         note="penalty overturned (box foul)")
            return (attacker, pitch.zone(pitch.ROW_MID, 1))
        pen = sp.resolve_penalty(self.sim, attacker)
        if pen["result"] == "goal":
            self._last_pen_goal = True
            return self._on_goal_scored(attacker)
        return (1 - attacker,
                buildup_mod.start_zone_for_restart(
                    self.rng, self.sim.tactic(1 - attacker), "goal_kick"))

    def _on_free_kick(self, attacker, result):
        """Resolve a free kick.

        Returns ``(attacker, zone)``.

        Direct free kicks: a foul in the attacking third is a *shooting*
        opportunity, not just a crossing one — the wall, the dead ball
        and the taker's dead-ball quality make a 20-25m direct attempt a
        real shot.  ``resolve_free_kick`` decides mixed strategy from a
        shooter-vs-crosser read; here we pass the dangerous zone through
        so the direct branch can actually fire.
        """
        st = self.state
        # carry the foul's actual position so a free kick is a proper
        # set-piece threat instead of a generic midfield restart
        fk_zone = None
        for e in reversed(st.events.events()):
            if e.type == "FOUL" and e.zone is not None:
                fk_zone = e.zone
                break
        if fk_zone is None or pitch.row(fk_zone) < pitch.ROW_ATT:
            zone = pitch.free_kick_zone(pitch.ROW_MID, 1)
        else:
            zone = fk_zone
        # A free kick is a restart, exactly like the corner logged in
        # ``_on_corner``.  Without this event the set-piece phase had no
        # marker, so the shot it produced stayed inside the *previous*
        # possession's chain: ``explain`` attributed free-kick goals to a
        # long open-play move ("11-pass move ... [set piece, header]"),
        # and ``analytics.build_chains`` - which splits on FREE_KICK and
        # already has a ``set_piece`` branch for it - booked the xG as
        # open play, leaving "xG set pieces" at 0.00 for a side that had
        # scored from dead balls.
        st.add_event("FREE_KICK", team=attacker, zone=zone)
        fk = sp.resolve_free_kick(self.sim, attacker, zone,
                                  direct=pitch.row(zone) >= pitch.ROW_ATT)
        if fk["result"] == "chance":
            damp = self.sim.volume_damping(attacker)
            if damp > 0.0 and self.rng.chance(damp, "vol_damp_free_kick"):
                # Same favourite-shot-selectivity gate as open play; zero
                # at parity so no extra RNG is drawn there.
                return (1 - attacker,
                        buildup_mod.start_zone_for_restart(
                            self.rng, self.sim.tactic(1 - attacker), "goal_kick"))
            out = shootmod.resolve_shot(self.sim, attacker, fk["chance"])
            restart = out.get("restart", "goal_kick")
            if restart == "corner":
                return (attacker, pitch.corner_zone())
            if restart == "kickoff":
                return self._on_goal_scored(attacker)
            return (1 - attacker,
                    buildup_mod.start_zone_for_restart(
                        self.rng, self.sim.tactic(1 - attacker), "goal_kick"))
        return (1 - attacker,
                buildup_mod.start_zone_for_restart(
                    self.rng, self.sim.tactic(1 - attacker), "clearance"))

    # ------------------------------------------------------------------
    def _half_time(self) -> None:
        st = self.state
        st.add_event("HALF_TIME", note=f"{st.score[0]}-{st.score[1]}")
        st.clock.phase = "HT"
        halftime_substitutions(st)
        self._tactical_checkpoint(force=0.35)
        self._maybe_character(force=True)
        st.clock.phase = "2H"

    def _maybe_checkpoint(self, half_num: int) -> None:
        m = self.state.clock.minute
        if half_num == 1 and m >= 32.0 and self._force == 0.35:
            self._tactical_checkpoint(force=0.25)
        if half_num == 2 and m >= 60.0 and self._force == 0.35:
            self._tactical_checkpoint(force=0.5)
        if half_num == 2 and m >= 75.0 and self._force < 0.7:
            self._tactical_checkpoint(force=0.7)
        if half_num == 2 and m >= 82.0 and self._force < 0.8:
            self._tactical_checkpoint(force=0.8)
        if half_num == 2 and m >= 87.0 and self._force < 0.9:
            self._tactical_checkpoint(force=0.9)

    def _maybe_substitutions(self, half_num: int) -> None:
        """Second-half substitution checks at 60', 70', 80' for both teams.

        Rules (per team, per checkpoint):
        - trailing (score_diff < 0): 85% chance of 1-2 attacking subs
        - tied: 65% chance of 1-2 like-for-like fresh-legs subs by stamina/rating
        - leading (score_diff > 0) after 70': 75% chance of 1-2 defensive/midfield subs
        Respects 3 in-play windows and 5 total subs.
        """
        if half_num != 2:
            return
        m = self.state.clock.minute
        st = self.state
        for window, trigger in ((1, 60.0), (2, 70.0), (3, 80.0)):
            if m < trigger or window in self._sub_windows_done:
                continue
            self._sub_windows_done.add(window)
            if not st.match_over:
                self._window_subs(window)
            if all(w >= 3 for w in self._team_sub_windows):
                self._sub_windows_done.update({1, 2, 3})
            break

    def _window_subs(self, window: int) -> None:
        st = self.state
        for idx in range(2):
            team = st.team(idx)
            if self._team_sub_windows[idx] >= 3 or team.used_subs >= 5:
                continue
            diff = st.goal_differential(idx)
            minute = st.clock.minute
            make = False
            count = 1
            need_override = None
            like_for_like_fresh = False

            if diff < 0:
                if self.rng.chance(0.88, f"sub_trailing_{window}_{idx}"):
                    make = True
                    count = 2 if self.rng.chance(0.65, f"sub_trailing_n_{window}_{idx}") else 1
                    need_override = "attacking"
            elif diff == 0:
                # In tied modern games managers use fresh legs to chase a winner
                # or protect intensity. Check both teams independently at 60/70/80
                # (68-82 covered) and let dominant tied teams chase a breakthrough.
                flat = minute >= 65.0 and (st.xg[idx] < 0.25 or st.shots_on_target[idx] == 0)
                chasing = minute >= 68.0 and (
                    st.xg[idx] >= st.xg[1 - idx] + 0.10
                    or st.shots[idx] >= st.shots[1 - idx] + 2
                    or st.shots_on_target[idx] > st.shots_on_target[1 - idx]
                )
                tied_p = 0.90 if (flat or chasing) else 0.82
                if self.rng.chance(tied_p, f"sub_tied_{window}_{idx}"):
                    make = True
                    if (flat or chasing) and 65.0 <= minute <= 82.0:
                        count = 2
                    elif window == 1:
                        count = 2 if self.rng.chance(0.30, f"sub_tied_n_{window}_{idx}") else 1
                    else:
                        count = 2 if self.rng.chance(0.45, f"sub_tied_n_{window}_{idx}") else 1
                    if chasing:
                        need_override = "attacking"
                        like_for_like_fresh = False
                    else:
                        need_override = "replace"
                        like_for_like_fresh = True
            elif diff > 0 and minute >= 70.0:
                if self.rng.chance(0.75, f"sub_leading_{window}_{idx}"):
                    make = True
                    count = 2 if self.rng.chance(0.50, f"sub_leading_n_{window}_{idx}") else 1
                    need_override = "defensive"

            if not make:
                continue

            # Ensure there is a worthwhile change for the selected strategy.
            if not like_for_like_fresh and not sub_worthwhile(st, idx):
                # for tactical subs, still allow in clear trailing/leading cases with bench
                if not team.bench:
                    continue
                if diff == 0:
                    # Tied late-game freshness: if bench has a non-injured outfielder,
                    # allow the like-for-like fresh-legs path to attempt a swap.
                    has_bench = any(p.injury_status != "injured" and p.position != "GK" and p not in team.subbed_off for p in team.bench)
                    if minute >= 62.0 and has_bench:
                        like_for_like_fresh = True
                        need_override = "replace"
                    else:
                        continue

            minute_key = int(st.clock.minute)
            made_any = False
            for _ in range(count):
                if self._team_sub_windows[idx] >= 3 or st.team(idx).used_subs >= 5:
                    break
                used = st.team(idx).used_subs
                ok = perform_substitution(st, idx, need_override=need_override,
                                          like_for_like_fresh=like_for_like_fresh)
                if ok and st.team(idx).used_subs > used:
                    made_any = True
                    self._team_sub_window_minutes[idx].add(minute_key)
                    self._team_sub_windows[idx] = len(self._team_sub_window_minutes[idx])
                else:
                    break
            if not made_any:
                continue
        self.sim.regen_strengths()

    def _outfielders(self, idx: int) -> int:
        """Non-GK players actually on the pitch for team ``idx``.

        Red cards set ``on_pitch = False``; this is the headcount the
        reported shape has to fit (e.g. 7 outfielders after three sends
        off, so a nominal 5-4-1 renders as 5-1-1).
        """
        team = self.state.team(idx)
        if not team.starting_xi:
            return 10
        return len([p for p in team.on_pitch() if p.position != "GK"])

    def _log_tactical_change(self, idx: int, note: str) -> None:
        """Append a TACTICAL_CHANGE, collapsing same-minute duplicates.

        A periodic checkpoint and a goal reaction can both fire for the
        same team in the same minute; broadcast shows a single change.
        The later decision supersedes the earlier one, but a note that
        carries a reason (``conceded`` / ``chasing`` / ...) is preferred
        over a reason-less checkpoint note.
        """
        st = self.state
        minute = int(st.clock.minute)
        reasons = ("chasing", "conceded", "leading", "equalizing",
                   "red_card_or_injury")

        def has_reason(text: str) -> bool:
            return any(f"({r})" in text for r in reasons)

        for e in reversed(st.events.events()):
            if e.type == "TACTICAL_CHANGE" and e.team == idx:
                if int(e.minute) == minute:
                    if has_reason(note) or not has_reason(e.note):
                        e.note = note
                    return
                break
            if e.type in ("KICKOFF", "FULL_TIME"):
                break
        st.add_event("TACTICAL_CHANGE", team=idx, note=note)

    def _react_tactical(self, team_filter=None, reason: str = "") -> None:
        """Apply a tactical response to whichever teams need it.

        ``team_filter`` restricts the response to a single index
        (e.g. only the team that conceded).  ``reason`` is a debug
        string for the event log.  We only emit a TACTICAL_CHANGE
        event when the response actually differs from the current
        tactic by more than :data:`DIFF_NOISE_FLOOR` — that's the
        bug-fix for the symmetric 32' / 47' changes the old code
        emitted every checkpoint.

        Realism correction vs the previous cut:  the engine used
        to emit a TACTICAL_CHANGE event whenever
        :func:`MatchSim.apply_tactic` returned True, even if the
        underlying per-setting diffs were all below the noise
        floor (the only diff was the formation).  Real broadcast
        logs only show meaningful tactical changes.  We now add a
        final defensive check:  if the per-setting diffs are all
        below the noise floor (the formation change is logged by
        the gate), we *still* log the event because the formation
        itself is meaningful.  This defensive check is mostly
        for older running code that doesn't have the diff-gate.
        """
        st = self.state
        for idx in range(2):
            if team_filter is not None and idx != team_filter:
                continue
            mgr = st.team(idx).manager or default_manager()
            cur = self.sim.tactic(idx)
            new_tac = adj.tactical_response(st, idx, cur, mgr,
                                            force_level=0.5)
            if not self.sim.apply_tactic(idx, new_tac, log_event=False):
                continue
            # Defensive check:  compare against the tactic we had
            # *before* applying.  If the only diff is the formation
            # but the per-setting diffs are all below the noise
            # floor, the event is still logged (formation matters).
            # This is mostly for older running code that doesn't
            # have the diff-gate.
            if cur.formation() == new_tac.formation() and \
                    _max_setting_diff(cur, new_tac) < DIFF_NOISE_FLOOR:
                # neither formation nor settings changed; skip
                continue
            self._log_tactical_change(
                idx, f"{idx}: {new_tac.summary(self._outfielders(idx))} ({reason}) "
                     f"@ {int(st.clock.minute)}'")
        self.sim.regen_strengths()
    def _set_character(self, label, team_idx, reason="") -> None:
        st = self.state
        title = char_mod.character_title(
            label, st.team(team_idx).name if team_idx is not None else None)
        st.add_event(char_mod.EVENT_TYPE, team=team_idx, note=title,
                     data={"label": label, "reason": reason})
        self._char_last = label
        self._char_pending = None

    def _maybe_character(self, force: bool = False) -> None:
        st = self.state
        minute = st.clock.minute
        if not force and (self._char_last_eval is not None
                          and minute - self._char_last_eval < 4.0):
            return
        self._char_last_eval = minute
        label, team, reason = char_mod.evaluate_character(st)
        if label == self._char_last:
            self._char_pending = None
            return
        if force:
            self._set_character(label, team, reason)
            return
        if self._char_pending == (label, team):
            self._set_character(label, team, reason)
        else:
            self._char_pending = (label, team)

    def _tactical_checkpoint(self, force: float) -> None:
        """Periodic tactical review at fixed minute marks.

        Each team gets a separate ``tactical_response`` call, but the
        TACTICAL_CHANGE event is only emitted if the new tactic
        actually differs from the current one — that's what kills
        the symmetric 32' / 47' noise.
        """
        st = self.state
        self._force = force
        for idx in range(2):
            mgr = st.team(idx).manager or default_manager()
            # REALISM FIX: Not every manager reacts to every periodic checkpoint.
            # Use adaptability to decide if they actually implement the review.
            if not self.rng.chance(mgr.adaptability * 0.7 + 0.3, "checkpoint_react"):
                continue

            cur = self.sim.tactic(idx)
            new_tac = adj.tactical_response(st, idx, cur, mgr, force)
            if not self.sim.apply_tactic(idx, new_tac, log_event=False):
                continue
            # Defensive check:  only log if the formation changed
            # or the per-setting diffs cleared the noise floor
            # (compared against the pre-apply tactic).
            if cur.formation() == new_tac.formation() and \
                    _max_setting_diff(cur, new_tac) < DIFF_NOISE_FLOOR:
                continue
            self._log_tactical_change(
                idx, f"{idx}: {new_tac.summary(self._outfielders(idx))} "
                     f"@ {int(st.clock.minute)}'")
            if not self.sim.team(idx).manager or self.sim.team(idx).manager.sub_aggressiveness > 0.35:
                if self.rng.chance(0.45 * force, "ai_sub"):
                    if self._team_sub_windows[idx] < 3 and st.team(idx).used_subs < 5:
                        minute_key = int(st.clock.minute)
                        used = st.team(idx).used_subs
                        made = perform_substitution(st, idx)
                        if made and st.team(idx).used_subs > used and st.clock.phase not in ("HT", "ETHT"):
                            self._team_sub_window_minutes[idx].add(minute_key)
                            self._team_sub_windows[idx] = len(self._team_sub_window_minutes[idx])
        self.sim.regen_strengths()

    # ------------------------------------------------------------------
    def _maybe_extra_time(self) -> None:
        st = self.state
        if not st.context.is_knockout:
            return
        if st.score[0] != st.score[1]:
            st.winner = 0 if st.score[0] > st.score[1] else 1
            return
        rule = st.context.tournament_rule
        if rule != "extra_time" and rule != "penalties":
            st.winner = None
            return

        st.extra_time_played = True
        st.add_event("EXTRA_TIME_START", note="extra time begins")
        st.clock.phase = "ET1"
        st.clock.period_end = 105.0
        self._play_et_period(105.0, "ET1")
        st.clock.phase = "ET2"
        st.clock.period_end = 120.0
        self._play_et_period(120.0, "ET2")

        if st.score[0] != st.score[1]:
            st.winner = 0 if st.score[0] > st.score[1] else 1
            return
        if rule == "penalties":
            pens.shootout(st, home_first=True)
        else:
            st.winner = None

    def _play_et_period(self, end_min: float, phase: str) -> None:
        st = self.state
        st.clock.phase = phase
        st.clock.period_end = end_min
        stg_time.reset_triggers(st)
        attacker = self._kickoff_next
        zone = pitch.kickoff_zone()
        if phase == "ET2":
            attacker = 1 - attacker
        counter = False
        counter_quality = 0.0
        self._tactical_checkpoint(force=0.85)
        while st.clock.minute < end_min:
            st.add_event("POSSESSION_START", team=attacker, zone=zone,
                         data={"counter": bool(counter),
                               "counter_quality": counter_quality})
            _clock_before = st.clock.minute
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.credit_minutes(st.clock.minute - _clock_before)
            # possession-loop fatigue routing (same as in-play)
            holder = getattr(result, "holder", None)
            if holder is not None:
                self.sim.apply_fatigue(attacker, holder, "dribble")
                other_idx = 1 - attacker
                for p in st.team(other_idx).on_pitch():
                    self.sim.apply_fatigue(other_idx, p, "hold")
            counts = (len([p for p in st.team(0).on_pitch()]),
                      len([p for p in st.team(1).on_pitch()]))
            if counts != self._last_player_counts:
                for i in range(2):
                    if counts[i] != self._last_player_counts[i]:
                        self._react_tactical(team_filter=i, reason="red_card_or_injury")
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._maybe_character(force=True)
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)

    # ------------------------------------------------------------------
    def _credit_assists(self) -> None:
        """Populate the ``assists`` counter that ratings and MOTM read.

        ``score_goal`` stored the creator on the GOAL event's ``secondary``
        field, but nothing ever moved it into the player's counters, so every
        assist weighting in :mod:`football_sim.statistics.ratings` (and the
        MOTM tie-break) was dead code.  Rebuild it from the same chain the
        report prints as "set up by X": the last pass by the scoring side
        since the restart.  Disallowed goals and own goals never produce an
        assist, and a scorer cannot assist himself.
        """
        st = self.state
        restarts = ("KICKOFF", "POSSESSION_START", "CORNER", "FREE_KICK",
                    "PENALTY_AWARD", "THROW_IN", "GOAL_KICK")
        evs = st.events.events()
        disallowed: set = set()
        pending: List[int] = []
        for i, e in enumerate(evs):
            if e.type in ("GOAL", "PENALTY_GOAL"):
                pending.append(i)
            elif e.type == "VAR_OVERTURN" and "disallowed" in (e.note or ""):
                if pending:
                    disallowed.add(pending.pop())

        last_pass = None
        for i, e in enumerate(evs):
            if e.type in restarts:
                last_pass = None
            elif e.type in ("PASS", "THROUGH_BALL", "CROSS"):
                last_pass = e
            elif e.type in ("GOAL", "PENALTY_GOAL"):
                assist = None
                if (i not in disallowed and e.type == "GOAL"
                        and "own_goal" not in (e.note or "")
                        and last_pass is not None
                        and last_pass.player
                        and last_pass.player != e.player
                        and last_pass.team == e.team
                        and e.team in (0, 1)):
                    assist = last_pass.player
                if assist:
                    for p in st.team(e.team).squad:
                        if p.name == assist:
                            p.count("assists", 1)
                            break
                last_pass = None

    def _finalize(self) -> None:
        st = self.state
        from football_sim.statistics.match_stats import xg_from_events
        calc = xg_from_events(st)
        if abs(calc[0] - st.xg[0]) > 0.02 or abs(calc[1] - st.xg[1]) > 0.02:
            st.xg = calc
        self._credit_assists()

        for idx in range(2):
            res = 1 if st.score[idx] > st.score[1 - idx] else (-1 if st.score[idx] < st.score[1 - idx] else 0)
            margin = abs(st.score[0] - st.score[1])
            for p in st.team(idx).squad:
                from football_sim.statistics.ratings import final_rating
                p.counters["rating"] = final_rating(p, res, margin)
                p.form = max(0.0, min(100.0, p.form +
                                      (10.0 if res == 1 else (-5.0 if res == -1 else 2.0))))
            st.team(idx).morale = max(0.0, min(100.0, st.team(idx).morale +
                                               (8 if res == 1 else (-5 if res == -1 else 1))))
            if len(st.team(idx).form_last5) >= 5:
                st.team(idx).form_last5.pop(0)
            st.team(idx).form_last5.append(res)


def build_weather_mods(weather: Weather) -> dict:
    from football_sim.match.weather import build_modifiers
    return build_modifiers(weather)


def default_manager():
    from football_sim.world.manager import Manager
    return Manager(name="AI Coach")
