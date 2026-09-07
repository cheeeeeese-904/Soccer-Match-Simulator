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
from football_sim.match.substitutions import perform_substitution, halftime_substitutions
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

REFEREE_NAMES = (
    "Pierluigi Collina Mehmed", "Howard Webb", "Pierluigi Pairetto",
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
        m = self.state.team(idx).morale
        return (m - 50) / 100.0 * 0.02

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
                cand = [p for p in pitch_players if p.current_role in ("W", "FB", "AM")]
            else:
                cand = [p for p in pitch_players if p.current_role in ("ST", "AM", "CM", "W")]
        if not cand:
            cand = pitch_players
        if not cand:
            cand = [p for p in team.squad if p.on_pitch]
        # prefer a player with the ball-playing qualities of the zone
        def score(p):
            if r == pitch.ROW_ATT:
                return p.attr("positioning") + p.attr("ball_control") * 0.7
            if r == pitch.ROW_MID:
                return p.attr("passing") + p.attr("ball_control")
            return p.attr("composure") + p.attr("ball_control") * 0.5
        best = []
        probs = [max(0.1, score(p)) for p in cand]
        return self.rng.choices(cand, weights=probs, k=1)[0]

    def nearest_defender(self, idx: int, zone: int):
        return defmod.nearest_defender(self.team(idx), zone)

    def defenders_close(self, idx: int, zone: int) -> list:
        team = self.team(idx)
        pitch_players = [p for p in team.on_pitch() if p.position != "GK"]
        n = 2 if pitch.is_attacking_third(zone) else (1 if pitch.row(zone) == pitch.ROW_MID else 0)
        if not pitch_players:
            return []
        return self.rng.sample(pitch_players, min(n, len(pitch_players)))

    def block_prob(self, idx: int, zone: int) -> float:
        defs = self.defenders_close(idx, zone)
        p = defmod.shot_block_probability(defs, zone)
        return p * (0.78 + self.momentum_bonus(1 - idx) * 0.30)

    def pressure_on(self, attacker_idx: int, zone: int) -> float:
        defending = 1 - attacker_idx
        p = pressing_mod.effective_press(self, defending, zone)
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

    # ------------------------------------------------------------------
    @staticmethod
    def _derive_seed(home, away, context) -> int:
        raw = f"{home.name}|{away.name}|{context.competition}|{home.team_id}|{away.team_id}"
        return int(hashlib.sha1(raw.encode()).hexdigest()[:8], 16)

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

            st.add_event("POSSESSION_START", team=attacker, zone=zone,
                         data={"counter": bool(counter),
                               "counter_quality": counter_quality})
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.clock.advance(result.duration)
            # possession just resolved: charge the holder for the
            # actions that typically took place (sprint/dribble/tackle),
            # and a light hold cost for the non-active side.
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
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._react_tactical(reason="red_card_or_injury")
                self._maybe_character(force=True)

            # update momentum drift
            dr = self.rng.gauss(0.0, 0.02)
            st.momentum = [max(0.0, min(1.0, m + dr) for m in st.momentum)]

            term = result.terminal
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)

        # ---- stoppage time ----
        period_label = "1H" if half_num == 1 else "2H"
        added = stg_time.compute_stoppage(st, self.rng)
        st.clock.period_end = end_min + added
        st.clock.phase = period_label + "+" if added > 0 else period_label
        while st.clock.minute < end_min + added:
            st.add_event("POSSESSION_START", team=attacker, zone=zone,
                         data={"counter": bool(counter),
                               "counter_quality": counter_quality})
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.clock.advance(result.duration)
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
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._react_tactical(reason="red_card_or_injury")
                self._maybe_character(force=True)
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)
        st.clock.minute = min(st.clock.minute, end_min + added)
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
            is_counter = self.rng.chance(0.22, "counter_from_clearance")
            quality = (self.sim.counter_quality(nxt, attacker, zone)
                       if is_counter else 0.0)
            return (nxt, zone, is_counter, quality)
        if term == "offside":
            self.state.offsides[attacker] += 1
            self.state.add_event("OFFSIDE", team=attacker,
                                 note="caught offside")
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
        if result.events:
            pass
        recovered_in_att = rng.chance(0.5, "turnover_where")
        p_counter = trans.counter_probability(
            st, st.team(recovering), st.team(attacker),
            z if not recovered_in_att else 2 * 3 + 1,
        )
        if rng.chance(p_counter, "counter_launch"):
            start = trans.transition_start_zone(z, recovered_in_att)
            quality = trans.counter_quality(
                st, st.team(recovering), st.team(attacker), start)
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
                st.score[attacker] -= 1
                st.add_event("VAR_OVERTURN", team=attacker,
                             note=f"goal disallowed ({situation})")
                return (1 - attacker,
                        buildup_mod.start_zone_for_restart(
                            self.rng, self.sim.tactic(1 - attacker), "goal_kick"))
        self._last_pen_goal = False
        conceding = 1 - attacker
        leading = attacker
        if conceding is not None:
            self._react_tactical(team_filter=conceding, reason="conceded")
        if leading is not None and leading != conceding:
            self._react_tactical(team_filter=leading, reason="leading")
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
        """
        st = self.state
        zone = pitch.zone(pitch.ROW_MID, 1)
        fk = sp.resolve_free_kick(self.sim, attacker, zone, direct=False)
        if fk["result"] == "chance":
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
            new_tac = adj.tactical_response(st, idx, self.sim.tactic(idx), mgr,
                                            force_level=0.5)
            if not self.sim.apply_tactic(idx, new_tac, log_event=False):
                continue
            # Defensive check:  if the only diff is the formation
            # but the per-setting diffs are all below the noise
            # floor, the event is still logged (formation matters).
            # This is mostly for older running code that doesn't
            # have the diff-gate.
            cur = self.sim.tactic(idx)
            if cur.formation() == new_tac.formation() and \
                    _max_setting_diff(cur, new_tac) < DIFF_NOISE_FLOOR:
                # neither formation nor settings changed; skip
                continue
            st.add_event("TACTICAL_CHANGE", team=idx,
                         note=f"{idx}: {new_tac.summary()} ({reason})")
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
            new_tac = adj.tactical_response(st, idx, self.sim.tactic(idx), mgr, force)
            if not self.sim.apply_tactic(idx, new_tac, log_event=False):
                continue
            # Defensive check:  only log if the formation changed
            # or the per-setting diffs cleared the noise floor.
            cur = self.sim.tactic(idx)
            if cur.formation() == new_tac.formation() and \
                    _max_setting_diff(cur, new_tac) < DIFF_NOISE_FLOOR:
                continue
            st.add_event("TACTICAL_CHANGE", team=idx,
                         note=f"{idx}: {new_tac.summary()}")
            if not self.sim.team(idx).manager or self.sim.team(idx).manager.sub_aggressiveness > 0.35:
                if self.rng.chance(0.45 * force, "ai_sub"):
                    perform_substitution(st, idx)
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
            result = poss.simulate_possession(self.sim, attacker, zone, counter)
            st.clock.advance(result.duration)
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
                self._last_player_counts = counts
                self.sim.regen_strengths()
                self._react_tactical(reason="red_card_or_injury")
            attacker, zone, counter, counter_quality = self._restart_from(
                result, attacker)
        st.clock.minute = min(st.clock.minute, end_min)

    # ------------------------------------------------------------------
    def _finalize(self) -> None:
        st = self.state
        from football_sim.statistics.match_stats import xg_from_events
        calc = xg_from_events(st)
        if abs(calc[0] - st.xg[0]) > 0.02 or abs(calc[1] - st.xg[1]) > 0.02:
            st.xg = calc

        for idx in range(2):
            res = 1 if st.score[idx] > st.score[1 - idx] else (-1 if st.score[idx] < st.score[1 - idx] else 0)
            for p in st.team(idx).squad:
                from football_sim.statistics.ratings import final_rating
                p.counters["rating"] = final_rating(p, res)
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
