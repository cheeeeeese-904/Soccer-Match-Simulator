"""Team model (sections 3 & 4 of the blueprint).

A team has an identity — squad, formation, tactical style, manager,
reputation — and its *strength* is decomposed into attack / midfield /
defense / goalkeeper / pressing / transition / possession / set-piece
components rather than one arbitrary overall number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from football_sim.players.player import Player
from football_sim.teams.tactics import Tactic, STYLE_PRESETS
from football_sim.teams.formation import slots as formation_slots
from football_sim.teams.formation import compatibility, count as form_count
from football_sim.world.manager import Manager, STYLES as MANAGER_STYLES


@dataclass
class Team:
    name: str
    country: str = "International"
    short_name: str = ""
    reputation: float = 0.6             # 0..1 club standing
    squad: List[Player] = field(default_factory=list)
    tactic: Tactic = field(default_factory=Tactic)
    style: str = "balanced"
    manager: Optional[Manager] = None
    stadium_name: str = ""
    home_strength: float = 0.55         # 0..1 crowd/support boost
    team_id: str = ""

    # ---- season/match state ----
    morale: float = 50.0
    # Most recent results as +1 (win), 0 (draw), -1 (loss), oldest first.
    # Read verbatim by confidence(): a signed run, not a W/D/L summary.
    form_last5: List[int] = field(default_factory=list)
    money: float = 0.0
    season_goals_for: int = 0
    season_goals_against: int = 0

    # ---- current match line-up ----
    starting_xi: List[Player] = field(default_factory=list)
    bench: List[Player] = field(default_factory=list)
    used_subs: int = 0
    formation: Dict[str, int] = field(default_factory=dict)
    subbed_off: List[Player] = field(default_factory=list)  # cannot re-enter

    # ---- fixture congestion / rotation (feature 8) ----
    # A competition can plan its own XI (see teams.rotation) and lock it in;
    # until then reset_match_state() rebuilds the strongest available side.
    lineup_locked: bool = False
    _locked_roles: Dict[int, str] = field(default_factory=dict)
    # Calendar bookkeeping.  ``days_since_last_match`` is None while the team
    # has no fixture history, which is the neutral, fully-rested baseline.
    days_since_last_match: Optional[int] = None
    fixture_days: List[int] = field(default_factory=list)
    recent_minutes: List[Dict[int, float]] = field(default_factory=list)

    # ------------------------------------------------------------------
    def __post_init__(self):
        if not self.short_name:
            self.short_name = self.name[:3].upper()
        if not self.team_id:
            self.team_id = self.name.replace(" ", "_")
        if not self.formation:
            self.formation = self.tactic.formation()

    # ------------------------------------------------------------------
    def set_tactic(self, tactic: Tactic) -> None:
        self.tactic = tactic
        self.style = tactic.settings.get("style", self.style)
        self.formation = tactic.formation()

    def tactical_intensity(self) -> float:
        """0..1 score of how physically demanding the team's shape is.

        Single canonical helper — every other module (engine,
        substitutions, injuries, transitions) goes through here rather
        than recomputing the value or reading from a cached state
        field.  Backed by :func:`football_sim.tactics.pressing.
        tactical_intensity`.
        """
        from football_sim.tactics.pressing import tactical_intensity as _ti
        return _ti(self)

    def high_line_exposure(self) -> float:
        """0..1 score of how much space is behind this team's back line.

        Counter / transition code uses this to decide whether a
        turnover against us becomes a clean run on goal.  Same
        canonical-helper pattern as :meth:`tactical_intensity`.
        """
        from football_sim.tactics.pressing import high_line_exposure as _hle
        return _hle(self)

    def pick_xi(self) -> None:
        """Select the best XI and bench from the squad for the current
        formation, respecting role compatibility."""
        x = form_count(self.formation)
        if x != 11:
            raise ValueError(f"Formation does not sum to 11: {x}")
        xis = []
        bench = []
        taken = set()
        for role, idx in formation_slots(self.formation):
            best = None
            best_score = -1.0
            for i, p in enumerate(self.squad):
                if i in taken or p.injury_status == "injured":
                    continue
                score = compatibility(p.position, role) * (p.ability() / 100.0)
                if score > best_score:
                    best_score = score
                    best = i
            if best is not None:
                taken.add(best)
                p = self.squad[best]
                p.current_role = role
                xis.append(p)
            else:
                # should not happen with a legal squad/gk present
                raise ValueError(f"No player available for role {role}")
        for i, p in enumerate(self.squad):
            if i not in taken and p.injury_status != "injured":
                p.on_pitch = False
                bench.append(p)
        self.starting_xi = xis
        self.bench = bench
        # everyone else (injured, not selected) is definitely off the pitch
        for p in self.squad:
            if p not in self.starting_xi:
                p.on_pitch = False

    def reset_match_state(self) -> None:
        """Reset per-player match state and rebuild XI for a fresh match."""
        if not self.formation:
            self.formation = self.tactic.formation()
        for p in self.squad:
            p.reset_match_state()
        if self.lineup_locked and self.starting_xi:
            self._restore_locked_lineup()
        else:
            self.pick_xi()
        self._apply_congestion()
        self.used_subs = 0
        self.subbed_off = []

    # ------------------------------------------------------------------
    #  Lineup locking (feature 8)
    # ------------------------------------------------------------------
    def lock_lineup(self) -> None:
        """Freeze the current XI so a competition's rotation survives kick-off.

        ``reset_match_state()`` normally rebuilds the strongest XI from the
        squad.  A league that has already decided who plays (rotation, youth
        debuts, a rested veteran) locks the side in here instead, and the
        per-player reset above is rolled back onto that choice.
        """
        self._locked_roles = {id(p): p.current_role for p in self.starting_xi}
        self.lineup_locked = True

    def unlock_lineup(self) -> None:
        """Release the lock so the next match picks its own XI again."""
        self.lineup_locked = False
        self._locked_roles = {}

    def _restore_locked_lineup(self) -> None:
        """Re-apply the locked XI after the per-player match reset.

        ``Player.reset_match_state()`` sets every squad member back
        ``on_pitch`` and rewinds ``current_role`` to his listed position, so
        both have to be restored from the snapshot taken at lock time.
        """
        xi = {id(p) for p in self.starting_xi}
        for p in self.squad:
            p.on_pitch = id(p) in xi
            role = self._locked_roles.get(id(p))
            if role:
                p.current_role = role

    # ------------------------------------------------------------------
    #  Fixture congestion (feature 8)
    # ------------------------------------------------------------------
    def _apply_congestion(self) -> None:
        """Carry-over fatigue / sharpness loss from a compressed fixture list."""
        from football_sim.players import fatigue as F
        carry = F.congestion_fatigue(self.days_since_last_match)
        ceiling = F.congestion_sharpness(self.days_since_last_match)
        if carry <= 0.0 and ceiling >= 100.0:
            return
        for p in self.on_pitch():
            if carry > 0.0:
                p.fatigue = max(p.fatigue, carry)
            if ceiling < 100.0:
                p.sharpness = min(p.sharpness, ceiling)

    def record_fixture(self, day: int) -> None:
        """Log a played fixture: calendar position and minute load."""
        self.fixture_days.append(day)
        del self.fixture_days[:-10]
        self.recent_minutes.append({id(p): p.minutes_played for p in self.squad})
        del self.recent_minutes[:-3]

    def begin_season(self) -> None:
        """Drop calendar history at a season boundary.

        The fixture bookkeeping (``fixture_days``, ``days_since_last_match``,
        ``recent_minutes``) is *per season*: without this, the first match of
        a new season computes its turnaround against the final matchday of the
        one that just ended and is treated as a phantom 0-day congestion (a
        whole off-season compressed into nothing).  ``form_last5`` is left in
        place so confidence still reflects recent results.
        """
        self.fixture_days = []
        self.days_since_last_match = None
        self.recent_minutes = []

    def note_fixture_day(self, day: int) -> None:
        """Set the upcoming turnaround *before* kick-off.

        The congestion penalty is applied by ``reset_match_state``, so the
        rest a team is about to get has to be known while the fixture is
        being set up — not after it has been played.
        """
        if self.fixture_days:
            self.days_since_last_match = max(0, day - self.fixture_days[-1])

    def fixtures_within(self, days: int) -> int:
        """How many fixtures the team has played in the last ``days`` days."""
        if not self.fixture_days:
            return 0
        latest = self.fixture_days[-1]
        return sum(1 for d in self.fixture_days if 0 <= latest - d < days)

    def minutes_last_matches(self, n: int) -> Dict[int, float]:
        """Total minutes per player over the last ``n`` fixtures (by id)."""
        totals: Dict[int, float] = {}
        for rec in self.recent_minutes[-max(1, n):]:
            for pid, minutes in rec.items():
                totals[pid] = totals.get(pid, 0.0) + minutes
        return totals

    # ------------------------------------------------------------------
    def confidence(self) -> float:
        """-1..+1 team confidence from recent results.

        Recency-weighted, so a run matters more than an isolated result, and
        a winning streak counts for more than the same points spread thinly.
        Returns exactly 0.0 when there is no form history, which keeps
        one-off matches (tests, friendlies) on the neutral baseline.
        """
        form = self.form_last5
        if not form:
            return 0.0
        weight_total = 0.0
        score = 0.0
        for age, result in enumerate(reversed(form)):
            weight = 1.0 / (1.0 + age)
            score += weight * float(result)
            weight_total += weight
        if weight_total <= 0.0:
            return 0.0
        return max(-1.0, min(1.0, score / weight_total))

    def on_pitch(self) -> List[Player]:
        return [p for p in self.squad if p.on_pitch] if self.starting_xi else self.starting_xi

    def goalkeeper(self) -> Optional[Player]:
        for p in self.on_pitch():
            if p.current_role == "GK":
                return p
        for p in self.starting_xi:
            if p.current_role == "GK":
                return p
        return None

    def resting_players(self) -> List[Player]:
        return [p for p in self.squad if not p.on_pitch]

    def set_formation(self, formation_name: str) -> None:
        """Change formation (re-role the on-pitch XI as best as possible)."""
        from football_sim.teams.formation import FORMATIONS
        self.formation = FORMATIONS[formation_name]
        self.tactic.set_formation(formation_name)
        self.reassign_roles()

    def reassign_roles(self) -> None:
        """Assign on-pitch players to the current formation's roles."""
        on_pitch = self.on_pitch()
        if not on_pitch:
            return
        used = set()
        players = list(on_pitch)
        for role, idx in formation_slots(self.formation):
            best = None
            best_score = -1.0
            for i, p in enumerate(players):
                if i in used:
                    continue
                score = compatibility(p.position, role)
                if score > best_score:
                    best_score = score
                    best = i
            if best is not None:
                used.add(best)
                players[best].current_role = role

    # ------------------------------------------------------------------
    def mean_ability(self) -> float:
        if not self.squad:
            return 0.0
        return sum(p.ability() for p in self.squad) / len(self.squad)

    def strongest_xi_ability(self) -> float:
        if not self.starting_xi:
            self.pick_xi()
        return sum(p.ability() for p in self.starting_xi) / len(self.starting_xi)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "id": self.team_id, "name": self.name, "country": self.country,
            "short_name": self.short_name, "reputation": self.reputation,
            "style": self.style, "formation": dict(self.formation),
            "tactic": dict(self.tactic.settings),
            "manager": self.manager.to_dict() if self.manager else None,
            "stadium_name": self.stadium_name, "home_strength": self.home_strength,
            "morale": self.morale, "players": [p.to_dict() for p in self.squad],
            "money": self.money,
        }

    @staticmethod
    def from_dict(d: dict) -> "Team":
        from football_sim.players.player import Player
        squad = [Player.from_dict(pd) for pd in d.get("players", [])]
        mgr = Manager.from_dict(d["manager"]) if d.get("manager") else None
        t = Tactic(settings=dict(d.get("tactic", {})))
        team = Team(
            name=d["name"], country=d.get("country", "International"),
            short_name=d.get("short_name", ""), reputation=d.get("reputation", 0.6),
            squad=squad, tactic=t, style=d.get("style", "balanced"),
            manager=mgr, stadium_name=d.get("stadium_name", ""),
            home_strength=d.get("home_strength", 0.55),
            team_id=d.get("id", ""), morale=d.get("morale", 50.0),
            money=d.get("money", 0.0),
        )
        team.formation = dict(d.get("formation", {})) or team.tactic.formation()
        return team
