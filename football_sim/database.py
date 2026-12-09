"""SQLite persistence for matches, seasons and the world (blueprint §59).

Stores raw events plus derived aggregate rows so any feature can be rebuilt
or queried from disk.  Schema is intentionally small; everything else on top
stays in Python.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id TEXT PRIMARY KEY,
    competition TEXT, season INTEGER, stage TEXT, matchday INTEGER,
    home TEXT, away TEXT, home_id TEXT, away_id TEXT,
    score_home INTEGER, score_away INTEGER,
    xg_home REAL, xg_away REAL,
    poss_home REAL, poss_away REAL,
    shots_home INTEGER, shots_away INTEGER,
    sot_home INTEGER, sot_away INTEGER,
    corners_home INTEGER, corners_away INTEGER,
    fouls_home INTEGER, fouls_away INTEGER,
    yellows_home INTEGER, yellows_away INTEGER,
    reds_home INTEGER, reds_away INTEGER,
    offsides_home INTEGER, offsides_away INTEGER,
    seed INTEGER, events_json TEXT
);

CREATE TABLE IF NOT EXISTS teams (
    team_id TEXT PRIMARY KEY,
    name TEXT, json TEXT
);

CREATE TABLE IF NOT EXISTS seasons (
    season INTEGER, competition TEXT,
    champion TEXT, top_scorer TEXT, top_goals INTEGER,
    matches INTEGER, goals INTEGER,
    PRIMARY KEY (season, competition)
);
"""


class Database:
    def __init__(self, path: str = "football_sim.db"):
        self.path = path
        if path != ":memory:" and self.path and not os.path.isabs(path):
            pass
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    def save_match(self, match, competition: str, season: int, stage: str,
                   matchday: int = 0) -> str:
        """Persist a simulated match + its full event log."""
        from football_sim.core.match_state import MatchState
        st = match if isinstance(match, MatchState) else match.state
        mid = f"{competition}|{season}|{stage}|{matchday}|{st.home_team.team_id}|{st.away_team.team_id}"
        events = [{"type": e.type, "minute": e.minute, "team": e.team,
                   "player": e.player, "secondary": e.secondary,
                   "data": e.data, "zone": e.zone, "note": e.note}
                  for e in st.events.events()]
        self.conn.execute(
            """INSERT OR REPLACE INTO matches
               (id, competition, season, stage, matchday,
                home, away, home_id, away_id,
                score_home, score_away, xg_home, xg_away,
                poss_home, poss_away, shots_home, shots_away,
                sot_home, sot_away, corners_home, corners_away,
                fouls_home, fouls_away, yellows_home, yellows_away,
                reds_home, reds_away, offsides_home, offsides_away,
                seed, events_json)
               VALUES (?,?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?)""",
            (mid, competition, season, stage, matchday,
             st.home_team.name, st.away_team.name,
             st.home_team.team_id, st.away_team.team_id,
             st.score[0], st.score[1], st.xg[0], st.xg[1],
             st.possession_percentage()[0], st.possession_percentage()[1],
             st.shots[0], st.shots[1],
             st.shots_on_target[0], st.shots_on_target[1],
             st.corners[0], st.corners[1],
             st.fouls[0], st.fouls[1],
             st.yellows[0], st.yellows[1],
             st.reds[0], st.reds[1],
             st.offsides[0], st.offsides[1],
             st.seed, json.dumps(events)))
        self.conn.commit()
        return mid

    def save_team(self, team) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO teams (team_id, name, json) VALUES (?,?,?)",
            (team.team_id, team.name, json.dumps(team.to_dict())))
        self.conn.commit()

    # ------------------------------------------------------------------
    def record_season(self, season: int, competition: str, champion: str,
                      top_scorer: str, top_goals: int, matches: int,
                      goals: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO seasons
               (season, competition, champion, top_scorer, top_goals, matches, goals)
               VALUES (?,?,?,?,?,?,?)""",
            (season, competition, champion, top_scorer, top_goals, matches, goals))
        self.conn.commit()

    # ------------------------------------------------------------------
    def matches_for(self, competition: str, season: int) -> List[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM matches WHERE competition=? AND season=? ORDER BY matchday",
            (competition, season))
        return list(cur.fetchall())

    def match_events(self, match_id: str) -> List[dict]:
        row = self.conn.execute("SELECT events_json FROM matches WHERE id=?",
                                (match_id,)).fetchone()
        if row is None:
            return []
        return json.loads(row["events_json"])

    def teams(self) -> List[sqlite3.Row]:
        return list(self.conn.execute("SELECT team_id, name FROM teams ORDER BY name"))

    def summaries(self) -> List[sqlite3.Row]:
        return list(self.conn.execute(
            "SELECT season, competition, champion, top_scorer, top_goals, "
            "matches, goals FROM seasons ORDER BY season, competition"))