"""Clickable GUI for the match simulator (tkinter).

A window with team dropdowns, a Simulate button, live event stepping,
and a clickable list of report sections (goals, tactics, stats, ...).
Runs standalone:  ``python -m football_sim.ui.gui``
"""

from __future__ import annotations

import os
import random
import tkinter as tk
from tkinter import ttk, scrolledtext
from typing import List, Optional, Tuple

from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext
from football_sim.commentary.generator import full_time_report, live_commentary
from football_sim.debug.explain import explain
from football_sim.ui.report_menu import split_report


def discover_rosters() -> dict:
    """Merge the bundled top-squad rosters with any roster_*.py file."""
    from football_sim.world.squads import load_rosters_file, load_rosters_folder
    from football_sim.ui.main import BUNDLED_ROSTER_FILES, _has_roster_files

    path = ""
    pkg = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(pkg, "..", "..", "rosters"),
              os.path.join(pkg, "..", "..")):
        if os.path.isdir(d) and _has_roster_files(d):
            path = os.path.abspath(d)
            break
    if not path:
        for f in (os.path.join(pkg, "..", "..", "roster_england_national.py"),
                  BUNDLED_ROSTER_FILES[0]):
            if os.path.exists(f):
                path = os.path.abspath(f)
                break
    if not path:
        return {}

    if os.path.isdir(path):
        rosters = load_rosters_folder(path)
    else:
        rosters = load_rosters_file(path)
    if not rosters:
        return {}

    bundled = BUNDLED_ROSTER_FILES[0]
    if os.path.abspath(bundled) != os.path.abspath(path):
        extra = load_rosters_file(bundled)
        if extra:
            from football_sim.ui.main import merge_roster_sources
            merge_roster_sources(rosters, extra)
    from football_sim.ui.main import upgrade_national_teams
    upgrade_national_teams(rosters)
    return rosters


class TeamSearch(ttk.Frame):
    """Type-to-search team picker.  The dropdown only lists matches."""

    def __init__(self, master, teams, label: str) -> None:
        super().__init__(master)
        self._names = sorted(t.name for t in teams)
        self.var = tk.StringVar()
        ttk.Label(self, text=label).pack(anchor=tk.W)
        self.box = ttk.Combobox(self, textvariable=self.var, width=30)
        self.box.pack(fill=tk.X)
        self.box.bind("<KeyRelease>", self._refresh)
        self.box.bind("<Return>", self._confirm)
        self.box["values"] = self._matches("")

    def _matches(self, text: str) -> List[str]:
        t = text.strip().lower()
        if not t:
            return ["Random"]
        return ["Random"] + [n for n in self._names if t in n.lower()][:250]

    def _refresh(self, event=None) -> None:
        self.box["values"] = self._matches(self.var.get())

    def _confirm(self, event=None) -> str:
        vals = self._matches(self.var.get())
        pick = next((v for v in vals if v != "Random"), None)
        if pick:
            self.var.set(pick)
        return "break"


class MatchGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Football Sim")
        self.geometry("980x600")
        self.option_add("*Font", ("Consolas", 10))

        self._build_world()

        self.state = None
        self.line = 0
        self.sections: List[Tuple[str, List[str]]] = []
        self.score_header = ""

        self._build_ui()

    def _build_world(self) -> None:
        rosters = discover_rosters()
        if rosters:
            from football_sim.world.squads import rosters_to_teams
            self.teams = list(rosters_to_teams(rosters).values())
            if not self.teams:
                self.teams = [self._synthetic(n) for n in ("Home", "Away")]
        else:
            self.teams = [self._synthetic(n) for n in ("Home", "Away")]

    @staticmethod
    def _synthetic(name: str):
        from football_sim.world.squads import make_team
        return make_team(name, seed=99)

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=6)
        top.pack(side=tk.TOP, fill=tk.X)

        names = sorted(t.name for t in self.teams)
        self.home_picker = TeamSearch(top, self.teams, "Home")
        self.home_picker.pack(side=tk.LEFT, padx=4)
        self.away_picker = TeamSearch(top, self.teams, "Away")
        self.away_picker.pack(side=tk.LEFT, padx=4)

        ttk.Label(top, text="Seed").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar(value="0")
        ttk.Entry(top, textvariable=self.seed_var, width=8).pack(side=tk.LEFT, padx=4)

        ttk.Button(top, text="Simulate", command=self.simulate).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="Next Event", command=self.next_event).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Final", command=self.final).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Full Report", command=self.full_report).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Quit", command=self.destroy).pack(side=tk.LEFT, padx=6)

        mid = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=4)

        self.section_list = tk.Listbox(mid, width=30, activestyle="none")
        self.section_list.bind("<<ListboxSelect>>", self._on_select)
        mid.add(self.section_list)

        self.text = scrolledtext.ScrolledText(mid, wrap=tk.WORD, state=tk.DISABLED,
                                              font=("Consolas", 10))
        mid.add(self.text, weight=1)

        self.status = ttk.Label(self, anchor=tk.W, relief=tk.SUNKEN, padding=4)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _team(self, var: tk.StringVar):
        name = var.get().strip()
        if not name or name.lower() in ("", "random"):
            return random.choice(self.teams)
        for t in self.teams:
            if t.name == name:
                return t
        hits = [t for t in self.teams if name.lower() in t.name.lower()]
        return hits[0] if hits else random.choice(self.teams)

    def _set_text(self, content: str) -> None:
        self.text.config(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, content)
        self.text.config(state=tk.DISABLED)

    def simulate(self) -> None:
        home, away = self._team(self.home_picker.var), self._team(self.away_picker.var)
        raw = self.seed_var.get().strip()
        seed = random.randrange(2 ** 31) if raw in ("", "0") else int(raw)
        m = Match(home, away, context=MatchContext(competition="Friendly"),
                  seed=seed)
        m.simulate(finalize=False)
        self.state = m.state
        self.line = 0

        report = explain(self.state)
        preamble, self.sections = split_report(report)
        self.score_header = preamble[0] if preamble else report.splitlines()[0]

        self.section_list.delete(0, tk.END)
        for title, _ in self.sections:
            self.section_list.insert(tk.END, title)
        self.section_list.selection_set(0)
        self.status.config(text=f"{home.name} vs {away.name}  seed {seed}  "
                                f"|  {self.score_header}  |  click a section to read it")
        self._render_section(0)

    def _on_select(self, _event=None) -> None:
        sel = self.section_list.curselection()
        if sel:
            self._render_section(sel[0])

    def _render_section(self, idx: int) -> None:
        if not (0 <= idx < len(self.sections)):
            return
        title, body = self.sections[idx]
        self._set_text(f"--- {title} ---\n\n" + "\n".join(body))

    def next_event(self) -> None:
        if self.state is None:
            return
        feed, self.line = live_commentary(self.state, self.line)
        if not feed:
            self._set_text("(full time - click Final for the report, or a section)")
            self.status.config(text=self.score_header)
            return
        self._set_text("\n".join(feed[:6]))

    def final(self) -> None:
        if self.state is not None:
            self._set_text(full_time_report(self.state))

    def full_report(self) -> None:
        if self.state is not None:
            self._set_text(explain(self.state))


def main() -> None:
    app = MatchGUI()
    app.mainloop()


if __name__ == "__main__":
    main()