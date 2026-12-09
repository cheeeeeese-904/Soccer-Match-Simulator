"""Interactive menu over a match report.

Takes the flat ``explain()`` text and lets the user browse its sections
one at a time (Analyst summary, Goals, Tactics, Character, Stats, ...)
instead of reading a single wall of text.  Keyed by numbers, like the
rest of the dependency-free terminal app.
"""

from __future__ import annotations

from typing import List, Optional, Tuple


def split_report(text: str) -> Tuple[List[str], List[Tuple[str, List[str]]]]:
    """Split an explain() dump into (preamble, [(section title, lines)]).

    ``--- Title ---`` marker lines open each section; everything before
    the first marker (the score header) is the preamble.
    """
    preamble: List[str] = []
    sections: List[Tuple[str, List[str]]] = []
    title: Optional[str] = None
    body: List[str] = []
    for ln in text.splitlines():
        if ln.startswith("--- ") and ln.endswith(" ---"):
            if title is not None or body:
                sections.append((title or "Report", body))
            title = ln[4:-4].strip()
            body = []
        elif title is None:
            preamble.append(ln)
        else:
            body.append(ln)
    if title is not None or body:
        sections.append((title or "Report", body))
    return preamble, sections


def explain_menu(report_text: str, input_fn=input) -> None:
    """Show ``report_text`` as a browsable menu."""
    preamble, sections = split_report(report_text)
    header = preamble[0] if preamble else "Match report"

    while True:
        print("\n" + header)
        print("  ---- sections ----")
        for i, (title, _) in enumerate(sections, 1):
            print(f"  {i:2d}  {title}")
        print("\n  a   full report")
        print("  x   back")

        cmd = input_fn("> ").strip().lower()
        if cmd == "x" or cmd == "":
            return
        if cmd == "a":
            print()
            print(report_text)
            continue
        if cmd.isdigit():
            idx = int(cmd) - 1
            if 0 <= idx < len(sections):
                title, body = sections[idx]
                print(f"\n--- {title} ---")
                print("\n".join(body))
                continue
        print("Unknown option")