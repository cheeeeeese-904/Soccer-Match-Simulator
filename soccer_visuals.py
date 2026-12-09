"""soccer_visuals.py  (v10.5)

Optional visual layer for world_cup.py matches.

    render_static_strip(r, t1, t2)    matplotlib recap figure, pure-terminal fallback
    render_pygame_replay(r, t1, t2)   full positional pitch animation

Consumes ONLY the lightweight traces the engine records deterministically
(pos_events / shots_detail / momentum_trace ...). No randomness is drawn
here, so running the visuals can never change the simulated result.
"""

import math
import os
import sys


# ----------------------------------------------------------------------
# deterministic helpers
# ----------------------------------------------------------------------

_PALETTE = [
    (0.949, 0.235, 0.192),   # crimson
    (0.161, 0.353, 0.769),   # royal blue
    (0.118, 0.631, 0.278),   # pitch green
    (0.894, 0.604, 0.082),   # amber
    (0.482, 0.365, 0.647),   # violet
    (0.086, 0.631, 0.647),   # teal
    (0.749, 0.361, 0.243),   # rust
    (0.396, 0.263, 0.208),   # brown
    (0.612, 0.153, 0.435),   # magenta
    (0.278, 0.416, 0.510),   # steel
]


def _team_color(name):
    h = 0
    for ch in name:
        h = (h * 31 + ord(ch)) & 0xFFFF
    return _PALETTE[h % len(_PALETTE)]


_CHANNEL_Y = {"LEFT": 16, "CENTRE": 30, "RIGHT": 44}


def _channel_y(key):
    return _CHANNEL_Y.get(key, 30)


def _shot_xy(team, ch, minute):
    """Deterministic normalized pitch point (0..100 x, 0..60 y) for a shot.

    `ch` is the engine's coarse closeness channel (4 = long range .. 8 = goal
    mouth). The width spread is a stable hash of (minute, team), so the map is
    reproducible but not cramped - and never touches the global RNG."""
    ch = max(4, min(8, ch or 5))
    if team == 0:
        xp = 45.0 + (ch - 4) * 11.0
    else:
        xp = 55.0 - (ch - 4) * 11.0
    h = (int(minute) * 2654435761 + (team * 40503)) & 0xFFFF
    yp = 18 + (h % 25)
    return max(8, min(92, xp)), max(8, min(52, yp))


def _fmt(m):
    if m < 0:
        return "0'"
    if m <= 90:
        return "{0}'".format(int(m))
    return "{0}+{1}'".format(90, int(m) - 90)


# ----------------------------------------------------------------------
# formation slots - normalized pitch 0..100 wide, 0..60 tall.
# The home team defends the x=0 goal and attacks to the right; the away
# team is mirrored.
# ----------------------------------------------------------------------

_BAND_X = {
    "GK": 2.5, "LB": 14.0, "CB": 15.0, "RB": 14.0,
    "CM": 34.0, "LW": 52.0, "RW": 52.0, "ST": 62.0,
}

_Y_YIELD = {
    "LB": (8, 8), "RB": (52, 52), "CB": (10, 50),
    "CM": (14, 46), "ST": (20, 40),
}


def formation_slots(formation_map, attacking_right=True):
    """List of (x, y) normalized pitch slots for one team's XI."""
    slots = []
    for pos, count in (formation_map or {}).items():
        if count <= 0 or pos not in _BAND_X:
            continue
        x = _BAND_X[pos]
        if pos in ("GK", "LW", "RW"):
            ys = [8.0] if pos == "LW" else ([52.0] if pos == "RW" else [30.0])
        else:
            lo, hi = _Y_YIELD.get(pos, (20, 40))
            if count == 1:
                ys = [(lo + hi) / 2.0]
            else:
                ys = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
        for y in ys:
            slots.append((x, y))
    if not attacking_right:
        slots = [(100.0 - x, y) for (x, y) in slots]
    return slots


def _slots_of(team):
    if team is not None and hasattr(team, "get_formation_slots"):
        return team.get_formation_slots()
    return {"GK": 1, "CB": 2, "LB": 1, "RB": 1, "CM": 2, "LW": 1, "RW": 1, "ST": 2}


# ----------------------------------------------------------------------
# shared recap data
# ----------------------------------------------------------------------

def _score_text(r, t1, t2):
    return "{0} {1} - {2} {3}".format(t1.name, r["goals1"], r["goals2"], t2.name)


def _stat_rows(r):
    return [
        ("Shots", r["shots1"], r["shots2"]),
        ("On target", r["sot1"], r["sot2"]),
        ("Expected goals", round(r["xg1"], 2), round(r["xg2"], 2)),
        ("Possession %", int(round(r["poss1"])), int(round(r["poss2"]))),
        ("Corners", r["corners1"], r["corners2"]),
        ("Offsides", r["offsides"][0], r["offsides"][1]),
        ("Fouls", r["fouls1"], r["fouls2"]),
        ("Woodwork", r["woodwork"][0], r["woodwork"][1]),
        ("Penalties", r["pens1"], r["pens2"]),
        ("Tactical fouls", r["tactical_fouls"][0], r["tactical_fouls"][1]),
    ]


# ======================================================================
# STATIC RECAP
# ======================================================================

def _set_matplotlib_backend(matplotlib):
    """Pick a working backend: prefer an interactive GUI, settle for Agg
    (headless-safe) and let the caller persist the figure to a PNG."""
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "Agg"):
        try:
            matplotlib.use(backend)
            return backend != "Agg"
        except Exception:
            continue
    return False


def render_static_strip(r, t1, t2):
    try:
        import matplotlib
    except Exception as exc:
        _static_terminal(r, t1, t2)
        print("\n  [matplotlib not installed ({0}) - terminal recap shown]".format(
            type(exc).__name__))
        return False
    has_gui = _set_matplotlib_backend(matplotlib)
    import matplotlib.pyplot as plt
    try:
        _static_mpl(r, t1, t2, plt)
    except Exception as exc:
        plt.close("all")
        _static_terminal(r, t1, t2)
        print("\n  [figure build failed ({0}) - terminal recap shown]".format(
            repr(exc)[:140]))
        return False
    shown = False
    if has_gui:
        try:
            plt.show()
            shown = True
        except Exception as exc:
            shown = False
    if not shown:
        try:
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "match_recap.png")
            plt.savefig(out, dpi=100)
            print("\n  [recap saved to: {0}]".format(out))
        except Exception as exc:
            _static_terminal(r, t1, t2)
            print("\n  [could not display or save the recap ({0})]".format(
                repr(exc)[:140]))
    plt.close("all")
    return True


def _static_mpl(r, t1, t2, plt):
    from matplotlib.patches import Rectangle, Circle
    c1 = _team_color(t1.name)
    c2 = _team_color(t2.name)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2))
    fig.suptitle("   {0}".format(_score_text(r, t1, t2)),
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    # --- momentum trace -------------------------------------------------
    ax_mom = axes[0][0]
    trace = r.get("momentum_trace") or []
    if trace:
        mins = [t[0] for t in trace]
        ax_mom.plot(mins, [t[1] for t in trace], color=c1, lw=2.0, label=t1.name)
        ax_mom.plot(mins, [t[2] for t in trace], color=c2, lw=2.0, label=t2.name)
        ax_mom.axhline(0.5, color="grey", ls="--", lw=0.7)
    ax_mom.set_title("Momentum tint (0.5 = level)")
    ax_mom.set_xlim(0, 120)
    ax_mom.set_ylim(0, 1)
    ax_mom.legend(fontsize=8, loc="best")
    ax_mom.grid(alpha=0.3)

    # --- xG by interval ------------------------------------------------
    ax_xg = axes[0][1]
    bins = [0, 15, 30, 45, 60, 75, 90, 105, 120]
    h1 = [0.0] * (len(bins) - 1)
    h2 = [0.0] * (len(bins) - 1)
    for (m, team, xg, sot, goal, wood, ch) in (r.get("shots_detail") or []):
        for i in range(len(bins) - 1):
            if bins[i] <= m < bins[i + 1]:
                if team == 0:
                    h1[i] += xg
                else:
                    h2[i] += xg
                break
    xs = [(bins[i] + bins[i + 1]) / 2.0 for i in range(len(bins) - 1)]
    half = (xs[1] - xs[0]) / 3.0
    ax_xg.bar([x - half / 2 for x in xs], h1, width=half, color=c1, label=t1.name + " xG")
    ax_xg.bar([x + half / 2 for x in xs], h2, width=half, color=c2, label=t2.name + " xG")
    ax_xg.set_title("xG by interval")
    ax_xg.set_xlabel("minute")
    ax_xg.legend(fontsize=8, loc="best")
    ax_xg.grid(alpha=0.3)

    # --- pitch + shot map ----------------------------------------------
    ax_pitch = axes[1][0]
    ax_pitch.set_xlim(0, 100)
    ax_pitch.set_ylim(0, 60)
    ax_pitch.set_aspect("equal")
    ax_pitch.axis("off")
    green = "#3F8A47"
    line = "#EAF3EA"
    ax_pitch.add_patch(Rectangle((0, 0), 100, 60, facecolor=green, edgecolor=line))
    ax_pitch.plot([50, 50], [0, 60], color=line, lw=1.4)
    ax_pitch.add_patch(Circle((50, 30), 9.15, facecolor="none", edgecolor=line, lw=1.4))
    ax_pitch.plot([0.55, 0.55], [0, 60], color=line, lw=1.2)
    ax_pitch.plot([99.45, 99.45], [0, 60], color=line, lw=1.2)
    for gx in (0, 100):
        ax_pitch.add_patch(Rectangle((gx, 22), 16.5 * (1 if gx == 0 else -1), 16,
                                     facecolor="none", edgecolor=line, lw=1.3))
        ax_pitch.add_patch(Rectangle((gx, 27.1), 5.5 * (1 if gx == 0 else -1), 5.7,
                                     facecolor="none", edgecolor=line, lw=1.1))
        ax_pitch.plot([gx + 11], [30], marker="o", ms=4, color=line, mfc=green)
    for (m, team, xg, sot, goal, wood, ch) in (r.get("shots_detail") or []):
        xp, yp = _shot_xy(team, ch, m)
        if goal:
            ax_pitch.scatter([xp], [yp], s=300, marker="*", color="#F9A825",
                             edgecolors="black", zorder=6)
        elif wood:
            ax_pitch.scatter([xp], [yp], s=140, marker="s", color="white",
                             edgecolors="black", zorder=5)
        else:
            if sot:
                ax_pitch.scatter([xp], [yp], s=95, marker="o", color=c1 if team == 0 else c2,
                                 edgecolors="black", zorder=4)
            else:
                ax_pitch.scatter([xp], [yp], s=70, marker="x", color=c1 if team == 0 else c2,
                                 zorder=4)
    ax_pitch.set_title("Shot map - {0} stars = goal, squares = woodwork, o = on target, x = off")

    # --- stats / waves -----------------------------------------------
    ax_txt = axes[1][1]
    ax_txt.axis("off")
    width = max(len(t1.name[:14]), len(t2.name[:14]), 9)
    lines = ["{0:<23}{1:>8}{2:>8}".format("Statistic", t1.name[:width], t2.name[:width]),
             "-" * 41]
    for (label, v1, v2) in _stat_rows(r):
        lines.append("{0:<23}{1:>8}{2:>8}".format(label, v1, v2))
    ax_txt.text(0.02, 0.96, "\n".join(lines), fontsize=9.5,
                verticalalignment="top", family="monospace")
    wv = r.get("momentum_waves") or []
    if wv:
        wave = "Waves: {0}".format(r.get("wave_count", 0))
    else:
        wave = "Waves: {0}".format(r.get("wave_count", 0))
    sub = wave + "   |   Weather: {0}".format(r.get("weather", "-"))
    ax_txt.text(0.02, 0.04, sub, fontsize=8.5, verticalalignment="bottom")

    fig.patch.set_facecolor("#F4F7F4")


def _static_terminal(r, t1, t2):
    bar_w = 26
    p1, p2 = r["poss1"], r["poss2"]
    fill1 = int(round(bar_w * p1 / (p1 + p2))) if (p1 + p2) else bar_w // 2
    print("\n  {0} {1} - {2} {3}".format(t1.name, r["goals1"], r["goals2"], t2.name))
    print("  POSS  [{0}]".format("#" * fill1 + " " * (bar_w - fill1)),
          "[{0}]".format(" " * (bar_w - fill1) + "#" * fill1))
    print("  {0:<23}{1:>9}{2:>9}".format("Statistic", t1.name[:14], t2.name[:14]))
    print("  " + "-" * 41)
    for (label, v1, v2) in _stat_rows(r):
        print("  {0:<23}{1:>9}{2:>9}".format(label, v1, v2))
    rows, cols = 3, 55
    grid = [[" "] * cols for _ in range(rows)]
    for (m, team, xg, sot, goal, wood, ch) in (r.get("shots_detail") or []):
        xp, yp = _shot_xy(team, ch, m)
        cx = max(1, min(cols - 1, int(round(xp / 100.0 * (cols - 1)))))
        yr = 0 if yp < 27 else (1 if yp < 35 else 2)
        grid[yr][cx] = "*" if goal else ("+" if wood else ("o" if sot else "."))
    print("  ASCII pitch ({0} attacks left, {1} right):".format(t2.name, t1.name))
    for row in grid:
        print("  |" + "".join(row) + "|")


# ======================================================================
# PYGAME REPLAY - full positional animation
# ======================================================================

_PIX_W, _PIX_H = 900, 560


def render_pygame_replay(r, t1, t2, fps=60):
    try:
        import pygame
    except Exception as exc:
        print("\n  [pygame unavailable ({0}) - skipping live replay]".format(
            repr(exc)[:120]))
        return False
    # Windows HighDPI: avoid the classic "video mode not supported" window crash
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    try:
        return _replay_loop(r, t1, t2, pygame, fps)
    except Exception as exc:
        print("\n  [pygame replay aborted ({0})]".format(repr(exc)[:160]))
        try:
            pygame.quit()
        except Exception:
            pass
        return False


def _replay_loop(r, t1, t2, pygame, fps):
    pygame.init()
    pygame.display.set_caption("Match Replay - {0} vs {1}".format(t1.name, t2.name))
    screen = pygame.display.set_mode((_PIX_W, _PIX_H))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    big_font = pygame.font.SysFont("consolas", 36, bold=True)

    x0, x1 = 108, _PIX_W - 108
    y0, y1 = 26, _PIX_H - 96
    pxw = x1 - x0
    pxh = y1 - y0

    def px(xn, yn):
        return (x0 + xn / 100.0 * pxw, y0 + yn / 60.0 * pxh)

    home_slots = formation_slots(_slots_of(t1), True)
    away_slots = formation_slots(_slots_of(t2), False)

    c1 = tuple(int(round(v * 255)) for v in _team_color(t1.name))
    c2 = tuple(int(round(v * 255)) for v in _team_color(t2.name))
    ball_c = (255, 170, 40)

    pos = r.get("pos_events") or []
    shots = r.get("shots_detail") or []
    max_min = max([m for (m, *_t) in pos] + 
                  [m for (m, *_t) in shots] + [90])

    minute = 0.0
    speed = 1.0
    paused = False
    running = True
    shown = set()
    banner = None
    banner_until = -1.0
    trail = []
    ball_pos = [px(50, 30)[0], px(50, 30)[1]]

    def spell_at(m):
        best = None
        for (em, et, es) in pos:
            if em <= m and (best is None or em > best[0]):
                best = (em, et, es)
        return (best[1], best[2], best[0]) if best else (None, "CENTRE", 0.0)

    while running:
        dt_sec = clock.tick(fps) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT or event.key == pygame.K_UP:
                    speed = min(4.0, speed * 2)
                elif event.key == pygame.K_LEFT or event.key == pygame.K_DOWN:
                    speed = max(0.25, speed / 2)

        if not paused:
            minute += dt_sec * speed * 1.2

        if banner and minute >= banner_until:
            banner = None

        if not paused:
            for (m, team, xg, sot, goal, wood, ch) in shots:
                key = (m, team, int(round(xg * 1000)), goal, wood)
                if key not in shown and m <= minute < m + 0.9:
                    shown.add(key)
                    if goal:
                        banner = "GOAL!  " + (t1.name if team == 0 else t2.name)
                        banner_until = minute + 1.6
                    elif wood:
                        banner = "WOODWORK!"
                        banner_until = minute + 1.2

            team, chan, em = spell_at(minute)
            if team is not None:
                yb = _channel_y(chan)
                prog = max(0.0, min(1.0, (minute - em) / 9.0))
                if team == 0:
                    xb = 20 + 62.0 * prog
                else:
                    xb = 80 - 62.0 * prog
                bx1, by1 = px(xb + (6 if chan == "LEFT" else (-6 if chan == "RIGHT" else 0)),
                              yb)
                ball_pos = [bx1, by1]
            trail.append(list(ball_pos))
            if len(trail) > 14:
                trail.pop(0)

        screen.fill((14, 17, 21))
        _draw_pitch_pg(screen, x0, x1, y0, y1, pxw, pxh)
        _draw_players(screen, home_slots, away_slots, c1, c2)
        _draw_ball(screen, ball_pos, trail, ball_c)
        _draw_hud(screen, font, minute, max_min, speed, paused, r, t1, t2)
        if banner:
            surf = big_font.render(banner, True, (255, 255, 255))
            screen.blit(surf, surf.get_rect(center=(_PIX_W // 2, 64)))
        pygame.display.flip()

        if minute >= max_min:
            pygame.time.wait(900)
            running = False

    pygame.quit()
    return True


def _draw_pitch_pg(screen, x0, x1, y0, y1, pxw, pxh):
    import pygame
    green = (54, 116, 54)
    white = (232, 240, 232)
    pygame.draw.rect(screen, green, (x0, y0, pxw, pxh))
    pygame.draw.rect(screen, white, (x0, y0, pxw, pxh), 2)
    hx = x0 + pxw // 2
    cy = y0 + pxh // 2
    pygame.draw.line(screen, white, (hx, y0), (hx, y1), 2)
    pygame.draw.circle(screen, white, (hx, cy), int(pxh * 0.15), 2)
    pygame.draw.circle(screen, green, (hx, cy), 3)
    for gx in (x0, x1):
        sign = 1 if gx == x0 else -1
        pygame.draw.rect(screen, white,
                         (min(gx, gx + sign * 16), cy - 8, 16, 16), 2)
        pygame.draw.rect(screen, white,
                         (min(gx, gx + sign * 5), cy - 3, 5, 5), 2)


def _draw_players(screen, home_slots, away_slots, c1, c2):
    import pygame
    for (xn, yn) in home_slots:
        pos = _slot_px(xn, yn)
        pygame.draw.circle(screen, c1, pos, 8)
        pygame.draw.circle(screen, (0, 0, 0), pos, 8, 1)
    for (xn, yn) in away_slots:
        pos = _slot_px(xn, yn)
        pygame.draw.circle(screen, c2, pos, 8)
        pygame.draw.circle(screen, (0, 0, 0), pos, 8, 1)


def _slot_px(xn, yn):
    return (int(_PIX_W * (0.12 + 0.76 * xn / 100.0)),
            int(_PIX_H * (0.05 + 0.75 * yn / 60.0)))


def _draw_ball(screen, ball_pos, trail, color):
    import pygame
    n = len(trail)
    for i, (bx, by) in enumerate(trail):
        r = 3 + int(5.0 * i / max(1, n))
        a = int(120 * (i + 1) / max(1, n))
        s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, color + (a,), (r, r), r)
        screen.blit(s, (int(bx) - r, int(by) - r))
    pygame.draw.circle(screen, (255, 255, 255),
                       (int(ball_pos[0]), int(ball_pos[1])), 5)


def _draw_hud(screen, font, minute, max_min, speed, paused, r, t1, t2):
    import pygame
    m = max(0, min(int(math.floor(minute)), 120))
    clock_txt = "{0}:{1:02d}".format(m, int((minute % 1) * 60))
    score = "{0}  {1} - {2}  {3}".format(t1.name[:12], r["goals1"],
                                         r["goals2"], t2.name[:12])
    st = "x{0}".format(speed) + ("   PAUSED" if paused else "")
    s1 = font.render(clock_txt, True, (235, 235, 235))
    s2 = font.render(score, True, (235, 235, 235))
    s3 = font.render(st, True, (160, 160, 160))
    s4 = font.render("SPACE pause   +/- speed   ESC exit", True, (110, 110, 110))
    screen.blit(s1, (14, 10))
    screen.blit(s2, s2.get_rect(center=(_PIX_W // 2, 10)))
    screen.blit(s3, (_PIX_W - 120, 10))
    screen.blit(s4, (14, _PIX_H - 20))