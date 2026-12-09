import gymnasium as gym
import numpy as np
import os
import sys

os.environ["SDL_VIDEO_CENTERED"] = "1"

import pygame

TILE_SIZE = 120
COLS, ROWS = 4, 4
BOARD_W = COLS * TILE_SIZE
BOARD_H = ROWS * TILE_SIZE
SIDEBAR_W = 420
SCREEN_W = BOARD_W + SIDEBAR_W
SCREEN_H = BOARD_H + 100
FPS = 60

COLOR_FROZEN = (173, 216, 230)
COLOR_HOLE = (40, 40, 60)
COLOR_GOAL = (50, 205, 50)
COLOR_AGENT = (255, 165, 0)
COLOR_GRID = (100, 100, 120)
COLOR_BG = (30, 30, 40)
COLOR_TEXT = (230, 230, 230)
COLOR_ACCENT = (100, 200, 255)
COLOR_WIN = (50, 205, 50)
COLOR_LOSS = (220, 60, 60)
COLOR_CHART_BG = (40, 40, 55)
COLOR_CHART_LINE = (100, 200, 255)
COLOR_Q_LEFT = (220, 80, 80)
COLOR_Q_DOWN = (220, 180, 50)
COLOR_Q_RIGHT = (80, 200, 80)
COLOR_Q_UP = (80, 160, 220)

TILE_MAP = [c for row in ["FFFF", "FHFH", "FFFH", "HFFG"] for c in row]

ACTION_ARROWS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
ACTION_NAMES = {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
ACTION_COLORS = [COLOR_Q_LEFT, COLOR_Q_DOWN, COLOR_Q_RIGHT, COLOR_Q_UP]


class LiveTrainer:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("FrozenLake - Live Q-Learning")
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.font_xs = pygame.font.SysFont("consolas", 11)
        self.font_lg = pygame.font.SysFont("consolas", 24, bold=True)

        self.env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode=None)

        self.alpha = 0.1
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.9995
        self.epsilon_min = 0.01

        self.q_table = np.zeros((16, 4))
        self.prev_q_table = np.zeros((16, 4))

        self.state, _ = self.env.reset()
        self.prev_state = self.state
        self.agent_pos = self.state_to_grid(self.state)
        self.prev_pos = self.agent_pos
        self.target_pos = self.agent_pos
        self.anim_progress = 1.0

        self.total_episodes = 0
        self.total_wins = 0
        self.total_losses = 0
        self.steps = 0
        self.episode_steps = 0
        self.episode_reward = 0
        self.done = False

        self.trail = [(0, 0)]
        self.recent_rewards = []
        self.win_history = []
        self.last_result = ""
        self.last_result_color = COLOR_TEXT
        self.last_result_timer = 0

        self.speed = 1
        self.paused = False
        self.show_q_values = True
        self.show_policy = True
        self.show_trail = True
        self.total_steps_done = 0

    def state_to_grid(self, s):
        return (s % COLS, s // COLS)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_UP:
                    self.speed = min(50, self.speed + 1)
                elif event.key == pygame.K_DOWN:
                    self.speed = max(0, self.speed - 1)
                elif event.key == pygame.K_q:
                    self.show_q_values = not self.show_q_values
                elif event.key == pygame.K_a:
                    self.show_policy = not self.show_policy
                elif event.key == pygame.K_t:
                    self.show_trail = not self.show_trail
                elif event.key == pygame.K_r:
                    self.__init__()
        return True

    def training_step(self):
        if self.done:
            self.recent_rewards.append(self.episode_reward)
            if len(self.recent_rewards) > 500:
                self.recent_rewards.pop(0)

            n = min(len(self.recent_rewards), 100)
            wr = sum(self.recent_rewards[-n:]) / n if n > 0 else 0
            self.win_history.append(wr)

            if self.episode_reward > 0:
                self.last_result = "GOAL!"
                self.last_result_color = COLOR_WIN
            else:
                self.last_result = "HOLE"
                self.last_result_color = COLOR_LOSS
            self.last_result_timer = 90

            self.total_episodes += 1
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            self.prev_q_table = self.q_table.copy()
            self.state, _ = self.env.reset()
            self.prev_state = self.state
            self.agent_pos = self.state_to_grid(self.state)
            self.prev_pos = self.agent_pos
            self.target_pos = self.agent_pos
            self.anim_progress = 1.0
            self.trail = [self.agent_pos]
            self.episode_steps = 0
            self.episode_reward = 0
            self.done = False
            self.steps = 0
            return

        self.prev_q_table = self.q_table.copy()
        self.prev_state = self.state
        self.prev_pos = self.agent_pos

        if np.random.random() < self.epsilon:
            action = self.env.action_space.sample()
        else:
            action = int(np.argmax(self.q_table[self.state]))

        next_state, reward, terminated, truncated, _ = self.env.step(action)
        self.done = terminated or truncated

        best_next = np.max(self.q_table[next_state])
        self.q_table[self.state, action] += self.alpha * (
            reward + self.gamma * best_next * (1 - terminated) - self.q_table[self.state, action]
        )

        self.state = next_state
        self.agent_pos = self.state_to_grid(next_state)
        self.target_pos = self.agent_pos
        self.anim_progress = 0.0
        self.steps += 1
        self.episode_steps += 1
        self.episode_reward += reward
        self.total_steps_done += 1

        if self.show_trail:
            self.trail.append(self.agent_pos)
            if len(self.trail) > 40:
                self.trail.pop(0)

        if self.done:
            if reward > 0:
                self.total_wins += 1
            else:
                self.total_losses += 1

    def lerp_pos(self, a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    def draw_tile(self, gx, gy, s):
        rect = (gx * TILE_SIZE, gy * TILE_SIZE, TILE_SIZE, TILE_SIZE)
        tile = TILE_MAP[s]
        if tile == "H":
            color = COLOR_HOLE
        elif tile == "G":
            color = COLOR_GOAL
        else:
            color = COLOR_FROZEN

        inner = pygame.Rect(rect[0] + 3, rect[1] + 3, TILE_SIZE - 6, TILE_SIZE - 6)
        pygame.draw.rect(self.screen, color, inner, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_GRID, rect, 2, border_radius=4)

        if tile == "H":
            txt = self.font_lg.render("X", True, (180, 40, 40))
            self.screen.blit(txt, txt.get_rect(center=inner.center))
        elif tile == "G":
            txt = self.font_lg.render("G", True, (255, 255, 255))
            self.screen.blit(txt, txt.get_rect(center=inner.center))

    def draw_q_bars(self, gx, gy, s):
        if TILE_MAP[s] in ("H", "G"):
            return
        vals = self.q_table[s]
        old_vals = self.prev_q_table[s]
        max_abs = max(max(abs(v) for v in vals), 0.01)

        bx = gx * TILE_SIZE + 8
        by = gy * TILE_SIZE + TILE_SIZE - 24
        bar_max_w = TILE_SIZE - 16
        bar_h = 5

        for i in range(4):
            v = vals[i]
            w = int((abs(v) / max_abs) * bar_max_w)
            w = max(w, 1)
            color = ACTION_COLORS[i]

            if abs(v - old_vals[i]) > 0.001:
                glow = tuple(min(255, c + 80) for c in color)
                bar_rect = pygame.Rect(bx - 1, by + i * (bar_h + 1) - 1, w + 2, bar_h + 2)
                pygame.draw.rect(self.screen, glow, bar_rect, border_radius=2)

            bar_rect = pygame.Rect(bx, by + i * (bar_h + 1), w, bar_h)
            pygame.draw.rect(self.screen, color, bar_rect, border_radius=1)

            val_txt = self.font_xs.render(f"{v:.2f}", True, COLOR_TEXT)
            self.screen.blit(val_txt, (bx + bar_max_w + 4, by + i * (bar_h + 1) - 1))

    def draw_policy_arrow(self, gx, gy, s):
        if TILE_MAP[s] in ("H", "G"):
            return
        action = int(np.argmax(self.q_table[s]))
        dx, dy = ACTION_ARROWS[action]
        cx = gx * TILE_SIZE + TILE_SIZE // 2
        cy = gy * TILE_SIZE + TILE_SIZE // 2 - 8
        arrow_len = 25
        sx = cx - dx * 8
        sy = cy - dy * 8
        ex = cx + dx * arrow_len
        ey = cy + dy * arrow_len
        color = ACTION_COLORS[action]

        pygame.draw.line(self.screen, color, (sx, sy), (ex, ey), 3)
        head_size = 10
        angle = np.arctan2(dy, dx)
        lx = ex - head_size * np.cos(angle - 0.5)
        ly = ey - head_size * np.sin(angle - 0.5)
        rx = ex - head_size * np.cos(angle + 0.5)
        ry = ey - head_size * np.sin(angle + 0.5)
        pygame.draw.polygon(self.screen, color, [(ex, ey), (lx, ly), (rx, ry)])

    def draw_agent(self, cx, cy):
        cx, cy = int(cx), int(cy)
        pygame.draw.circle(self.screen, (180, 100, 0), (cx, cy), 30)
        pygame.draw.circle(self.screen, COLOR_AGENT, (cx, cy), 26)
        pygame.draw.circle(self.screen, (255, 220, 100), (cx, cy), 16)
        pygame.draw.circle(self.screen, (40, 40, 40), (cx - 7, cy - 3), 4)
        pygame.draw.circle(self.screen, (40, 40, 40), (cx + 7, cy - 3), 4)

    def draw_trail(self):
        n = len(self.trail)
        for i, pos in enumerate(self.trail[:-1]):
            t = i / max(n, 1)
            r = max(2, int(8 * t))
            cx = pos[0] * TILE_SIZE + TILE_SIZE // 2
            cy = pos[1] * TILE_SIZE + TILE_SIZE // 2
            pygame.draw.circle(self.screen, (100, 180, 255), (int(cx), int(cy)), r)

    def draw_board(self):
        for s in range(16):
            gx, gy = self.state_to_grid(s)
            self.draw_tile(gx, gy, s)
            if self.show_policy:
                self.draw_policy_arrow(gx, gy, s)
            if self.show_q_values:
                self.draw_q_bars(gx, gy, s)

        if self.show_trail and len(self.trail) > 1:
            self.draw_trail()

        if self.anim_progress < 1.0 and self.prev_pos != self.agent_pos:
            pos = self.lerp_pos(self.prev_pos, self.agent_pos, self.anim_progress)
            self.draw_agent(pos[0] * TILE_SIZE + TILE_SIZE // 2, pos[1] * TILE_SIZE + TILE_SIZE // 2)
        else:
            self.draw_agent(self.agent_pos[0] * TILE_SIZE + TILE_SIZE // 2, self.agent_pos[1] * TILE_SIZE + TILE_SIZE // 2)

    def draw_sidebar(self):
        sx = BOARD_W + 15
        y = 10

        title = self.font_lg.render("Live Q-Learning", True, COLOR_ACCENT)
        self.screen.blit(title, (sx, y))
        y += 30
        sub = self.font_sm.render("FrozenLake-v1  4x4  Slippery", True, COLOR_TEXT)
        self.screen.blit(sub, (sx, y))
        y += 30

        pygame.draw.line(self.screen, COLOR_GRID, (sx, y), (sx + SIDEBAR_W - 30, y), 1)
        y += 8

        paused_str = " [PAUSED]" if self.paused else ""
        status_color = COLOR_WIN if not self.paused else (200, 200, 60)
        status = self.font_sm.render(f"Status: Training{paused_str}", True, status_color)
        self.screen.blit(status, (sx, y))
        y += 20

        stats = [
            f"Episode:     {self.total_episodes}",
            f"Wins:        {self.total_wins}",
            f"Losses:      {self.total_losses}",
            f"Steps (ep):  {self.episode_steps}",
            f"Steps (tot): {self.total_steps_done}",
            f"Epsilon:     {self.epsilon:.4f}",
        ]
        for line in stats:
            txt = self.font_sm.render(line, True, COLOR_TEXT)
            self.screen.blit(txt, (sx, y))
            y += 18

        y += 4
        if self.total_episodes > 0:
            wr = self.total_wins / self.total_episodes
            wr_color = COLOR_WIN if wr > 0.5 else COLOR_LOSS
            txt = self.font.render(f"Win Rate: {wr:.1%}", True, wr_color)
            self.screen.blit(txt, (sx, y))
            y += 24

            recent_n = min(len(self.recent_rewards), 100)
            if recent_n > 0:
                rwr = sum(self.recent_rewards[-recent_n:]) / recent_n
                rwr_color = COLOR_WIN if rwr > 0.5 else COLOR_LOSS
                txt2 = self.font_sm.render(f"Last {recent_n}: {rwr:.1%}", True, rwr_color)
                self.screen.blit(txt2, (sx, y))
                y += 18
        y += 4

        if self.last_result_timer > 0:
            res = self.font_lg.render(self.last_result, True, self.last_result_color)
            self.screen.blit(res, (sx, y))
            y += 30
        else:
            y += 30

        pygame.draw.line(self.screen, COLOR_GRID, (sx, y), (sx + SIDEBAR_W - 30, y), 1)
        y += 6

        speed_txt = self.font_sm.render(f"Speed: {self.speed} steps/frame [UP/DOWN]", True, (150, 150, 170))
        self.screen.blit(speed_txt, (sx, y))
        y += 16
        pause_txt = self.font_sm.render("[SPACE] Pause/Resume", True, (150, 150, 170))
        self.screen.blit(pause_txt, (sx, y))
        y += 16
        q_txt = self.font_sm.render(f"[Q] Q-Values: {'ON' if self.show_q_values else 'OFF'}  [A] Arrows: {'ON' if self.show_policy else 'OFF'}", True, (150, 150, 170))
        self.screen.blit(q_txt, (sx, y))
        y += 16
        t_txt = self.font_sm.render(f"[T] Trail: {'ON' if self.show_trail else 'OFF'}  [R] Reset", True, (150, 150, 170))
        self.screen.blit(t_txt, (sx, y))
        y += 20

        chart_x = sx
        chart_y = y
        chart_w = SIDEBAR_W - 30
        chart_h = 140
        self.draw_win_chart(chart_x, chart_y, chart_w, chart_h)

    def draw_win_chart(self, x, y, w, h):
        pygame.draw.rect(self.screen, COLOR_CHART_BG, (x, y, w, h), border_radius=6)
        pygame.draw.rect(self.screen, COLOR_GRID, (x, y, w, h), 1, border_radius=6)

        label = self.font_sm.render("Win Rate Over Time", True, COLOR_TEXT)
        self.screen.blit(label, (x + 8, y + 4))

        if not self.win_history:
            hint = self.font_sm.render("Building history...", True, (100, 100, 120))
            self.screen.blit(hint, (x + w // 2 - 60, y + h // 2))
            return

        data = self.win_history[-200:]
        plot_x = x + 30
        plot_y = y + 22
        plot_w = w - 40
        plot_h = h - 30

        zero_y = plot_y + plot_h
        fifty_y = plot_y + int(plot_h * 0.5)
        for gy, label_text in [(zero_y, "0%"), (fifty_y, "50%"), (plot_y, "100%")]:
            pygame.draw.line(self.screen, (60, 60, 75), (plot_x, gy), (plot_x + plot_w, gy), 1)
            lbl = self.font_xs.render(label_text, True, (100, 100, 120))
            self.screen.blit(lbl, (plot_x - 28, gy - 6))

        points = []
        for i, val in enumerate(data):
            px = plot_x + int(i / max(len(data) - 1, 1) * plot_w)
            py = plot_y + plot_h - int(val * plot_h)
            points.append((px, py))

        if len(points) > 1:
            pygame.draw.lines(self.screen, COLOR_CHART_LINE, False, points, 2)

            current_val = data[-1]
            cv_y = plot_y + plot_h - int(current_val * plot_h)
            pygame.draw.circle(self.screen, COLOR_ACCENT, (plot_x + plot_w, cv_y), 5)
            cv_txt = self.font_sm.render(f"{current_val:.0%}", True, COLOR_ACCENT)
            self.screen.blit(cv_txt, (plot_x + plot_w - 40, cv_y - 16))

    def draw_bottom_bar(self):
        bar_y = BOARD_H
        pygame.draw.rect(self.screen, (25, 25, 35), (0, bar_y, SCREEN_W, 100))
        pygame.draw.line(self.screen, COLOR_GRID, (0, bar_y), (SCREEN_W, bar_y), 2)

        lx = 15
        legend = [
            (COLOR_FROZEN, "Frozen"),
            (COLOR_HOLE, "Hole"),
            (COLOR_GOAL, "Goal"),
            (COLOR_AGENT, "Agent"),
        ]
        for color, label in legend:
            pygame.draw.rect(self.screen, color, (lx, bar_y + 12, 18, 18), border_radius=4)
            txt = self.font_sm.render(label, True, COLOR_TEXT)
            self.screen.blit(txt, (lx + 24, bar_y + 13))
            lx += 90

        ax = lx + 20
        for i in range(4):
            pygame.draw.rect(self.screen, ACTION_COLORS[i], (ax, bar_y + 12, 14, 8), border_radius=2)
            txt = self.font_sm.render(f" {ACTION_NAMES[i]}", True, ACTION_COLORS[i])
            self.screen.blit(txt, (ax + 16, bar_y + 8))
            ax += 85

        y2 = bar_y + 40
        if self.total_episodes == 0:
            result = "Learning..."
            rc = COLOR_ACCENT
        else:
            action = int(np.argmax(self.q_table[self.state])) if TILE_MAP[self.state] not in ("H", "G") else 0
            result = f"Action: {ACTION_NAMES[action]}  |  State: {self.state}  |  Step: {self.episode_steps}"
            rc = COLOR_TEXT

        txt = self.font.render(result, True, rc)
        self.screen.blit(txt, (15, y2))

        y3 = bar_y + 65
        q_info = self.font_sm.render(
            f"Q-table shape: {self.q_table.shape}  |  Max Q: {self.q_table.max():.3f}  |  Min Q: {self.q_table.min():.3f}",
            True, (120, 120, 140)
        )
        self.screen.blit(q_info, (15, y3))

    def run(self):
        running = True
        while running:
            running = self.handle_events()

            if not self.paused:
                for _ in range(self.speed):
                    self.training_step()

            if self.anim_progress < 1.0:
                dt = self.clock.get_time()
                self.anim_progress = min(1.0, self.anim_progress + dt / 120.0)

            if self.last_result_timer > 0:
                self.last_result_timer -= 1

            self.screen.fill(COLOR_BG)
            self.draw_board()
            self.draw_sidebar()
            self.draw_bottom_bar()
            pygame.display.flip()
            self.clock.tick(FPS)

        self.env.close()
        pygame.quit()


if __name__ == "__main__":
    try:
        trainer = LiveTrainer()
        trainer.run()
    except Exception as e:
        print(f"\npygame error: {e}")