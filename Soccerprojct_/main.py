import pygame
import math
import random
from ai_agent import choose_action, train

pygame.init()

# ======================
# CONSTANTS
# ======================
WIDTH, HEIGHT = 900, 600
FPS = 60

GRASS_GREEN = (34, 139, 34)
DARK_GREEN  = (28, 115, 28)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE  = (50, 100, 220)
RED   = (220, 50, 50)

CENTER_X = WIDTH // 2
CENTER_Y = HEIGHT // 2

GOAL_WIDTH = 10
GOAL_HEIGHT = 120
GOAL_Y = (HEIGHT - GOAL_HEIGHT) // 2

PLAYER_SPEED = 4
AI_SPEED = 3
BALL_FRICTION = 0.985
KICK_POWER = 12

WALL_MARGIN = 40
WALL_PENALTY = 0.05

# ======================
# PYGAME SETUP
# ======================
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Soccer AI")
clock = pygame.time.Clock()
font_small = pygame.font.SysFont("Arial", 20)

# ======================
# BALL
# ======================
class Ball:
    RADIUS = 12

    def __init__(self):
        self.reset()

    def reset(self):
        self.x = CENTER_X
        self.y = CENTER_Y
        self.vx = random.choice([-2, 2])
        self.vy = random.uniform(-1, 1)

    def update(self):
        self.x += self.vx
        self.y += self.vy

        self.vx *= BALL_FRICTION
        self.vy *= BALL_FRICTION

        if self.y < 40 + self.RADIUS:
            self.y = 40 + self.RADIUS
            self.vy *= -0.7
        if self.y > HEIGHT - 20 - self.RADIUS:
            self.y = HEIGHT - 20 - self.RADIUS
            self.vy *= -0.7

        if self.x < GOAL_WIDTH + self.RADIUS and not (GOAL_Y < self.y < GOAL_Y + GOAL_HEIGHT):
            self.x = GOAL_WIDTH + self.RADIUS
            self.vx *= -0.7

        if self.x > WIDTH - GOAL_WIDTH - self.RADIUS and not (GOAL_Y < self.y < GOAL_Y + GOAL_HEIGHT):
            self.x = WIDTH - GOAL_WIDTH - self.RADIUS
            self.vx *= -0.7

    def draw(self, surf):
        pygame.draw.circle(surf, WHITE, (int(self.x), int(self.y)), self.RADIUS)
        pygame.draw.circle(surf, BLACK, (int(self.x), int(self.y)), self.RADIUS, 2)

# ======================
# PLAYER
# ======================
class Player:
    RADIUS = 18

    def __init__(self, x, y, color, is_ai=False):
        self.x = x
        self.y = y
        self.color = color
        self.is_ai = is_ai
        self.cooldown = 0

    def update(self, keys=None):
        if not self.is_ai and keys:
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                self.x -= PLAYER_SPEED
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                self.x += PLAYER_SPEED
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                self.y -= PLAYER_SPEED
            if keys[pygame.K_DOWN] or keys[pygame.K_s]:
                self.y += PLAYER_SPEED

        self.x = max(self.RADIUS + GOAL_WIDTH, min(WIDTH - self.RADIUS - GOAL_WIDTH, self.x))
        self.y = max(40 + self.RADIUS, min(HEIGHT - 20 - self.RADIUS, self.y))

        if self.cooldown > 0:
            self.cooldown -= 1

    def try_kick(self, ball, target_x=None, target_y=None):
        dist = math.hypot(ball.x - self.x, ball.y - self.y)
        if dist < self.RADIUS + ball.RADIUS and self.cooldown == 0:
            if target_x is None:
                angle = math.atan2(ball.y - self.y, ball.x - self.x)
            else:
                angle = math.atan2(target_y - ball.y, target_x - ball.x)

            ball.vx = math.cos(angle) * KICK_POWER
            ball.vy = math.sin(angle) * KICK_POWER
            self.cooldown = 20

    def draw(self, surf):
        pygame.draw.circle(surf, self.color, (int(self.x), int(self.y)), self.RADIUS)
        pygame.draw.circle(surf, BLACK, (int(self.x), int(self.y)), self.RADIUS, 2)

# ======================
# COLLISION
# ======================
def resolve_collision(player, ball):
    dx = ball.x - player.x
    dy = ball.y - player.y
    dist = math.hypot(dx, dy)
    min_dist = player.RADIUS + ball.RADIUS

    if dist < min_dist and dist != 0:
        overlap = min_dist - dist
        nx = dx / dist
        ny = dy / dist
        ball.x += nx * overlap
        ball.y += ny * overlap

# ======================
# GOALS
# ======================
def check_goal(ball, score):
    if ball.x < GOAL_WIDTH and GOAL_Y < ball.y < GOAL_Y + GOAL_HEIGHT:
        score[1] += 1
        return "ai"

    if ball.x > WIDTH - GOAL_WIDTH and GOAL_Y < ball.y < GOAL_Y + GOAL_HEIGHT:
        score[0] += 1
        return "player"

    return None

# ======================
# MAIN
# ======================
def main():
    ball = Ball()
    player = Player(200, CENTER_Y, BLUE)
    ai = Player(700, CENTER_Y, RED, True)

    score = [0, 0]

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()
        player.update(keys)

        state = [
            ai.x / WIDTH, ai.y / HEIGHT,
            player.x / WIDTH, player.y / HEIGHT,
            ball.x / WIDTH, ball.y / HEIGHT,
            ball.vx / KICK_POWER, ball.vy / KICK_POWER
        ]

        action = choose_action(state)

        # Movement + kick
        if action == 0:
            ai.y -= AI_SPEED
        elif action == 1:
            ai.y += AI_SPEED
        elif action == 2:
            ai.x -= AI_SPEED
        elif action == 3:
            ai.x += AI_SPEED
        elif action == 4:
            ai.try_kick(ball, 0, CENTER_Y)

        ai.update()

        ball.update()
        resolve_collision(player, ball)
        resolve_collision(ai, ball)

        player.try_kick(ball)

        # ===== REWARD =====
        reward = -0.01

        dist = math.hypot(ball.x - ai.x, ball.y - ai.y)
        if dist < player.RADIUS + ball.RADIUS:
            reward += 0.2

        # Wall punishment
        left_dist = ai.x - (GOAL_WIDTH + ai.RADIUS)
        right_dist = (WIDTH - GOAL_WIDTH - ai.RADIUS) - ai.x
        top_dist = ai.y - (40 + ai.RADIUS)
        bottom_dist = (HEIGHT - 20 - ai.RADIUS) - ai.y
        min_wall_dist = min(left_dist, right_dist, top_dist, bottom_dist)

        if min_wall_dist < WALL_MARGIN:
            reward -= WALL_PENALTY * (1 - min_wall_dist / WALL_MARGIN)

        scored = check_goal(ball, score)
        if scored == "ai":
            reward += 5
        elif scored == "player":
            reward -= 5

        next_state = [
            ai.x / WIDTH, ai.y / HEIGHT,
            player.x / WIDTH, player.y / HEIGHT,
            ball.x / WIDTH, ball.y / HEIGHT,
            ball.vx / KICK_POWER, ball.vy / KICK_POWER
        ]

        train(state, action, reward, next_state, scored is not None)

        if scored:
            ball.reset()
            player.x, player.y = 200, CENTER_Y
            ai.x, ai.y = 700, CENTER_Y

        # ===== DRAW =====
        screen.fill(BLACK)
        ball.draw(screen)
        player.draw(screen)
        ai.draw(screen)

        action_names = ["Up", "Down", "Left", "Right", "Kick"]
        safe_action = action if 0 <= action < len(action_names) else 0

        info = [
            f"Action: {action_names[safe_action]}",
            f"Reward: {reward:.3f}",
            f"Score: {score[0]} - {score[1]}"
        ]

        y = 50
        for line in info:
            txt = font_small.render(line, True, WHITE)
            screen.blit(txt, (10, y))
            y += 20

        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()
