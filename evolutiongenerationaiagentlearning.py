import pygame
import random
import math

# -----------------
# Settings
# -----------------
WIDTH = 800
HEIGHT = 400
GROUND_Y = 350
POPULATION = 30
MUTATION_RATE = 0.1

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 24)

# -----------------
# Neural Network Brain
# -----------------
class Brain:
    def __init__(self, weights=None):
        if weights:
            self.weights = weights
        else:
            self.weights = [random.uniform(-1, 1) for _ in range(5)]

    def think(self, inputs):
        total = sum(w * i for w, i in zip(self.weights, inputs))
        return 1 / (1 + math.exp(-total))

    def mutate(self):
        new_weights = []
        for w in self.weights:
            if random.random() < MUTATION_RATE:
                w += random.uniform(-0.5, 0.5)
            new_weights.append(w)
        return Brain(new_weights)

# -----------------
# Agent (with double jump)
# -----------------
class Agent:
    def __init__(self, brain=None):
        self.x = 100
        self.y = GROUND_Y
        self.vel_y = 0
        self.alive = True
        self.fitness = 0
        self.brain = brain if brain else Brain()
        self.jump_cooldown = 0
        self.jumps_used = 0
        self.max_jumps = 2

    def update(self, obstacle, speed):
        if not self.alive:
            return

        if obstacle:
            dist = obstacle.x - self.x
            height = obstacle.height
        else:
            dist = WIDTH
            height = 0

        jumps_left = self.max_jumps - self.jumps_used

        inputs = [
            dist / WIDTH,
            height / 150,
            speed / 20,
            1 if self.y >= GROUND_Y else 0,
            jumps_left / self.max_jumps
        ]

        output = self.brain.think(inputs)

        if output > 0.5 and self.jump_cooldown == 0 and self.jumps_used < self.max_jumps:
            self.vel_y = -11
            self.jump_cooldown = 10
            self.jumps_used += 1

        if self.jump_cooldown > 0:
            self.jump_cooldown -= 1

        self.vel_y += 0.5 + random.uniform(-0.05, 0.05)
        self.y += self.vel_y

        if self.y >= GROUND_Y:
            self.y = GROUND_Y
            self.vel_y = 0
            self.jumps_used = 0

        self.fitness += 3  # scaled reward

    def draw(self):
        if self.alive:
            color = (0, 180, 220) if self.jumps_used == 1 else (0, 200, 0)
            pygame.draw.rect(screen, color, (self.x, self.y - 30, 20, 30))

# -----------------
# Obstacle – made a little easier
# -----------------
class Obstacle:
    def __init__(self, x):
        self.x = x
        self.width = 24
        self.height = random.randint(38, 120)  # ← lowered a bit (was 40–135)

    def update(self, speed):
        self.x -= speed

    def draw(self):
        pygame.draw.rect(screen, (200, 0, 0),
                         (self.x, GROUND_Y - self.height, self.width, self.height))

# -----------------
# Evolution (simple elitism + mutation)
# -----------------
def next_generation(old_agents):
    old_agents.sort(key=lambda a: a.fitness, reverse=True)
    best = old_agents[:POPULATION // 5]
    new_agents = [Agent(a.brain) for a in best]

    while len(new_agents) < POPULATION:
        parent = random.choice(best)
        new_agents.append(Agent(parent.brain.mutate()))

    return new_agents, best[0].fitness if best else 0

# -----------------
# Main loop
# -----------------
agents = [Agent() for _ in range(POPULATION)]
generation = 1
best_score = 0
obstacles = []
spawn_timer = 0
speed = 6
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Spawn obstacles
    spawn_timer += 1
    if spawn_timer > random.randint(50, 110):
        obstacles.append(Obstacle(WIDTH))
        spawn_timer = 0

    speed += 0.0025

    # Update obstacles
    for obs in obstacles:
        obs.update(speed)

    obstacles = [o for o in obstacles if o.x + o.width > 0]
    next_obstacle = obstacles[0] if obstacles else None

    # Update agents
    alive_count = 0
    for agent in agents:
        if agent.alive:
            alive_count += 1
            agent.update(next_obstacle, speed)

            if next_obstacle:
                if (agent.x + 20 > next_obstacle.x and
                    agent.x < next_obstacle.x + next_obstacle.width and
                    agent.y > GROUND_Y - next_obstacle.height):
                    agent.alive = False

    if alive_count == 0:
        agents, score = next_generation(agents)
        best_score = max(best_score, score)
        generation += 1
        obstacles = []
        speed = 6
        spawn_timer = 0

    # Drawing
    screen.fill((240, 240, 240))
    pygame.draw.line(screen, (0, 0, 0), (0, GROUND_Y), (WIDTH, GROUND_Y), 2)

    for obs in obstacles:
        obs.draw()

    for agent in agents:
        agent.draw()

    texts = [
        f"Generation: {generation}",
        f"Best Fitness: {best_score}",
        f"Alive: {alive_count}",
        f"Speed: {speed:.1f}"
    ]
    for i, txt in enumerate(texts):
        surf = font.render(txt, True, (0, 0, 0))
        screen.blit(surf, (10, 10 + i * 20))

    pygame.display.flip()

    clock.tick(144)  # ~2.4× faster than original 60 fps

pygame.quit()
