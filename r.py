import pygame
import numpy as np
import random

# --- Configuration ---
WIDTH, HEIGHT = 900, 400
FPS = 60
POP_SIZE = 80
GRAVITY = 0.85
JUMP_STRENGTH = -14.5
GROUND_Y = HEIGHT - 50

class Agent:
    def __init__(self, w1=None, w2=None):
        # 6 inputs -> 10 hidden neurons -> 2 outputs [Stay, Jump]
        self.w1 = w1 if w1 is not None else np.random.randn(6, 10) * 0.5
        self.w2 = w2 if w2 is not None else np.random.randn(10, 2) * 0.5
        
        self.x = 100
        self.y = GROUND_Y - 30
        self.vel_y = 0
        self.alive = True
        self.fitness = 0
        self.color = (random.randint(60, 255), random.randint(60, 255), random.randint(60, 255))

    def act(self, inputs):
        h = np.tanh(np.dot(inputs, self.w1))
        out = np.dot(h, self.w2)
        return np.argmax(out)

    def update(self, next_obs, game_speed):
        if not self.alive:
            return

        # Normalized inputs
        if next_obs:
            dist = (next_obs.x - self.x) / WIDTH
            obs_w = next_obs.width / 100.0
            obs_h = next_obs.height / 100.0
            obs_y = (GROUND_Y - next_obs.y) / 150.0  # Distinguishes ground vs flying obstacles
        else:
            dist, obs_w, obs_h, obs_y = 1.0, 0.0, 0.0, 0.0

        speed_norm = game_speed / 20.0
        vel_norm = self.vel_y / 20.0

        action = self.act(np.array([dist, obs_w, obs_h, obs_y, speed_norm, vel_norm]))

        # Jump if on ground (penalize jumping so they don't spam-jump)
        if action == 1 and self.y >= GROUND_Y - 30:
            self.vel_y = JUMP_STRENGTH
            self.fitness -= 3  # Energy cost for jumping

        # Physics
        self.vel_y += GRAVITY
        self.y += self.vel_y

        if self.y >= GROUND_Y - 30:
            self.y = GROUND_Y - 30
            self.vel_y = 0

        self.fitness += 1

    def mutate(self, rate=0.15, scale=0.25):
        mask1 = np.random.rand(*self.w1.shape) < rate
        mask2 = np.random.rand(*self.w2.shape) < rate
        new_w1 = self.w1 + mask1 * np.random.randn(*self.w1.shape) * scale
        new_w2 = self.w2 + mask2 * np.random.randn(*self.w2.shape) * scale
        return Agent(new_w1, new_w2)

class Obstacle:
    def __init__(self, x):
        self.x = x
        kind = random.choice(["tall", "wide", "air", "double"])
        
        if kind == "tall":
            self.width = 25
            self.height = 60
            self.y = GROUND_Y - self.height
            self.color = (230, 60, 60)
        elif kind == "wide":
            self.width = 65
            self.height = 35
            self.y = GROUND_Y - self.height
            self.color = (230, 110, 40)
        elif kind == "double":
            self.width = 85
            self.height = 45
            self.y = GROUND_Y - self.height
            self.color = (200, 40, 90)
        else:  # Low flying drone (must NOT jump into it, or must clear it cleanly)
            self.width = 40
            self.height = 30
            self.y = GROUND_Y - 68  # Flies right at head height if jumping early!
            self.color = (180, 70, 230)

    def update(self, speed):
        self.x -= speed

def next_generation(population):
    population.sort(key=lambda a: a.fitness, reverse=True)
    best_fitness = population[0].fitness

    # Elitism: Keep top 15%
    survivors = population[:int(POP_SIZE * 0.15)]
    new_pop = [Agent(s.w1.copy(), s.w2.copy()) for s in survivors]

    # Breed & mutate rest
    while len(new_pop) < POP_SIZE:
        parent = random.choice(survivors)
        new_pop.append(parent.mutate())

    return new_pop, best_fitness

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Hardcore Generational RL - Obstacle Course")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    population = [Agent() for _ in range(POP_SIZE)]
    obstacles = [Obstacle(WIDTH + 50)]
    generation = 1
    high_score = 0
    speed_multiplier = 1
    base_speed = 8.0
    distance_traveled = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    speed_multiplier = min(20, speed_multiplier + 1)
                elif event.key == pygame.K_DOWN:
                    speed_multiplier = max(1, speed_multiplier - 1)

        for _ in range(speed_multiplier):
            distance_traveled += 1
            current_speed = base_speed + (distance_traveled / 400.0)  # Gets faster over time!

            # Tighter, unpredictable spacing
            min_gap = int(210 + current_speed * 8)
            if obstacles[-1].x < WIDTH - random.randint(min_gap, min_gap + 180):
                obstacles.append(Obstacle(WIDTH + 50))

            for obs in obstacles:
                obs.update(current_speed)
            if obstacles[0].x + obstacles[0].width < 0:
                obstacles.pop(0)

            next_obs = next((o for o in obstacles if o.x + o.width >= 100), None)

            alive_count = 0
            for agent in population:
                if not agent.alive:
                    continue
                agent.update(next_obs, current_speed)

                agent_rect = pygame.Rect(agent.x, agent.y, 30, 30)
                for obs in obstacles:
                    obs_rect = pygame.Rect(obs.x, obs.y, obs.width, obs.height)
                    if agent_rect.colliderect(obs_rect):
                        agent.alive = False
                        break

                if agent.alive:
                    alive_count += 1

            if alive_count == 0:
                population, last_best = next_generation(population)
                high_score = max(high_score, last_best)
                obstacles = [Obstacle(WIDTH + 50)]
                distance_traveled = 0
                generation += 1

        # --- Render ---
        screen.fill((22, 24, 30))
        pygame.draw.line(screen, (180, 180, 190), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)

        for obs in obstacles:
            pygame.draw.rect(screen, obs.color, (obs.x, obs.y, obs.width, obs.height))

        for agent in population:
            if agent.alive:
                pygame.draw.rect(screen, agent.color, (agent.x, agent.y, 30, 30))

        stats = [
            f"Generation: {generation}",
            f"Alive: {sum(a.alive for a in population)} / {POP_SIZE}",
            f"Best Fitness: {int(high_score)}",
            f"Game Speed: {round(base_speed + distance_traveled / 400.0, 1)}",
            f"Sim Speed: {speed_multiplier}x (UP/DOWN arrows)"
        ]
        for i, text in enumerate(stats):
            surface = font.render(text, True, (240, 240, 240))
            screen.blit(surface, (15, 15 + i * 24))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
