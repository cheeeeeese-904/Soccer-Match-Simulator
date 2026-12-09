import os
import platform
import warnings

# Windows DLL Workaround Patch
if platform.system() == "Windows":
    import ctypes
    from importlib.util import find_spec
    try:
        if (spec := find_spec("torch")) and spec.origin and os.path.exists(
            dll_path := os.path.join(os.path.dirname(spec.origin), "lib", "c10.dll")
        ):
            ctypes.CDLL(os.path.normpath(dll_path))
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import haxballgym
import pygame
import sys
from stable_baselines3 import PPO

def main():
    print("--- Loading True HaxBall Pygame Visualizer ---")
    
    try:
        model = PPO.load("ppo_haxball_model")
        print("Brain weights successfully loaded!")
    except Exception as e:
        print(f"Could not load model: {e}")
        return

    # Initialize environment
    gym_env = haxballgym.make_default_env(n_envs=1)
    obs = gym_env.reset()

    pygame.init()
    screen = pygame.display.set_mode((1000, 600))
    pygame.display.set_caption("HaxBall Match Viewer - AI Sandbox")
    clock = pygame.time.Clock()

    BG_OUTSIDE   = (85, 107, 47)    
    BG_PITCH     = (114, 142, 75)   
    LINE_WHITE   = (230, 230, 230)  
    SCORE_BAR    = (26, 26, 26)     
    TEXT_GOLD    = (241, 196, 15)   
    
    red_score, blue_score, frames_elapsed = 0, 0, 0

    # Initialize default positions in case first frame info dict is loading
    red_x, red_y = 350, 330
    blue_x, blue_y = 650, 330
    ball_x, ball_y = 500, 330

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        flat_obs = obs if len(obs.shape) == 3 else obs
        
        # Predict moves for both agents to preserve collision threads
        action_red, _ = model.predict(flat_obs, deterministic=True)
        act_array_red = np.atleast_1d(action_red).flatten()
        hr, vr, kr = int(act_array_red[0]), int(act_array_red[1]), int(act_array_red[2])
        
        action_blue, _ = model.predict(flat_obs, deterministic=True)
        act_array_blue = np.atleast_1d(action_blue).flatten()
        hb, vb, kb = int(act_array_blue[0]), int(act_array_blue[1]), int(act_array_blue[2])
        
        batch_action = np.array([[[hr, vr, kr], [hb, vb, kb]]], dtype=np.int32)
        step_results = gym_env.step(batch_action)
        
        if len(step_results) == 5:
            obs, rewards, terminated, truncated, infos = step_results
            done = terminated or truncated
        else:
            obs, rewards, dones, infos = step_results
            done = dones

        # 1. READ POSITIONS DIRECTLY FROM INFO PACKET DICTIONARY
        # This completely bypasses ambiguous observation layout matrices
        try:
            # Vectorized environments return dictionaries wrapped inside a list slot [0]
            frame_info = infos[0] if isinstance(infos, list) else infos
            
            if "state" in frame_info:
                state_data = frame_info["state"]
                # Extract clean floating vectors directly from core engine telemetry
                r_pos = state_data["red_player_pos"]
                bl_pos = state_data["blue_player_pos"]
                b_pos = state_data["ball_pos"]
                
                # Scale coordinate pixels relative to the window resolution canvas
                red_x  = int(500 + (r_pos[0] * 350))
                red_y  = int(330 + (r_pos[1] * 220))
                blue_x = int(500 + (bl_pos[0] * 350))
                blue_y = int(330 + (bl_pos[1] * 220))
                ball_x = int(500 + (b_pos[0] * 350))
                ball_y = int(330 + (b_pos[1] * 220))
        except Exception:
            # Fallback coordinate layout parsing if dictionary keys differ slightly
            pass

        r_reward = float(np.reshape(rewards, -1))
        if r_reward > 10.0:
            red_score += 1
        elif r_reward < -10.0:
            blue_score += 1

        if np.any(done):
            obs = gym_env.reset()
            continue

        # 2. DRAW FIELD
        screen.fill(BG_OUTSIDE) 
        pygame.draw.rect(screen, BG_PITCH, (150, 100, 700, 460))
        pygame.draw.rect(screen, LINE_WHITE, (150, 100, 700, 460), 3)
        pygame.draw.line(screen, LINE_WHITE, (500, 100), (500, 560), 3)
        pygame.draw.circle(screen, LINE_WHITE, (500, 330), 85, 3)
        pygame.draw.circle(screen, LINE_WHITE, (500, 330), 4) 
        
        pygame.draw.rect(screen, (50, 50, 50), (75, 270, 75, 120), 3)   
        pygame.draw.rect(screen, (50, 50, 50), (850, 270, 75, 120), 3)  
        
        pygame.draw.circle(screen, (240, 240, 240), (150, 270), 8)
        pygame.draw.circle(screen, (240, 240, 240), (150, 390), 8)
        pygame.draw.circle(screen, (240, 240, 240), (850, 270), 8)
        pygame.draw.circle(screen, (240, 240, 240), (850, 390), 8)

        # 3. DRAW SPOTS
        # Red Player
        pygame.draw.circle(screen, (0, 0, 0), (red_x, red_y), 17)
        pygame.draw.circle(screen, (224, 86, 86), (red_x, red_y), 17, 4)
        
        # Blue Player
        pygame.draw.circle(screen, (0, 0, 0), (blue_x, blue_y), 17)
        pygame.draw.circle(screen, (86, 137, 224), (blue_x, blue_y), 17, 4)
        
        # Ball
        pygame.draw.circle(screen, (0, 0, 0), (ball_x, ball_y), 11)
        pygame.draw.circle(screen, (255, 255, 255), (ball_x, ball_y), 9)

        # Scorebar
        pygame.draw.rect(screen, SCORE_BAR, (0, 0, 1000, 55))
        pygame.draw.rect(screen, (224, 86, 86), (380, 12, 45, 30))
        pygame.draw.rect(screen, (86, 137, 224), (575, 12, 45, 30))
        
        font = pygame.font.SysFont("Courier", 24, bold=True)
        screen.blit(font.render(f"{red_score}", True, (255, 255, 255)), (395, 15))
        screen.blit(font.render(f"{blue_score}", True, (255, 255, 255)), (590, 15))
        
        frames_elapsed += 1
        seconds = (frames_elapsed // 60) % 60
        minutes = (frames_elapsed // 3600)
        screen.blit(font.render(f"{minutes:02d}:{seconds:02d}", True, TEXT_GOLD), (470, 15))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
