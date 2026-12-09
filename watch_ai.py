import os
import platform
import warnings

# 1. WINDOWS DLL WORKAROUND PATCH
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
from ursinaxball import Game
from ursina import Entity, color, Vec3
from stable_baselines3 import PPO

def main():
    print("--- Loading Rendered AI Agent View ---")
    model = PPO.load("ppo_haxball_model")
    
    gym_env = haxballgym.make_default_env(n_envs=1)
    obs = gym_env.reset()

    game = Game()
    game.start()

    # 2. GENERATE MANUALLY OVERLAID VISUAL DISCS
    vis_red  = Entity(model='circle', color=color.red, scale=(0.8, 0.8), z=-5)
    vis_blue = Entity(model='circle', color=color.blue, scale=(0.8, 0.8), z=-5)
    vis_ball = Entity(model='circle', color=color.white, scale=(0.4, 0.4), z=-5)

    print("\nVisual Arena Active! Watching the AI play...")

    def update():
        nonlocal obs
        
        # 3. STRIP BATCH LAYER TO QUERY BRAIN
        # Shape conversion: (1, 2, 16) -> (2, 16)
        flat_obs = obs[0] if len(obs.shape) == 3 else obs
        
        action_red, _ = model.predict(flat_obs, deterministic=True)
        action_blue, _ = model.predict(flat_obs, deterministic=True)
        
        batch_action = np.array([[[action_red, action_red, action_red],
                                  [action_blue, action_blue, action_blue]]], dtype=np.int32)
        
        step_results = gym_env.step(batch_action)
        if len(step_results) == 5:
            obs, rewards, terminated, truncated, infos = step_results
            done = terminated or truncated
        else:
            obs, rewards, dones, infos = step_results
            done = dones
            
        if np.any(done):
            obs = gym_env.reset()
            return

        # 4. EXTRACT ROW SAMPLES FROM THE CLEANED FOOTPRINT
        # Pull player vectors from team array slices and apply scaling factor
        matrix = obs[0] if len(obs.shape) == 3 else obs
        
        # Red Team Player Coordinates
        rx = float(matrix[0, 0]) * 10.0
        ry = float(matrix[0, 1]) * 6.0
        
        # Blue Team Player Coordinates 
        bx = float(matrix[1, 0]) * 10.0
        by = float(matrix[1, 1]) * 6.0
        
        # Ball Coordinates (Extracted from the Red observation row metrics)
        ball_x = float(matrix[0, 4]) * 10.0
        ball_y = float(matrix[0, 5]) * 6.0
        
        # 5. ASSIGN POSITION VECTORS TO VISUAL DISCS EACH TICK
        vis_red.position  = Vec3(rx, ry, -5)
        vis_blue.position = Vec3(bx, by, -5)
        vis_ball.position = Vec3(ball_x, ball_y, -5)

    game.renderer.update = update
    game.renderer.app.run()

if __name__ == "__main__":
    main()
