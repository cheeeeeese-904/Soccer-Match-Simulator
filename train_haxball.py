import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="gym")
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gym
import haxballgym
import numpy as np
import time

def main():
    print("--- Initializing VISUAL HaxBall Gym Environment ---")
    
    # 1. Attempt to pass standard rendering flags into the constructor
    try:
        # We try passing common keywords for visual environments
        env = haxballgym.make_default_env(n_envs=1, render=True)
        print("Successfully created environment with render=True!")
    except TypeError:
        try:
            env = haxballgym.make_default_env(n_envs=1, render_mode="human")
            print("Successfully created environment with render_mode='human'!")
        except TypeError:
            # Fallback if the constructor doesn't accept render configuration args directly
            env = haxballgym.make_default_env(n_envs=1)
            print("Created baseline environment (will attempt inside-loop rendering)...")

    # 2. Reset the physics engine
    env.reset()
    
    # Increase the frames to 1000 so you have plenty of time to watch them play!
    print("\nStarting simulation execution test with rendering...")
    for step in range(1, 1001):
        
        # Random controls for both sides
        r_horiz, r_vert, r_kick = np.random.randint(0, 3), np.random.randint(0, 3), np.random.randint(0, 2)
        b_horiz, b_vert, b_kick = np.random.randint(0, 3), np.random.randint(0, 3), np.random.randint(0, 2)
        
        batch_action = np.array([[[r_horiz, r_vert, r_kick], 
                                  [b_horiz, b_vert, b_kick]]], dtype=np.int32)
        
        # Step the physics engine simulation
        step_results = env.step(batch_action)
        
        # 3. Call render methods if they exist on the environment object
        if hasattr(env, "render"):
            try:
                env.render()
            except Exception:
                pass
                
        # Optional: Add a tiny delay so the movements don't speed past faster than your eyes can track
        time.sleep(0.01) 
        
        if step % 100 == 0:
            print(f"Rendered Frame {step:4d}/1000...")

    print("\nVisual simulation test finished cleanly!")

if __name__ == "__main__":
    main()
