import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gym
from gym import spaces
import haxballgym
import numpy as np
from stable_baselines3 import PPO

# Custom Wrapper to make haxballgym perfectly compatible with Stable-Baselines3
class SB3HaxballWrapper(gym.Env):
    def __init__(self):
        super(SB3HaxballWrapper, self).__init__()
        # Initialize the underlying engine core
        self.env = haxballgym.make_default_env(n_envs=1)
        self.action_space = spaces.MultiDiscrete([3, 3, 2])
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2, 16), dtype=np.float32)

    def reset(self, seed=None, options=None):
        reset_output = self.env.reset()
        # Strip away outer batch layers if necessary: (1, 2, 16) -> (2, 16)
        obs = reset_output[0] if len(reset_output.shape) == 3 else reset_output
        
        # FIX THE UNPACK ERROR: Return a tuple of (obs, info_dict) matching Gymnasium
        return obs.astype(np.float32), {}

    def step(self, action):
        batch_action = np.array([[[action[0], action[1], action[2]], [0, 0, 0]]], dtype=np.int32)
        obs_batch, rewards, dones, infos = self.env.step(batch_action)[:4]
        
        # Strip batch layer: (1, 2, 16) -> (2, 16)
        obs = obs_batch[0] if len(obs_batch.shape) == 3 else obs_batch
        done = bool(np.any(dones))
        
        # --- CUSTOM TACTICAL REWARD SHAPING ---
        # Extract 2D coordinate positions from our (2, 16) observation matrix layout
        red_player_pos = obs[0, 0:2]
        ball_pos = obs[0, 4:6]
        opp_goal_pos = np.array([500.0, 0.0]) # Standard field center goal line reference
        
        # 1. Distance Calculations
        dist_to_ball = np.linalg.norm(red_player_pos - ball_pos)
        dist_ball_to_goal = np.linalg.norm(ball_pos - opp_goal_pos)
        
        # 2. Reward Scoring Multipliers
        chase_bonus = -0.01 * dist_to_ball                    # Reward running directly to the ball
        drive_bonus = -0.02 * dist_ball_to_goal               # Reward driving the ball towards their net
        scoring_bonus = 50.0 if float(np.mean(rewards)) > 0.5 else 0.0
        
        total_shaped_reward = chase_bonus + drive_bonus + scoring_bonus
        
        terminated = done
        truncated = False
        
        return obs.astype(np.float32), total_shaped_reward, terminated, truncated, {}

    def close(self):
        pass

def main():
    print("--- Initializing Tactical PPO Training Pipeline ---")
    env = SB3HaxballWrapper()
    
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        tensorboard_log="./haxball_tensorboard/"
    )
    
    # Run for 100,000 steps to build expert positioning abilities
    print("\nStarting learning iterations...")
    model.learn(total_timesteps=100000)
    model.save("ppo_haxball_model")
    print("\nAdvanced training completed successfully!")

if __name__ == "__main__":
    main()
