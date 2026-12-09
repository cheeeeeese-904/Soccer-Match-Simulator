import sys
import os
import time

# =====================================================================
# 🛠️ AUTOMATIC ENVIRONMENT REPAIR PATH INJECTOR
# Forces your script to find the fresh Python 3.11 libraries you installed
# =====================================================================
user_profile = os.environ.get("USERPROFILE", "C:\\Users\\Default")
py311_path = os.path.join(user_profile, "AppData\\Local\\Programs\\Python\\Python311\\Lib\\site-packages")

if os.path.exists(py311_path) and py311_path not in sys.path:
    sys.path.append(py311_path)

# =====================================================================
# 📚 REINFORCEMENT LEARNING CORE DEPENDENCIES
# =====================================================================
try:
    import cv2
    import numpy as np
    import gymnasium as gym
    from gymnasium import spaces
    import pyautogui
    import pydirectinput  # Simulates clean hardware key events for PC games
    import torch
    from stable_baselines3 import PPO
except ModuleNotFoundError as e:
    print(f"❌ Error importing libraries despite patch: {e}")
    print("Please verify that your Python 3.11 installation finished completely.")
    sys.exit(1)

# Configure PyAutoGUI safety features
pyautogui.FAILSAFE = True  # Drag your mouse to any corner of the screen to panic-abort training!

# =====================================================================
# 🎮 POLYTRACK CUSTOM GYMNASIUM ENVIRONMENT
# =====================================================================
class PolyTrackEnv(gym.Env):
    """A custom environment to handle screen capture and keyboard control for PolyTrack."""
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super(PolyTrackEnv, self).__init__()
        
        # 4 Discrete Control Actions: 
        # 0 = Forward (W), 1 = Steer Left (A), 2 = Steer Right (D), 3 = Brake/Reverse (S)
        self.action_space = spaces.Discrete(4)
        
        # Screen frame pipeline: Downsizings captured screen into 84x84 grayscale
        self.observation_space = spaces.Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)
        
        # Tracking states
        self.start_time = 0
        self.max_episode_seconds = 15  # Reset track if AI takes too long or gets stuck

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Clear out any stuck driving key inputs
        self._clear_all_inputs()
        
        # Tap 'R' to reload/reset the vehicle back onto the starting line
        pydirectinput.press('r')
        time.sleep(0.4)  # Small pause to allow the track loading animation to settle
        
        self.start_time = time.time()
        obs = self._get_screenshot()
        
        return obs, {}

    def step(self, action):
        # 1. Dispatch control keys down into the game window
        self._take_action(action)
        
        # Short wait to let physics simulate frames before snapshotting
        time.sleep(0.02)
        
        # 2. Extract state representation
        obs = self._get_screenshot()
        
        # 3. Handle termination criteria
        elapsed_time = time.time() - self.start_time
        terminated = False
        truncated = False
        
        if elapsed_time > self.max_episode_seconds:
            truncated = True  # Stop and reset due to timeout
            
        # 4. Formulate Reward Feedback Loop
        # Giving a flat reward for staying alive.
        # OPTIMIZATION TIP: Use a small OCR window over the speedometer text region 
        # to pull actual numbers and convert it into a speed-based reward factor!
        reward = 1.0 
        
        return obs, reward, terminated, truncated, {}

    def _get_screenshot(self):
        """Grabs a window block from your monitor and processes it for the CNN."""
        # 🚨 CONFIGURATION ALERT: Adjust these region bounds to fit your exact 
        # window coordinates: region=(X_start, Y_start, Width, Height)
        screen = pyautogui.screenshot(region=(0, 40, 1024, 768)) 
        
        # Convert desktop screenshot to array layout
        frame = np.array(screen)
        
        # Strip color channels down to a lightweight 1-channel grayscale matrix
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Resize to deep learning industry standard matrix size
        resized = cv2.resize(gray, (84, 84))
        
        # Expand channel layout dimension into (84, 84, 1)
        return np.expand_dims(resized, axis=-1)

    def _take_action(self, action):
        """Maps discrete actions directly onto keys."""
        self._clear_all_inputs()
            
        if action == 0: 
            pydirectinput.keyDown('w')
        elif action == 1: 
            pydirectinput.keyDown('w')
            pydirectinput.keyDown('a')
        elif action == 2: 
            pydirectinput.keyDown('w')
            pydirectinput.keyDown('d')
        elif action == 3: 
            pydirectinput.keyDown('s')

    def _clear_all_inputs(self):
        """Helper to unlock keys between computational frames."""
        for key in ['w', 'a', 's', 'd']:
            pydirectinput.keyUp(key)

    def close(self):
        self._clear_all_inputs()

# =====================================================================
# 🚀 INITIALIZE MODEL AND BEGIN REINFORCEMENT LEARNING PIPELINE
# =====================================================================
if __name__ == "__main__":
    print("✅ System Check: All frameworks connected and operational.")
    print("🤖 Preparing custom driving environment layer...")
    
    env = PolyTrackEnv()

    # Create model utilizing a Deep Convolutional Neural Network policy for computer vision
    model = PPO(
        "CnnPolicy", 
        env, 
        verbose=1, 
        learning_rate=0.0003,
        tensorboard_log="./polytrack_rl_logs/"
    )

    print("\n⚠️  WARNING: MOUSE AND KEYBOARD WILL NOW BE TAKEN OVER BY AI.")
    print("👉 Make sure your PolyTrack game window is open and focused on screen!")
    print("🚨 To EMERGENCY ABORT, sling your physical mouse hard into any edge/corner.")
    
    for i in range(5, 0, -1):
        print(f"Starting in {i} seconds...")
        time.sleep(1)

    try:
        # Start training the agent for 50,000 game steps
        model.learn(total_timesteps=50000)
        
        # Save our trained agent weights
        model.save("polytrack_driver_agent")
        print("💾 Success! Driver neural net saved as: polytrack_driver_agent.zip")
        
    except KeyboardInterrupt:
        print("\n🛑 Training paused and stopped manually via keyboard trigger.")
    finally:
        env.close()
