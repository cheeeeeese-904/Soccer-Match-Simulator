import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import ursinaxball
from ursinaxball import Game

def main():
    print("--- Opening Graphic HaxBall Game Window ---")
    
    # 1. Initialize the visual game manager
    game = Game()
    
    # 2. Boot the environment mechanics (this spawns the single internal Ursina instance)
    game.start()
    
    print("\nLaunching the visual interface window...")
    print("-> Click inside the window to lock your mouse pointer.")
    print("-> Close the gray window directly or press ESC to exit.")
    
    # 3. FIX: Fetch the internal Ursina app instance created by the renderer
    # and execute its global update loop to draw the textures!
    if hasattr(game, "renderer") and hasattr(game.renderer, "app"):
        game.renderer.app.run()
    else:
        print("Could not locate internal engine runner module.")

if __name__ == "__main__":
    main()
