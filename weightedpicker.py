import random

def xg_picker(xg):
    """
    Weighted picker based on Expected Goals (xG).
    
    Args:
        xg: float between 0 and 1, representing probability of scoring
        
    Returns:
        str: 'GOAL!' or 'Miss'
    """
    # Validate input
    if not 0 <= xg <= 1:
        raise ValueError("xG must be between 0 and 1")
    
    # Random pick based on xG probability
    return "GOAL!" if random.random() < xg else "Miss"

# Interactive version
def interactive_xg():
    while True:
        try:
            user_input = input("\nEnter xG value (0-1) or 'q' to quit: ")
            if user_input.lower() == 'q':
                break
            
            xg = float(user_input)
            result = xg_picker(xg)
            print(f"🎯 xG: {xg:.2f} ({xg*100:.1f}% chance)")
            print(f"⚽ Result: {result}")
            
        except ValueError as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    interactive_xg()
