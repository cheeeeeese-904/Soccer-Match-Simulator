import random
import sys

def run_percentage_picker():
    print("=== WEIGHTED PERCENTAGE PICKER ===")
    print("Type 'exit' at any time to close the program.\n")
    
    while True:
        user_input = input("Enter the Goal Percentage (e.g., 6, 42, 55): ").strip()
        
        if user_input.lower() == 'exit':
            print("Closing picker. Good luck with your simulation!")
            break
            
        try:
            # Convert input to an integer
            goal_percent = int(user_input)
            
            if goal_percent < 0 or goal_percent > 100:
                print("⚠️ Please enter a number between 0 and 100.\n")
                continue
                
            # Generate a random roll from 1 to 100
            roll = random.randint(1, 100)
            
            print(f"-> Internal Roll: {roll} out of 100")
            
            # Check the weighted result
            if roll <= goal_percent:
                print("⚽ RESULT: GOAL!\n")
            else:
                print("❌ RESULT: MISS\n")
                
        except ValueError:
            print("⚠️ Invalid input. Please enter a valid whole number.\n")

if __name__ == "__main__":
    run_percentage_picker()
