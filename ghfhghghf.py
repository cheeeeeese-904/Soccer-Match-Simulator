import random
import sys

def run_probability_roller():
    print("=========================================================================")
    print("🎲 INTERACTIVE xG PROBABILITY ROLLER (GOAL OR MISS)")
    print("=========================================================================\n")
    print("Instructions: Just type a single xG decimal number (e.g., '0.15' or '0.52').")
    print("The system will immediately roll the dice and output a GOAL or a MISS.")
    print("Type 'EXIT' to close the program.\n")
    
    chance_count = 0
    
    while True:
        user_input = input(f"Enter xG for Shot #{chance_count + 1} -> ").strip()
        
        if user_input.upper() == 'EXIT':
            print("\n🏁 Program closed. Good luck with your simulations!")
            break
            
        try:
            xg = float(user_input)
            
            # Check numerical bounds layout
            if not (0.01 <= xg <= 1.00):
                print("❌ Invalid number. Please enter a value between 0.01 and 1.00.")
                continue
                
            chance_count += 1
            
            # The core mathematical percentage check
            # random.random() picks a decimal anywhere between 0.0000 and 1.0000
            dice_roll = random.random()
            
            print(f"\n🎯 Shot #{chance_count} registered with {xg * 100:.1f}% base chance.")
            print(f"🎲 Random Matrix Roll: {dice_roll:.4f}")
            
            if dice_roll < xg:
                print("⚽ RESULT: GOALLLLLLL!!!!!")
            else:
                print("❌ RESULT: MISS")
                
            print("-" * 73 + "\n")
            
        except ValueError:
            print("❌ Parsing error. Please type only a decimal number (like 0.35).")

if __name__ == '__main__':
    run_probability_roller()
