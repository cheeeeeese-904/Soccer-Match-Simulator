import random

def run_simulation():
    print("=========================================================================")
    print("🏆 FIFA WORLD CUP 2026: LIVE CHANCE xG SIMULATOR")
    print("=========================================================================\n")
    print("Instructions: Just type the xG value (e.g., '0.15' or '0.52').")
    print("The engine automatically simulates a GOAL or MISS using that exact math probability.")
    print("Type 'EXIT' to finish the match.\n")
    
    score = 0
    total_xg = 0.0
    chance_count = 0
    
    while True:
        user_input = input(f"Enter xG for Chance #{chance_count + 1} -> ").strip()
        if user_input.upper() == 'EXIT':
            break
            
        try:
            xg = float(user_input)
            if not (0.01 <= xg <= 1.0):
                print("❌ Invalid value. Enter a number between 0.01 and 1.0.")
                continue
                
            chance_count += 1
            total_xg = round(total_xg + xg, 2)
            
            # Categorize bracket instantly based on your number
            if 0.01 <= xg <= 0.10:
                bracket = "🎯 [SMALL CHANCE]"
            elif 0.11 <= xg <= 0.34:
                bracket = "📦 🟡 [MEDIUM CHANCE]"
            else:
                bracket = "🔥 [BIG CHANCE]"
                
            # Direct mathematical check using your exact input probability value
            is_goal = random.random() < xg
            
            if is_goal:
                outcome = "⚽ GOALLLLL!"
                score += 1
            else:
                outcome = "❌ MISS"
                
            print(f"\n[SIMULATION] Chance #{chance_count} — {bracket}")
            print(f"🎲 Probability: {xg*100:.1f}% | Outcome: {outcome}")
            print(f"📋 RUNNING SCORE: {score} Goals")
            print(f"📊 ACCUMULATED TEAM xG: {total_xg:.2f} xG\n")
            
        except ValueError:
            print("❌ Invalid input. Please enter a decimal number.")
            
    print(f"\n🏁 SIMULATION CONCLUDED!")
    print(f"🏆 TOTAL GOALS SCORED: {score}")
    print(f"📊 FINAL ACCUMULATED TEAM xG: {total_xg:.2f}")

if __name__ == '__main__':
    run_simulation()
