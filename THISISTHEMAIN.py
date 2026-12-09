import math

def calculate_xg_matrix():
    print("=========================================================================")
    print("🎛️ INTERNATIONAL EXPERT xG PROBABILITY & MOMENTUM CALCULATOR")
    print("=========================================================================\n")
    print("Instructions: Enter your shot xG values separated by spaces.")
    print("Example input: 0.05 0.14 0.52 0.11\n")
    
    user_input = input("Enter Shot xG List -> ").strip()
    if not user_input:
        print("❌ No data entered.")
        return
        
    try:
        shots = [float(x) for x in user_input.split()]
        
        # Validate data bounds
        for xg in shots:
            if not (0.00 < xg <= 1.00):
                print(f"❌ Error: Value {xg} must be between 0.01 and 1.00.")
                return
                
        total_xg = sum(shots)
        num_shots = len(shots)
        
        # Calculate Poisson probability for scoring exactly 0 goals
        # P(X = k) = (lambda^k * e^-lambda) / k!
        prob_zero_goals = math.exp(-total_xg) * 100
        prob_at_least_one = 100 - prob_zero_goals
        
        # Calculate exact average conversion distribution matrix
        medium_chances = sum(1 for x in shots if 0.11 <= x <= 0.34)
        big_chances = sum(1 for x in shots if x >= 0.35)
        small_chances = num_shots - medium_chances - big_chances
        
        print("\n=========================================================================")
        print("📊 METRIC SUMMARY ANALYSIS")
        print("=========================================================================")
        print(f"🏁 Total Shots Registered: {num_shots}")
        print(f"📈 Cumulative Expected Goals (xG): {total_xg:.2f}")
        print(f"🎯 Small Chances (<0.11 xG): {small_chances}")
        print(f"📦 Medium Chances (0.11-0.34 xG): {medium_chances}")
        print(f"🔥 Big Chances (>=0.35 xG): {big_chances}")
        print("-------------------------------------------------------------------------")
        print(f"🎲 Probability of Scoring 0 Goals: {prob_zero_goals:.1f}%")
        print(f"⚽ Probability of Scoring 1+ Goals: {prob_at_least_one:.1f}%")
        print(f"🧮 Mathematically Expected Goals (Round): {round(total_xg)}")
        print("=========================================================================")

    except ValueError:
        print("❌ Parsing error. Please ensure all values are decimal numbers.")

if __name__ == '__main__':
    calculate_xg_matrix()
