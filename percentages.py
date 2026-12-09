import random


def run_picker():
  print("Weighted Picker Initialized.")
  print("Type 'exit' at any time to stop.\n")

  while True:
    user_input = input("Enter goal percentage (0-100): ").strip()

    if user_input.lower() == "exit":
      print("Exiting picker.")
      break

    try:
      # Convert input to float to allow decimals
      percentage = float(user_input)

      if not (0 <= percentage <= 100):
        print("Please enter a number between 0 and 100.")
        continue

      # Pick randomly between 0.0 and 100.0
      roll = random.uniform(0, 100)

      # Determine outcome based directly on input weight
      if roll < percentage:
        print("-> Goal")
      else:
        print("-> No goal")

    except ValueError:
      print("Invalid input. Please enter a valid number.")


# Start the infinite loop
run_picker()
