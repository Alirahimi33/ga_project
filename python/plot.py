import csv

generations = []
fitnesses = []

try:
    with open("convergence.csv", mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            generations.append(int(row["Generation"]))
            fitnesses.append(float(row["BestFitness"]))

    print("\n--- GA CONVERGENCE PROGRESS REPORT ---")
    print(f"Initial Fitness (Gen 0): {fitnesses[0]:.4f}")
    print(f"Final Fitness   (Gen {generations[-1]}): {fitnesses[-1]:.4f}")
    print("---------------------------------------")
    
    # ASCII Chart Representation for Termux
    max_fit = max(fitnesses)
    min_fit = min(fitnesses)
    chart_height = 10
    
    print("\nConvergence ASCII Trend:")
    for h in range(chart_height, -1, -1):
        threshold = min_fit + (max_fit - min_fit) * (h / chart_height)
        line = f"{threshold:6.2f} |"
        for f in fitnesses[::max(1, len(fitnesses)//40)]: # Sample points for compact view
            line += " *" if f >= threshold else "  "
        print(line)
    print("       +" + "-" * 80)
    print("         Gen 0 ---------------------------> Gen Max\n")

except Exception as e:
    print(f"Error reading log file: {e}")
