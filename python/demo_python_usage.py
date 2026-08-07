import numpy as np
from uns_engine import SymbolicRegressor

print("=== Running UNS-Engine Production Python Test ===")

# قانون سوم کپلر T^2 = k * r^3 -> T = sqrt(0.0387 * r^3)
np.random.seed(42)
r = np.linspace(1.0, 10.0, 100).reshape(-1, 1) # شعاع مدار
k = 0.0387
T_clean = np.sqrt(k * (r**3)) # دوره تناوب چرخش
noise = np.random.normal(0, 0.01, size=T_clean.shape)
T_noisy = T_clean + noise

print(f"Dataset Created: {r.shape[0]} Planetary Orbital Samples")
print("Target Law to Discover: Kepler's 3rd Law T = sqrt(0.0387 * r^3)")

regressor = SymbolicRegressor(population_size=16384, generations=60, num_threads=8)
regressor.fit(r, T_noisy)

regressor.print_pareto_spectrum()
