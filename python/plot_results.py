import json
import os

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

json_path = "convergence.json"
if not os.path.exists(json_path) and os.path.exists("build/convergence.json"):
    json_path = "build/convergence.json"

if os.path.exists(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    print("\n=================== FAST-MATH GPU SUMMARY ===================")
    print(f"  Invented Formula:  y = {data.get('invented_formula', 'N/A')}")
    print(f"  Best MSE Error:    {data.get('best_mse', 'N/A'):.6f}")
    print("=============================================================")

    if plt:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

        ax1.plot(data['error_log'], color='#17becf', linewidth=2)
        ax1.set_title('1-Cycle Fast-Math MSE Loss Drop')
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('MSE Error')
        ax1.grid(True)

        ax2.plot(data['cycle_log'], color='#bcbd22', linewidth=2)
        ax2.set_title('GPU Hardware Cycles Cost')
        ax2.set_xlabel('Generation')
        ax2.set_ylabel('Execution Cycles')
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig("snn_brain_plot.png")
        print("[+] Fast-Math GPU plots saved successfully to 'snn_brain_plot.png'!")
else:
    print(f"[!] {json_path} not found.")
