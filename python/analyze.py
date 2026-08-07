import json, sys, os

def analyze():
    path = sys.argv[1] if len(sys.argv) > 1 else "convergence.json"
    if not os.path.exists(path):
        path = "build/convergence.json"
    if not os.path.exists(path):
        print("[-] convergence.json not found.")
        return

    with open(path) as f:
        data = json.load(f)

    best  = data.get("best_error", 0)
    gens  = len(data.get("error_log", []))
    lBest = data.get("error_log", [])

    print("\n======= Master Hybrid GA Results =======")
    print(f"  Generations: {gens}")
    print(f"  Best Loss  : {best:.6f}")

    if lBest:
        print(f"  Initial Loss: {lBest[0]:.4f}")
        improvement = ((lBest[0] - lBest[-1]) / max(lBest[0], 1e-12)) * 100
        print(f"  Improvement : {improvement:.1f}%")

    if lBest and len(lBest) > 1:
        mn, mx = min(lBest), max(lBest)
        H = 8
        print("\n  Convergence Chart (ASCII):")
        for row in range(H, -1, -1):
            thr = mn + (mx - mn) * (row / H) if mx > mn else mn
            line = f"  {thr:10.4f} |"
            step = max(1, len(lBest) // 50)
            for v in lBest[::step]:
                line += " *" if v <= thr else "  "
            print(line)
        print("  " + "-" * 12 + "+" + "-" * 52)
        print(f"           0 Gen{len(lBest):>40}Gen")

    print("")

if __name__ == "__main__":
    analyze()
