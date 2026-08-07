import ctypes
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath("./python"))
try:
    from dedup import simplify_and_dedupe
except ImportError:
    def simplify_and_dedupe(sols): return sols

class Solution(ctypes.Structure):
    _fields_ = [
        ("complexity", ctypes.c_int),
        ("mse32", ctypes.c_float),
        ("mse64", ctypes.c_double),
        ("formula", ctypes.c_char * 256)
    ]

dataset_path = "./data/dataset.csv"
if not os.path.exists(dataset_path):
    print("[!] فایل dataset.csv یافت نشد، ایجاد داده‌های جدید...")
    np.random.seed(42)
    X = np.random.uniform(-3, 3, (300, 2))
    y = (X[:, 0]**2 + np.sin(X[:, 1])).reshape(-1, 1)
    np.savetxt(dataset_path, np.hstack([X, y]), delimiter=",", header="x0,x1,y", comments="")

data = np.loadtxt(dataset_path, delimiter=",", skiprows=1)
if data.ndim == 1: data = data.reshape(1, -1)
X = data[:, :-1].astype(np.float32)
y = data[:, -1].astype(np.float32)

lib_path = os.path.abspath("./build/libuns_engine_unified.so")
print(f"[+] بارگذاری کتابخانه یکپارچه: {lib_path}")
engine = ctypes.CDLL(lib_path)

engine.run_lgp.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(Solution)
]
engine.run_lgp.restype = ctypes.c_int

results = (Solution * 32)()
count = engine.run_lgp(
    X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    X.shape[0], X.shape[1], 500, 200, 4, results
)

parsed = [(results[i].complexity, results[i].mse32, results[i].mse64, results[i].formula.decode('utf-8')) for i in range(count)]
cleaned = simplify_and_dedupe(parsed)

print("\n=======================================================")
print("         UNIFIED ENGINE: PARETO OPTIMAL FORMULAS       ")
print("=======================================================")
for comp, mse32, mse64, form in cleaned:
    print(f"Complexity: {comp:<3} | MSE: {mse32:<10.6f} | Formula: y = {form}")

# رسم نمودار جدید
complexities = [s[0] for s in cleaned]
mses = [s[1] for s in cleaned]

plt.figure(figsize=(8, 5))
plt.plot(complexities, mses, 'bo--', linewidth=2, markersize=8, label='Unified Engine Pareto Front')
plt.title('Unified LGP (MCTS + Vulkan GPU + Physics)', fontsize=12)
plt.xlabel('Complexity', fontsize=10)
plt.ylabel('MSE Error', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.savefig("./artifacts/unified_pareto_front.png", dpi=150, bbox_inches='tight')
print("\n[✓] نمودار جدید در ./artifacts/unified_pareto_front.png ذخیره شد.")
