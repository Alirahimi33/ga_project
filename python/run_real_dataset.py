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

# ۱. بررسی و بارگذاری داده‌های واقعی
dataset_path = "./data/dataset.csv"
if not os.path.exists(dataset_path):
    print("[!] فایل dataset.csv یافت نشد، در حال ایجاد داده‌های نمونه...")
    np.random.seed(42)
    X = np.random.uniform(-3, 3, (300, 2))
    y = (X[:, 0]**2 + np.sin(X[:, 1])).reshape(-1, 1)
    data = np.hstack([X, y])
    np.savetxt(dataset_path, data, delimiter=",", header="x0,x1,y", comments="")

print(f"[+] بارگذاری داده‌ها از: {dataset_path}")
try:
    data = np.loadtxt(dataset_path, delimiter=",", skiprows=1)
    if data.ndim == 1: data = data.reshape(1, -1)
    X = data[:, :-1].astype(np.float32)
    y = data[:, -1].astype(np.float32)
except Exception as e:
    print(f"[!] خطا در خواندن dataset.csv: {e}")
    sys.exit(1)

n_samples, n_features = X.shape
print(f"[✓] تعداد نمونه‌ها: {n_samples:,} | تعداد ویژگی‌ها: {n_features}")

# ۲. انتخاب بهترین کتابخانه محاسباتی (GPU یا CPU)
lib_path = os.path.abspath("./build/libuns_engine_vulkan.so")
if not os.path.exists(lib_path):
    lib_path = os.path.abspath("./build/libuns_engine.so")

print(f"[+] استفاده از هسته محاسباتی: {os.path.basename(lib_path)}")
engine = ctypes.CDLL(lib_path)

if hasattr(engine, 'run_lgp'):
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
        n_samples, n_features, 200, 100, 4, results
    )

    parsed = []
    for i in range(count):
        parsed.append((
            results[i].complexity,
            results[i].mse32,
            results[i].mse64,
            results[i].formula.decode('utf-8')
        ))

    cleaned = simplify_and_dedupe(parsed)

    print("\n=======================================================")
    print("             PARETO OPTIMAL MATHEMATICAL FORMULAS      ")
    print("=======================================================")
    print(f"{'Complexity':<12} | {'MSE (FP32)':<15} | {'Discovered Formula'}")
    print("-" * 65)
    for comp, mse32, mse64, form in cleaned:
        print(f"{comp:<12} | {mse32:<15.6f} | y = {form}")

    # ۳. رسم و ذخیره نمودار جبهه پارتو
    complexities = [s[0] for s in cleaned]
    mses = [s[1] for s in cleaned]

    plt.figure(figsize=(8, 5))
    plt.plot(complexities, mses, 'ro--', linewidth=2, markersize=8, label='Pareto Front')
    plt.title('LGP Symbolic Regression: Complexity vs MSE Error', fontsize=12)
    plt.xlabel('Model Complexity (Number of Ops)', fontsize=10)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plot_path = "./artifacts/pareto_frontier.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n[✓] نمودار جبهه پارتو در مسیر {plot_path} ذخیره شد.")
else:
    print("[!] تابع run_lgp یافت نشد.")
