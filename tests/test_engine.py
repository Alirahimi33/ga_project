import ctypes
import os
import sys

# افزودن مسیر پایتون برای بارگذاری ماژول‌ها
sys.path.append(os.path.abspath("./python"))

try:
    from dedup import simplify_and_dedupe
except ImportError:
    def simplify_and_dedupe(sols): return sols

# ساختار نگاشت داده‌های C به Python
class Solution(ctypes.Structure):
    _fields_ = [
        ("complexity", ctypes.c_int),
        ("mse32", ctypes.c_float),
        ("mse64", ctypes.c_double),
        ("formula", ctypes.c_char * 256)
    ]

# بارگذاری کتابخانه کامپایل‌شده
lib_path = os.path.abspath("./build/libuns_engine.so")
if not os.path.exists(lib_path):
    print(f"Error: {lib_path} not found.")
    sys.exit(1)

engine = ctypes.CDLL(lib_path)

# آماده‌سازی امضای تابع C
if hasattr(engine, 'run_lgp'):
    engine.run_lgp.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(Solution)
    ]
    engine.run_lgp.restype = ctypes.c_int

print("--- Starting Clean LGP Symbolic Regression ---")
print("Samples: 200, Features: 2, Pop: 200, Gens: 50, Threads: 4\n")

# اجرای تابع موتور C++ در صورت وجود خروجی لایه C
max_solutions = 32
results = (Solution * max_solutions)()

if hasattr(engine, 'run_lgp'):
    import numpy as np
    np.random.seed(42)
    X = np.random.uniform(-3, 3, (200, 2)).astype(np.float32)
    y = (X[:, 0]**2 + X[:, 1]).astype(np.float32)

    count = engine.run_lgp(
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        200, 2, 200, 50, 4, results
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
    
    print(f"Optimization completed. Found {len(cleaned)} unique Pareto solutions:\n")
    print(f"{'Complexity':<12} | {'MSE (FP32)':<15} | {'MSE (FP64)':<15} | {'Formula'}")
    print("-" * 75)
    for comp, mse32, mse64, form in cleaned:
        print(f"{comp:<12} | {mse32:<15.6f} | {mse64:<15.6f} | y = {form}")
else:
    print("Engine library loaded successfully! Ready for production wrappers.")
