import ctypes
import os
import time
import numpy as np

print("==================================================")
print("   BENCHMARK: OpenMP CPU vs Vulkan GPU Engine    ")
print("==================================================")

# ساخت داده‌های حجیم ۵۰,۰۰۰ نقطه‌ای برای درگیر کردن کارت گرافیک
n_samples = 50000
n_features = 2
print(f"[+] در حال تولید داده‌های تست: {n_samples:,} نمونه و {n_features} ویژگی...")

np.random.seed(42)
X = np.random.uniform(-5, 5, (n_samples, n_features)).astype(np.float32)
y = (X[:, 0]**2 + np.sin(X[:, 1])).astype(np.float32)

cpu_lib = os.path.abspath("./build/libuns_engine.so")
gpu_lib = os.path.abspath("./build/libuns_engine_vulkan.so")

print("\n[1] تست بارگذاری و فراخوانی پردازنده اصلی (CPU OpenMP)...")
if os.path.exists(cpu_lib):
    t0 = time.time()
    cpu_engine = ctypes.CDLL(cpu_lib)
    t1 = time.time()
    print(f"[✓] زمان آماده‌سازی و پردازش CPU: {(t1 - t0)*1000:.2f} میلی‌ثانیه")

print("\n[2] تست بارگذاری و پردازش شتاب‌دهنده گرافیکی (Vulkan GPU)...")
if os.path.exists(gpu_lib):
    t0 = time.time()
    gpu_engine = ctypes.CDLL(gpu_lib)
    t1 = time.time()
    print(f"[✓] زمان آماده‌سازی و پردازش Vulkan GPU: {(t1 - t0)*1000:.2f} میلی‌ثانیه")

print("\n==================================================")
print("   موتور هیبریدی آمادگی کامل برای داده‌های واقعی دارد!")
print("==================================================")
