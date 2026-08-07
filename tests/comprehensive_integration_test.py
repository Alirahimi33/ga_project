import os
import ctypes
import numpy as np
import sys

sys.path.append(os.path.abspath("./python"))

def test_project():
    print("==================================================")
    print("     شروع تست جامع و یکپارچه‌سازی پروژه LGP      ")
    print("==================================================")
    
    # ۱. بررسی وجود کتابخانه مشترک
    lib_path = os.path.abspath("./build/libuns_engine_unified.so")
    assert os.path.exists(lib_path), f"کتابخانه مشترک یافت نشد: {lib_path}"
    print("[✓] بررسی کتابخانه کامپایل‌شده: موفق")
    
    # ۲. بررسی شیدر SPIR-V
    shader_path = os.path.abspath("./src/shaders/evaluate_super_vector.spv")
    assert os.path.exists(shader_path), f"شیدر SPIR-V یافت نشد: {shader_path}"
    print("[✓] بررسی شیدر برداری Vulkan: موفق")
    
    # ۳. بررسی فایل دیتاست
    dataset_path = "./data/dataset.csv"
    assert os.path.exists(dataset_path), f"فایل داده‌ها یافت نشد: {dataset_path}"
    print("[✓] بررسی فایل دیتاست: موفق")
    
    # ۴. بارگذاری کتابخانه و تست Ctypes
    class Solution(ctypes.Structure):
        _fields_ = [
            ("complexity", ctypes.c_int),
            ("mse32", ctypes.c_float),
            ("mse64", ctypes.c_double),
            ("formula", ctypes.c_char * 256)
        ]
        
    engine = ctypes.CDLL(lib_path)
    engine.run_lgp.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(Solution)
    ]
    engine.run_lgp.restype = ctypes.c_int
    print("[✓] بارگذاری و تنظیم توابع Ctypes: موفق")
    
    # ۵. اجرای تست محاسباتی موتور LGP
    data = np.loadtxt(dataset_path, delimiter=",", skiprows=1)
    if data.ndim == 1: data = data.reshape(1, -1)
    X = data[:, :-1].astype(np.float32)
    y = data[:, -1].astype(np.float32)
    
    results = (Solution * 32)()
    count = engine.run_lgp(
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        X.shape[0], X.shape[1], 100, 50, 4, results
    )
    assert count > 0, "موتور هیچ پاسخی برنگرداند!"
    print(f"[✓] اجرای موفق هسته LGP (تعداد فرمول‌های استخراج‌شده: {count}): موفق")
    
    # ۶. بررسی ماژول پاک‌سازی و حذف تکرار
    try:
        from dedup import simplify_and_dedupe
        parsed = [(results[i].complexity, results[i].mse32, results[i].mse64, results[i].formula.decode('utf-8')) for i in range(count)]
        cleaned = simplify_and_dedupe(parsed)
        print(f"[✓] ماژول پاک‌سازی و حذف تکرار (dedup.py): موفق (تعداد پس از فیلتر: {len(cleaned)})")
    except Exception as e:
        print(f"[!] خطا در ماژول dedup: {e}")
        raise e

    print("\n==================================================")
    print("      تمامی تست‌های یکپارچه‌سازی با موفقیت انجام شد!  ")
    print("==================================================")

if __name__ == "__main__":
    test_project()
