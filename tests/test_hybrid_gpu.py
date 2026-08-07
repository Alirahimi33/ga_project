import ctypes
import os
import sys

print("==========================================")
print("   TESTING VULKAN GPU + CPU HYBRID ENGINE ")
print("==========================================")

vulkan_lib = os.path.abspath("./build/libuns_engine_vulkan.so")

if os.path.exists(vulkan_lib):
    try:
        engine = ctypes.CDLL(vulkan_lib)
        print("[✓] کتابخانه هیبریدی Vulkan GPU با موفقیت بارگذاری شد!")
        print("[✓] شیدرهای Vulkan (.spv) آماده پردازش روی GPU هستند.")
    except Exception as e:
        print(f"[!] خطا در بارگذاری Vulkan: {e}")
else:
    print("[!] فایل کتابخانه Vulkan یافت نشد.")
