#!/bin/bash
set -e

echo "[+] در حال ساخت ساختار استاندارد پوشه‌ها..."
mkdir -p src/engine src/experiments src/shaders python tests data artifacts build

echo "[+] انتقال کدهای شیدر Vulkan..."
mv *.comp *.spv src/shaders/ 2>/dev/null || true

echo "[+] انتقال داده‌ها و تنظیمات..."
mv dataset.csv corpus.txt config.json data/ 2>/dev/null || true

echo "[+] انتقال نمودارها و تصاویر خروجی..."
mv *.png artifacts/ 2>/dev/null || true

echo "[+] انتقال سورس‌کد اصلی موتور LGP..."
mv uns_engine_production.cpp src/engine/ 2>/dev/null || true

echo "[+] انتقال اسکریپت‌های تحلیلی پایتون..."
mv analyze.py demo_python_usage.py plot.py plot_results.py uns_engine.py python/ 2>/dev/null || true

echo "[+] انتقال تست پایتون..."
mv test_engine.py tests/ 2>/dev/null || true

echo "[+] انتقال تست‌ها و بنچمارک‌های C++..."
mv correct_test.cpp fair_benchmark.cpp real_formula_test.cpp stress_test.cpp \
   super_engine_benchmark.cpp test_hybrid.cpp test_model.cpp true_comparison.cpp \
   vulkan_compute_test.cpp vulkan_gpu_test.cpp main.cpp tests/ 2>/dev/null || true

echo "[+] انتقال نسخه‌های آزمایشی C++..."
mv *.cpp src/experiments/ 2>/dev/null || true

echo "[+] انتقال کتابخانه‌های مشترک (.so)..."
mv *.so build/ 2>/dev/null || true

echo "[+] انتقال فایل‌های باینری اجراپذیر..."
for bin in correct_test fair_benchmark ga_openmp ga_single hybrid_ga hybrid_ga_gpu \
           hybrid_ga_v2 hybrid_ga_vulkan industrial_lgp_engine lgp_clean_engine \
           mcts_supreme_engine multi_variable_evolution next_level_supreme_engine \
           nextgen_gp_engine peerless_unrivaled_engine real_formula_test real_lgp_engine \
           self_evolved_engine stress_test super_engine_benchmark supreme_uns_engine_v2 \
           supreme_uns_engine_v3 supreme_uns_engine_v3_fixed test_hybrid test_model \
           true_comparison uns_physics_master uns_physics_master_v5 uns_physics_master_v6 \
           uns_physics_master_v7 vulkan_compute_test vulkan_gpu_test; do
    if [ -f "$bin" ]; then
        mv "$bin" build/
    fi
done

echo "[+] به‌روزرسانی مسیر کتابخانه در تست پایتون..."
if [ -f "tests/test_engine.py" ]; then
    sed -i 's|./libuns_engine.so|./build/libuns_engine.so|g' tests/test_engine.py
fi

echo "=========================================="
echo "    پروژه با موفقیت سازمان‌دهی شد!         "
echo "=========================================="
ls -R -L -1 | grep -E ':$' | sed -e 's/:$//' -e 's/[^-][^\/]*\//--/g' -e 's/^/ /' -e 's/-/|/'
