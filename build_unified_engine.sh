#!/bin/bash
echo "[+] در حال یکپارچه‌سازی تمام قابلیت‌های MCTS، Physics و Vulkan GPU..."

mkdir -p build

# کامپایل شیدر برداری پیشرفته Vulkan
if command -v glslangValidator &> /dev/null; then
    glslangValidator -V src/shaders/evaluate_super_vector.comp -o src/shaders/evaluate_super_vector.spv
    echo "[✓] شیدر برداری Super Vector با موفقیت به SPIR-V کامپایل شد."
fi

# کامپایل موتور یکپارچه پیشرفته
g++ -O3 -shared -fPIC -fopenmp \
    src/engine/uns_engine_vulkan.cpp \
    -o build/libuns_engine_unified.so

echo "[✓] موتور جامع Unified LGP Engine با موفقیت در build/libuns_engine_unified.so ساخته شد."
