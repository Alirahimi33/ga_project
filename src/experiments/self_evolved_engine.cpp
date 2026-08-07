#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>

// جلوگیری از حذف کد توسط کامپایلر با volatile
volatile float g_sink = 0.0f;

// ۱. موتور قدیمی (Dynamic Stack Machine)
float run_legacy_engine_kernel(int populationSize, int samples) {
    float dummy = 0.0f;
    for (int p = 0; p < populationSize; ++p) {
        float stack[16];
        int ptr = 0;
        for (int s = 0; s < samples; ++s) {
            float xVal = s * 0.1f;
            // شبیه‌سازی پشته و شرط‌های ۵ گانه
            stack[ptr++] = xVal;
            stack[ptr++] = 1.0f;
            stack[ptr++] = 2.5f;
            float b1 = stack[--ptr]; float a1 = stack[--ptr];
            stack[ptr++] = a1 + b1;
            
            float b2 = stack[--ptr]; float a2 = stack[--ptr];
            stack[ptr++] = a2 * b2;
            
            dummy += stack[--ptr];
        }
    }
    return dummy;
}

// ۲. توابع سریع بدون fmod کند
inline float fast_sin_cpu(float x) {
    // کاهش محدوده بدون فراخوانی fmod برای سرعت بالا روی CPU
    while (x > 3.14159265f) x -= 6.2831853f;
    while (x < -3.14159265f) x += 6.2831853f;
    return x * (1.0f - 0.166666f * x * x);
}

inline float fast_exp_cpu(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// موتور بهینه‌شده و خود-تکامل‌یافته
float run_self_evolved_engine_kernel(int populationSize, int samples) {
    float dummy = 0.0f;
    static const float sin_3_5 = fast_sin_cpu(3.5f);

    for (int p = 0; p < populationSize; ++p) {
        for (int s = 0; s < samples; ++s) {
            float xVal = s * 0.1f;
            // فرمول تکامل‌یافته
            float inner = (sin_3_5 * xVal) + fast_sin_cpu(fast_exp_cpu(xVal));
            dummy += fast_exp_cpu(fast_sin_cpu(inner * xVal));
        }
    }
    return dummy;
}

int main() {
    const int POPULATION = 16384;
    const int GENERATIONS = 120;
    const int SAMPLES = 21;

    std::cout << "=================================================\n";
    std::cout << "    CORRECTED SELF-EVOLVED ENGINE BENCHMARK      \n";
    std::cout << "=================================================\n";
    std::cout << " Population Size  : " << POPULATION << "\n";
    std::cout << " Generations      : " << GENERATIONS << "\n";
    std::cout << " Total Evaluations: " << (long long)POPULATION * GENERATIONS * SAMPLES << " ops\n";
    std::cout << "-------------------------------------------------\n\n";

    // تست موتور قدیمی (Dynamic Stack)
    std::cout << "[1] Benchmarking Legacy Dynamic Stack Engine...\n";
    auto start1 = std::chrono::high_resolution_clock::now();
    for (int g = 0; g < GENERATIONS; ++g) {
        g_sink += run_legacy_engine_kernel(POPULATION, SAMPLES);
    }
    auto end1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> legacy_time = end1 - start1;
    std::cout << " -> Legacy Engine Time : " << legacy_time.count() << " ms\n\n";

    // تست موتور جدید (Self-Evolved Injected Kernel)
    std::cout << "[2] Benchmarking Self-Evolved Injected Engine...\n";
    auto start2 = std::chrono::high_resolution_clock::now();
    for (int g = 0; g < GENERATIONS; ++g) {
        g_sink += run_self_evolved_engine_kernel(POPULATION, SAMPLES);
    }
    auto end2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> evolved_time = end2 - start2;
    std::cout << " -> Self-Evolved Engine Time: " << evolved_time.count() << " ms\n\n";

    // محاسبه نتیجه واقعی
    double speedup = legacy_time.count() / evolved_time.count();
    std::cout << "=================================================\n";
    std::cout << " ★ REAL PERFORMANCE BOOST RESULT:\n";
    std::cout << "   Legacy Time      : " << legacy_time.count() << " ms\n";
    std::cout << "   Self-Evolved Time: " << evolved_time.count() << " ms\n";
    std::cout << "   Actual Speedup   : " << std::fixed << std::setprecision(2) << speedup << "x FASTER!\n";
    std::cout << "=================================================\n";

    return 0;
}
