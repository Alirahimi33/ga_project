#include <iostream>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <algorithm>

volatile float g_sink = 0.0f;

inline float fast_sin_cpu(float x) {
    while (x > 3.14159265f) x -= 6.2831853f;
    while (x < -3.14159265f) x += 6.2831853f;
    return x * (1.0f - 0.166666f * x * x);
}

inline float fast_exp_cpu(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// ۱. اجرای فرمول با توابع Fast-Math تکامل‌یافته
float run_fast_math_kernel(int pop, int samples) {
    float dummy = 0.0f;
    static const float sin_3_5 = fast_sin_cpu(3.5f);
    for (int p = 0; p < pop; ++p) {
        for (int s = 0; s < samples; ++s) {
            float xVal = s * 0.1f;
            float inner = (sin_3_5 * xVal) + fast_sin_cpu(fast_exp_cpu(xVal));
            dummy += fast_exp_cpu(fast_sin_cpu(inner * xVal));
        }
    }
    return dummy;
}

// ۲. اجرای دقیق همان فرمول با توابع استاندارد ریاضی C++ (std::sin و std::exp)
float run_standard_std_math_kernel(int pop, int samples) {
    float dummy = 0.0f;
    static const float sin_3_5 = std::sin(3.5f);
    for (int p = 0; p < pop; ++p) {
        for (int s = 0; s < samples; ++s) {
            float xVal = s * 0.1f;
            float inner = (sin_3_5 * xVal) + std::sin(std::exp(xVal));
            dummy += std::exp(std::sin(inner * xVal));
        }
    }
    return dummy;
}

int main() {
    const int POPULATION = 16384;
    const int GENERATIONS = 120;
    const int SAMPLES = 21;

    std::cout << "=================================================\n";
    std::cout << "    REAL MATH BENCHMARK: FAST-MATH VS STD::MATH  \n";
    std::cout << "=================================================\n";
    std::cout << " Total Math Evaluations: 41,287,680 iterations\n";
    std::cout << "-------------------------------------------------\n\n";

    // ۱. تست ریاضی استاندارد C++
    std::cout << "[1] Standard C++ Math (std::sin & std::exp)...\n";
    auto start1 = std::chrono::high_resolution_clock::now();
    for (int g = 0; g < GENERATIONS; ++g) {
        g_sink += run_standard_std_math_kernel(POPULATION, SAMPLES);
    }
    auto end1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> std_time = end1 - start1;
    std::cout << " -> Standard C++ Math Time: " << std_time.count() << " ms\n\n";

    // ۲. تست فرمول Fast-Math تکامل‌یافته
    std::cout << "[2] Evolved Fast-Math Kernel...\n";
    auto start2 = std::chrono::high_resolution_clock::now();
    for (int g = 0; g < GENERATIONS; ++g) {
        g_sink += run_fast_math_kernel(POPULATION, SAMPLES);
    }
    auto end2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> fast_time = end2 - start2;
    std::cout << " -> Evolved Fast-Math Time: " << fast_time.count() << " ms\n\n";

    double speedup = std_time.count() / fast_time.count();
    std::cout << "=================================================\n";
    std::cout << " ★ REAL SPEEDUP BOOST:\n";
    std::cout << "   Evolved Fast-Math is " << std::fixed << std::setprecision(2) 
              << speedup << "x FASTER than Standard C++ Math!\n";
    std::cout << "=================================================\n";

    return 0;
}
