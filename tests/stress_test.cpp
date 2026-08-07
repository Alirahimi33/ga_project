#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>

inline float fast_sin_vec(float x) {
    float x_norm = x - 6.2831853f * std::floor((x + 3.14159265f) * 0.15915494f);
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}

inline float fast_exp_vec(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

void run_stress_test(int popSize, int sampleCount, int generations) {
    std::cout << "\n-------------------------------------------------\n";
    std::cout << " Testing Load: Pop=" << popSize 
              << " | Samples=" << sampleCount 
              << " | Gens=" << generations << "\n";

    long long totalOps = (long long)popSize * sampleCount * generations;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    volatile float dummy = 0.0f;
    static const float sin_3_5 = fast_sin_vec(3.5f);

    for (int g = 0; g < generations; ++g) {
        for (int p = 0; p < popSize; ++p) {
            for (int s = 0; s < sampleCount; ++s) {
                float xVal = (p + s) * 0.0001f;
                float inner = (sin_3_5 * xVal) + fast_sin_vec(fast_exp_vec(xVal));
                dummy += fast_exp_vec(fast_sin_vec(inner * xVal));
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    double opsPerSec = totalOps / diff.count();
    
    std::cout << " -> Time Taken    : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << " -> Throughput    : " << std::setprecision(2) << opsPerSec / 1e6 << " Million Evaluations/Sec (MEPS)\n";
}

int main() {
    std::cout << "=================================================\n";
    std::cout << "     CURRENT ENGINE EXTREME STRESS TEST          \n";
    std::cout << "=================================================\n";

    // تست ۱: بار متوسط (حجم معمولی)
    run_stress_test(16384, 64, 50);

    // تست ۲: بار سنگین (۴ برابر)
    run_stress_test(65536, 128, 50);

    // تست ۳: مرز آستانه فوق‌سنگین (۱۶ برابر - ۲۶۲ هزار فرد!)
    run_stress_test(262144, 256, 20);

    std::cout << "=================================================\n";
    return 0;
}
