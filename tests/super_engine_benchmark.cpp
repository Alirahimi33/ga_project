#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>

volatile float g_sink = 0.0f;

struct alignas(16) Vec4f {
    float v[4];
};

inline Vec4f fast_sin_vec4_cpu(Vec4f x) {
    Vec4f res;
    for(int i=0; i<4; ++i) {
        float x_norm = x.v[i] - 6.2831853f * std::floor((x.v[i] + 3.14159265f) * 0.15915494f);
        res.v[i] = x_norm * (1.0f - 0.166666f * x_norm * x_norm);
    }
    return res;
}

inline Vec4f fast_exp_vec4_cpu(Vec4f x) {
    Vec4f res;
    for(int i=0; i<4; ++i) {
        float xv = std::clamp(x.v[i], -5.0f, 5.0f);
        float t = 1.0f + xv * 0.25f;
        res.v[i] = t * t * t * t;
    }
    return res;
}

float run_super_vector_engine(int popSize, int samplesVec4) {
    float dummy = 0.0f;
    Vec4f sin_3_5 = fast_sin_vec4_cpu({3.5f, 3.5f, 3.5f, 3.5f});

    for (int p = 0; p < popSize; ++p) {
        for (int s = 0; s < samplesVec4; ++s) {
            Vec4f xVal = {(p+s)*0.0001f, (p+s)*0.0002f, (p+s)*0.0003f, (p+s)*0.0004f};

            Vec4f expX = fast_exp_vec4_cpu(xVal);
            Vec4f sinExpX = fast_sin_vec4_cpu(expX);

            Vec4f inner;
            for(int i=0; i<4; ++i) inner.v[i] = (sin_3_5.v[i] * xVal.v[i]) + sinExpX.v[i];

            Vec4f innerX;
            for(int i=0; i<4; ++i) innerX.v[i] = inner.v[i] * xVal.v[i];

            Vec4f sinInnerX = fast_sin_vec4_cpu(innerX);
            Vec4f res = fast_exp_vec4_cpu(sinInnerX);

            dummy += res.v[0] + res.v[1] + res.v[2] + res.v[3];
        }
    }
    return dummy;
}

int main() {
    const int POPULATION = 262144; // ۲۶۲ هزار فرد!
    const int SAMPLES_VEC4 = 64;   // ۲۵۶ نمونه (۶۴ بردار ۴تایی)
    const int GENERATIONS = 20;

    std::cout << "\n=================================================\n";
    std::cout << "   NEXT-GEN VECTORIZED ENGINE BOUNDARY TEST      \n";
    std::cout << "=================================================\n";
    std::cout << " Population Size   : " << POPULATION << " individuals\n";
    std::cout << " Data Samples      : " << SAMPLES_VEC4 * 4 << " samples\n";
    std::cout << " Total Operations  : " << (long long)POPULATION * SAMPLES_VEC4 * 4 * GENERATIONS << " ops\n";
    std::cout << "-------------------------------------------------\n\n";

    std::cout << "Executing Ultra-Heavy Load Evolution Test...\n";
    auto start = std::chrono::high_resolution_clock::now();

    for (int g = 0; g < GENERATIONS; ++g) {
        g_sink += run_super_vector_engine(POPULATION, SAMPLES_VEC4);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double totalOps = (double)POPULATION * SAMPLES_VEC4 * 4 * GENERATIONS;
    double meps = (totalOps / diff.count()) / 1e6;

    std::cout << " -> Time Taken    : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << " -> Engine Speed  : " << std::setprecision(2) << meps << " Million Evaluations/Sec (MEPS)\n";
    std::cout << "=================================================\n";

    return 0;
}
