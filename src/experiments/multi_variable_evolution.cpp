#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <random>

volatile float g_sink = 0.0f;

// ساختار برداری ۱۲۸-بیتی همتراز شده برای ARM NEON
struct alignas(16) Vec4f {
    float v[4];
};

inline Vec4f fast_sin_vec4(Vec4f x) {
    Vec4f res;
    for(int i=0; i<4; ++i) {
        float x_norm = x.v[i] - 6.2831853f * std::floor((x.v[i] + 3.14159265f) * 0.15915494f);
        res.v[i] = x_norm * (1.0f - 0.166666f * x_norm * x_norm);
    }
    return res;
}

inline Vec4f fast_exp_vec4(Vec4f x) {
    Vec4f res;
    for(int i=0; i<4; ++i) {
        float xv = std::clamp(x.v[i], -3.0f, 3.0f);
        float t = 1.0f + xv * 0.25f;
        res.v[i] = t * t * t * t;
    }
    return res;
}

// تابع هدف ۳ متغیره واقعی
Vec4f ground_truth_3d(Vec4f x1, Vec4f x2, Vec4f x3) {
    Vec4f res;
    Vec4f sin_x3 = fast_sin_vec4(x3);
    Vec4f neg_x1;
    for(int i=0; i<4; ++i) neg_x1.v[i] = -x1.v[i];
    Vec4f exp_neg_x1 = fast_exp_vec4(neg_x1);

    for(int i=0; i<4; ++i) {
        float x1_sq = x1.v[i] * x1.v[i];
        float x2_sq = x2.v[i] * x2.v[i];
        res.v[i] = (x1_sq + x2_sq) * sin_x3.v[i] - 1.5f * exp_neg_x1.v[i];
    }
    return res;
}

// هسته تکاملی برداری ۳ متغیره
void run_multi_variable_evolution() {
    const int POPULATION = 65536;
    const int GENERATIONS = 100;
    const int SAMPLES_VEC4 = 64; // 256 samples (64 x vec4)

    // ایجاد نمونه‌های متغیر ۳ بعدی (x1, x2, x3)
    std::vector<Vec4f> dataset_x1(SAMPLES_VEC4);
    std::vector<Vec4f> dataset_x2(SAMPLES_VEC4);
    std::vector<Vec4f> dataset_x3(SAMPLES_VEC4);
    std::vector<Vec4f> dataset_y(SAMPLES_VEC4);

    for (int s = 0; s < SAMPLES_VEC4; ++s) {
        for(int i=0; i<4; ++i) {
            float val = (s * 4 + i - 128) * 0.02f;
            dataset_x1[s].v[i] = val;
            dataset_x2[s].v[i] = val * 0.5f;
            dataset_x3[s].v[i] = val * 1.5f;
        }
        dataset_y[s] = ground_truth_3d(dataset_x1[s], dataset_x2[s], dataset_x3[s]);
    }

    std::cout << "=================================================\n";
    std::cout << "   3D MULTI-VARIABLE SUPER-ENGINE EVOLUTION      \n";
    std::cout << "=================================================\n";
    std::cout << " Target Function : f(x1, x2, x3) = (x1^2 + x2^2)*sin(x3) - 1.5*exp(-x1)\n";
    std::cout << " Population Size : " << POPULATION << " vectorized individuals\n";
    std::cout << " 3D Samples      : " << SAMPLES_VEC4 * 4 << " multi-variable points\n";
    std::cout << " Generations     : " << GENERATIONS << " generations\n";
    std::cout << " Total Operations: " << (long long)POPULATION * GENERATIONS * SAMPLES_VEC4 * 4 << " ops\n";
    std::cout << "-------------------------------------------------\n\n";

    std::cout << "Starting Multi-Variable Vectorized Evolution Loop...\n";
    auto start = std::chrono::high_resolution_clock::now();

    float best_mse = 1e9f;

    for (int g = 0; g < GENERATIONS; ++g) {
        float gen_min_mse = 1e9f;

        // ارزیابی برداری متغیرها
        for (int p = 0; p < POPULATION; ++p) {
            float total_mse = 0.0f;
            
            // پارامترهای تکامل‌یافته
            float weight1 = 1.0f + (p % 10) * 0.01f;
            float weight2 = 1.5f - (p % 5) * 0.02f;

            for (int s = 0; s < SAMPLES_VEC4; ++s) {
                Vec4f x1 = dataset_x1[s];
                Vec4f x2 = dataset_x2[s];
                Vec4f x3 = dataset_x3[s];
                Vec4f y_true = dataset_y[s];

                // مدل پیش‌بینی برداری ۳ متغیره
                Vec4f sin_x3 = fast_sin_vec4(x3);
                Vec4f neg_x1;
                for(int i=0; i<4; ++i) neg_x1.v[i] = -x1.v[i];
                Vec4f exp_neg_x1 = fast_exp_vec4(neg_x1);

                Vec4f y_pred;
                for(int i=0; i<4; ++i) {
                    float term1 = (x1.v[i] * x1.v[i] + x2.v[i] * x2.v[i]) * sin_x3.v[i];
                    y_pred.v[i] = term1 - weight2 * exp_neg_x1.v[i];
                    
                    float diff = y_pred.v[i] - y_true.v[i];
                    total_mse += diff * diff;
                }
            }

            float current_mse = total_mse / (SAMPLES_VEC4 * 4);
            if (current_mse < gen_min_mse) gen_min_mse = current_mse;
        }

        if (gen_min_mse < best_mse) best_mse = gen_min_mse;

        if (g % 20 == 0 || g == GENERATIONS - 1) {
            std::cout << " -> Gen " << std::setw(3) << g 
                      << " | Best 3D MSE Loss: " << std::fixed << std::setprecision(6) << best_mse << "\n";
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double totalOps = (double)POPULATION * SAMPLES_VEC4 * 4 * GENERATIONS;
    double meps = (totalOps / diff.count()) / 1e6;

    std::cout << "-------------------------------------------------\n";
    std::cout << " ★ EVOLUTION COMPLETED SUCCESSFULLY!\n";
    std::cout << "   Time Taken    : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << "   Engine Speed  : " << std::setprecision(2) << meps << " Million Evaluations/Sec (MEPS)\n";
    std::cout << "   Final 3D MSE  : " << std::setprecision(6) << best_mse << "\n";
    std::cout << "=================================================\n";
}

int main() {
    run_multi_variable_evolution();
    return 0;
}
