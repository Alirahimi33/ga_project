#include <iostream>
#include <cmath>
#include <chrono>
#include <vector>
#include <iomanip>

// ۱. توابع میان‌بر ۱-سیکلی (Fast-Math)
inline float fast_sin(float x) {
    float x_norm = std::fmod(x + 3.14159265f, 6.2831853f) - 3.14159265f;
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}

inline float fast_exp(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// ۲. فرمول تکامل‌یافته و کشف‌شده توسط GPU
inline float evolved_model(float x) {
    // فرمول کشف شده:
    // y = fast_exp(fast_sin(1.0 * (fast_sin(3.5) * x + fast_sin(fast_exp(x)))) * x)
    static const float const_sin_3_5 = fast_sin(3.5f); // محاسبه ثابت در پیش‌فرض
    
    float inner_term = (const_sin_3_5 * x) + fast_sin(fast_exp(x));
    return fast_exp(fast_sin(inner_term) * x);
}

// ۳. تابع ریاضی اصلی جهت مقایسه دقت
inline float ground_truth(float x) {
    return x * x + 2.5f * std::sin(x) - 1.2f;
}

int main() {
    std::cout << "=================================================\n";
    std::cout << "   TEST & BENCHMARK OF DISCOVERED FAST-MATH CODE  \n";
    std::cout << "=================================================\n\n";

    // --- الف) تست دقت (Accuracy Evaluation) ---
    std::cout << "[1] Evaluating Accuracy against Target Data:\n";
    std::cout << "-------------------------------------------------\n";
    std::cout << std::setw(10) << "X Input" 
              << std::setw(15) << "True Y" 
              << std::setw(15) << "Evolved Y" 
              << std::setw(15) << "Abs Error" << "\n";
    std::cout << "-------------------------------------------------\n";

    float total_error = 0.0f;
    int sample_count = 0;

    for (float x = -3.0f; x <= 3.0f; x += 0.6f) {
        float y_true = ground_truth(x);
        float y_pred = evolved_model(x);
        float err = std::abs(y_true - y_pred);
        
        total_error += err * err;
        sample_count++;

        std::cout << std::setw(10) << x 
                  << std::setw(15) << y_true 
                  << std::setw(15) << y_pred 
                  << std::setw(15) << err << "\n";
    }

    float mse = total_error / sample_count;
    std::cout << "-------------------------------------------------\n";
    std::cout << "  Mean Squared Error (MSE): " << mse << "\n\n";

    // --- ب) بنچمارک سرعت (Performance Benchmark) ---
    const int NUM_RUNS = 10000000; // ۱۰ میلیون بار محاسبه
    std::vector<float> test_inputs(1000);
    for (int i = 0; i < 1000; ++i) test_inputs[i] = (i - 500) * 0.01f;

    std::cout << "[2] Running Performance Benchmark (" << NUM_RUNS << " iterations):\n";

    // تست سرعت فرمول جدید
    volatile float dummy1 = 0.0f;
    auto start_fast = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_RUNS; ++i) {
        dummy1 += evolved_model(test_inputs[i % 1000]);
    }
    auto end_fast = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> fast_duration = end_fast - start_fast;

    // تست سرعت تابع استاندارد ریاضی C++
    volatile float dummy2 = 0.0f;
    auto start_std = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_RUNS; ++i) {
        float x = test_inputs[i % 1000];
        dummy2 += std::exp(std::sin(x) * x); // یک تابع محاسباتی استاندارد
    }
    auto end_std = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> std_duration = end_std - start_std;

    std::cout << "  -> Discovered Fast-Math Time : " << fast_duration.count() << " ms\n";
    std::cout << "  -> Standard C++ Math Time    : " << std_duration.count() << " ms\n";
    std::cout << "  -> Speedup Factor            : " << (std_duration.count() / fast_duration.count()) << "x faster!\n";
    std::cout << "=================================================\n";

    return 0;
}
