#include <iostream>
#include <cmath>
#include <iomanip>
#include <algorithm>

// توابع میان‌بر ریاضی پردازنده گرافیکی
inline float fast_sin(float x) {
    float x_norm = std::fmod(x + 3.14159265f, 6.2831853f) - 3.14159265f;
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}

inline float fast_exp(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// فرمول واقعی کشف‌شده توسط الگوریتم ژنتیک GPU
inline float gpu_discovered_formula(float x) {
    // fast_sin(3.5) برابر است با یک عدد ثابت
    static const float sin_3_5 = fast_sin(3.5f); 
    
    float inner = (sin_3_5 * x) + fast_sin(fast_exp(x));
    return fast_exp(fast_sin(inner * x));
}

// تابع اصلی جهت مقایسه
inline float ground_truth(float x) {
    return x * x + 2.5f * std::sin(x) - 1.2f;
}

int main() {
    std::cout << "=================================================\n";
    std::cout << "  EVALUATION OF REAL DISCOVERED FORMULA FROM GPU \n";
    std::cout << "=================================================\n\n";

    std::cout << std::setw(10) << "X Input"
              << std::setw(15) << "True Y"
              << std::setw(15) << "Evolved Y"
              << std::setw(15) << "Abs Error" << "\n";
    std::cout << "-------------------------------------------------\n";

    float total_error = 0.0f;
    int count = 0;

    for (int i = -10; i <= 10; ++i) {
        float x = i * 0.3f;
        float y_true = ground_truth(x);
        float y_pred = gpu_discovered_formula(x);
        float err = std::abs(y_true - y_pred);

        total_error += err * err;
        count++;

        std::cout << std::setw(10) << x
                  << std::setw(15) << y_true
                  << std::setw(15) << y_pred
                  << std::setw(15) << err << "\n";
    }

    float mse = total_error / count;
    std::cout << "-------------------------------------------------\n";
    std::cout << "  Calculated Mean Squared Error (MSE): " << mse << "\n";
    std::cout << "=================================================\n";

    return 0;
}
