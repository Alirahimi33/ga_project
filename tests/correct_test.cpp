#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>

// توابع ریاضی سریع
inline float fast_sin(float x) {
    float x_norm = std::fmod(x + 3.14159265f, 6.2831853f) - 3.14159265f;
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}

inline float fast_exp(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// ژن‌های برنده کشف‌شده در Trial 1 نسل 119
const std::vector<int> BEST_GENES = {6, 5, 0, 1, 2, 3, 5, 4, 6, 0, 5, 3, 5, 4, 6, 0};

// اجرای دقیق ماشین پشته‌ای GPU در C++
float evaluate_stack(const std::vector<int>& opcodes, float xVal) {
    float stack[16];
    int stackPtr = 0;

    for (int op : opcodes) {
        if (op == 0) { // Push X
            if (stackPtr < 16) stack[stackPtr++] = xVal;
        } else if (op == 1) { // Push 1.0
            if (stackPtr < 16) stack[stackPtr++] = 1.0f;
        } else if (op == 2) { // Push 2.5
            if (stackPtr < 16) stack[stackPtr++] = 2.5f;
        } else if (op == 3) { // ADD (+)
            if (stackPtr >= 2) {
                float b = stack[--stackPtr];
                float a = stack[--stackPtr];
                stack[stackPtr++] = a + b;
            }
        } else if (op == 4) { // MUL (*)
            if (stackPtr >= 2) {
                float b = stack[--stackPtr];
                float a = stack[--stackPtr];
                stack[stackPtr++] = a * b;
            }
        } else if (op == 5) { // FAST_SIN
            if (stackPtr >= 1) {
                float a = stack[stackPtr - 1];
                stack[stackPtr - 1] = fast_sin(a);
            }
        } else if (op == 6) { // FAST_EXP
            if (stackPtr >= 1) {
                float a = stack[stackPtr - 1];
                stack[stackPtr - 1] = fast_exp(a);
            }
        } else if (op == 7) { // SQR (x^2)
            if (stackPtr >= 1) {
                float a = stack[stackPtr - 1];
                stack[stackPtr - 1] = a * a;
            }
        }
    }
    float yPred = (stackPtr > 0) ? stack[stackPtr - 1] : 0.0f;
    if (std::isnan(yPred) || std::isinf(yPred)) yPred = 1e6f;
    return yPred;
}

// تابع هدف واقعی
float ground_truth(float x) {
    return x * x + 2.5f * std::sin(x) - 1.2f;
}

int main() {
    std::cout << "=================================================\n";
    std::cout << "   EXACT GPU STACK EVALUATION TEST (C++ CPU)     \n";
    std::cout << "=================================================\n\n";

    std::cout << std::setw(10) << "X Input"
              << std::setw(15) << "True Y"
              << std::setw(15) << "GPU Evolved Y"
              << std::setw(15) << "Abs Error" << "\n";
    std::cout << "-------------------------------------------------\n";

    float total_error = 0.0f;
    int count = 0;

    for (int i = -10; i <= 10; ++i) {
        float x = i * 0.3f;
        float y_true = ground_truth(x);
        float y_pred = evaluate_stack(BEST_GENES, x);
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
    std::cout << "  Exact MSE Error: " << mse << "\n";
    std::cout << "=================================================\n";

    return 0;
}
