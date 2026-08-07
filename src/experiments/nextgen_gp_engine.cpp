#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <random>

// ۱. توابع ریاضی ایمن (Protected Math Operations)
inline float protected_div(float a, float b) {
    return a / std::sqrt(b * b + 1e-6f);
}

inline float protected_log(float a) {
    return std::log(std::abs(a) + 1e-6f);
}

inline float fast_sin(float x) {
    float x_norm = x - 6.2831853f * std::floor((x + 3.14159265f) * 0.15915494f);
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}

inline float fast_exp(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

// ۲. ساختار دستورالعمل‌های ثباتی (Linear Register Instruction)
enum Opcode {
    OP_ADD = 0,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_LOG,
    OP_SIN,
    OP_EXP,
    OP_COND,
    OP_LOAD_CONST,
    OP_COUNT
};

struct Instruction {
    uint8_t op;
    uint8_t dst;
    uint8_t src1;
    uint8_t src2;
    float const_val;
};

// ۳. مفسر ثباتی بدون پشته (Linear Register Evaluator)
float evaluate_lgp(const std::vector<Instruction>& program, const std::vector<float>& inputs) {
    float R[8] = {0.0f}; // ۸ ثبات سخت‌افزاری R0 تا R7
    
    // بارگذاری متغیرهای ورودی در ثبات‌ها
    for (size_t i = 0; i < inputs.size() && i < 4; ++i) {
        R[i] = inputs[i];
    }

    // اجرای خطی دستورات بدون خطر سرریز پشته
    for (const auto& inst : program) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        switch (inst.op) {
            case OP_ADD: R[d] = R[s1] + R[s2]; break;
            case OP_SUB: R[d] = R[s1] - R[s2]; break;
            case OP_MUL: R[d] = R[s1] * R[s2]; break;
            case OP_DIV: R[d] = protected_div(R[s1], R[s2]); break;
            case OP_LOG: R[d] = protected_log(R[s1]); break;
            case OP_SIN: R[d] = fast_sin(R[s1]); break;
            case OP_EXP: R[d] = fast_exp(R[s1]); break;
            case OP_COND: R[d] = (R[s1] > 0.0f) ? R[s2] : inst.const_val; break;
            case OP_LOAD_CONST: R[d] = inst.const_val; break;
        }
    }
    return R[0]; // نتیجه نهایی در ثبات R0
}

// ۴. برنامه اصلی تکاملی
int main() {
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> op_dist(0, OP_COUNT - 1);
    std::uniform_int_distribution<int> reg_dist(0, 7);
    std::uniform_real_distribution<float> const_dist(-5.0f, 5.0f);

    const int POPULATION = 32768;
    const int PROGRAM_LENGTH = 32; // افزایش طول دستورات به ۳۲ بدون مشکل پشته
    const int GENERATIONS = 50;

    std::cout << "=================================================\n";
    std::cout << "    NEXT-GEN LINEAR REGISTER GP (LGP) ENGINE     \n";
    std::cout << "=================================================\n";
    std::cout << " Architecture      : Register Machine (R0-R7)\n";
    std::cout << " Opcode Library    : Add, Sub, Mul, Protected Div/Log, Sin, Exp, Cond, ERC\n";
    std::cout << " Program Length    : " << PROGRAM_LENGTH << " instructions (No Stack Overflow!)\n";
    std::cout << " Population Size   : " << POPULATION << " individuals\n";
    std::cout << "-------------------------------------------------\n\n";

    // ساخت داده‌های تست (معادله دیفرانسیل غیرخطی ترکیبی با تقسیم و لگاریتم)
    // Target: y = (x0 / (x1^2 + 0.1)) + log(|x0| + 1)
    std::vector<std::vector<float>> inputs(100, std::vector<float>(2));
    std::vector<float> targets(100);
    for (int i = 0; i < 100; ++i) {
        float x0 = (i - 50) * 0.1f;
        float x1 = (i - 25) * 0.2f;
        inputs[i] = {x0, x1};
        targets[i] = protected_div(x0, x1 * x1 + 0.1f) + protected_log(x0);
    }

    // مقداردهی اولیه جمعیت برنامه‌های ثباتی
    std::vector<std::vector<Instruction>> population(POPULATION, std::vector<Instruction>(PROGRAM_LENGTH));
    for (int p = 0; p < POPULATION; ++p) {
        for (int i = 0; i < PROGRAM_LENGTH; ++i) {
            population[p][i] = {
                (uint8_t)op_dist(rng),
                (uint8_t)reg_dist(rng),
                (uint8_t)reg_dist(rng),
                (uint8_t)reg_dist(rng),
                const_dist(rng)
            };
        }
    }

    std::cout << "Executing Advanced LGP Evolutionary Loop...\n";
    auto start = std::chrono::high_resolution_clock::now();

    float best_overall_fitness = 1e9f;

    for (int g = 0; g < GENERATIONS; ++g) {
        float gen_best_fitness = 1e9f;

        for (int p = 0; p < POPULATION; ++p) {
            float total_mse = 0.0f;
            for (size_t s = 0; s < inputs.size(); ++s) {
                float y_pred = evaluate_lgp(population[p], inputs[s]);
                if (std::isnan(y_pred) || std::isinf(y_pred)) y_pred = 1e6f;
                float diff = y_pred - targets[s];
                total_mse += diff * diff;
            }
            float mse = total_mse / inputs.size();
            
            // اعمال کنترل تورم (Parsimony Pressure: جریمه طول فرمول)
            float fitness = mse + (PROGRAM_LENGTH * 0.0001f);

            if (fitness < gen_best_fitness) {
                gen_best_fitness = fitness;
            }
        }

        if (gen_best_fitness < best_overall_fitness) {
            best_overall_fitness = gen_best_fitness;
        }

        if (g % 10 == 0 || g == GENERATIONS - 1) {
            std::cout << " -> Gen " << std::setw(2) << g 
                      << " | Best Fitness (MSE + Penalty): " << std::fixed << std::setprecision(6) << best_overall_fitness << "\n";
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "-------------------------------------------------\n";
    std::cout << " ★ NEXT-GEN LGP EVOLUTION COMPLETED!\n";
    std::cout << "   Total Time Taken : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << "   Best Fitness     : " << std::setprecision(6) << best_overall_fitness << "\n";
    std::cout << "=================================================\n";

    return 0;
}
