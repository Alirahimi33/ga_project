#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <random>
#include <sstream>
#include <omp.h>

inline float protected_div(float a, float b) { return a / std::sqrt(b * b + 1e-6f); }
inline float protected_log(float a) { return std::log(std::abs(a) + 1e-6f); }
inline float fast_sin(float x) {
    float x_norm = x - 6.2831853f * std::floor((x + 3.14159265f) * 0.15915494f);
    return x_norm * (1.0f - 0.166666f * x_norm * x_norm);
}
inline float fast_exp(float x) {
    x = std::clamp(x, -5.0f, 5.0f);
    float t = 1.0f + x * 0.25f;
    return t * t * t * t;
}

enum Opcode { OP_ADD = 0, OP_SUB, OP_MUL, OP_DIV, OP_LOG, OP_SIN, OP_EXP, OP_COND, OP_LOAD_CONST, OP_COUNT };

struct Instruction {
    uint8_t op;
    uint8_t dst;
    uint8_t src1;
    uint8_t src2;
    float const_val;
};

struct Individual {
    std::vector<Instruction> program;
    float fitness;
    float mse;
};

float evaluate_lgp(const std::vector<Instruction>& program, const std::vector<float>& inputs) {
    float R[8] = {0.0f};
    for (size_t i = 0; i < inputs.size() && i < 4; ++i) R[i] = inputs[i];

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
    return R[0];
}

// تابع استخراج فرمول متنی تمیز و هرس کدهای مرده (Intron Pruning)
std::string decode_lgp_program(const std::vector<Instruction>& program) {
    std::string R[8] = {"x0", "x1", "0", "0", "0", "0", "0", "0"};
    
    for (const auto& inst : program) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        std::stringstream ss_const;
        ss_const << std::fixed << std::setprecision(2) << inst.const_val;
        std::string c_str = ss_const.str();

        switch (inst.op) {
            case OP_ADD: R[d] = "(" + R[s1] + " + " + R[s2] + ")"; break;
            case OP_SUB: R[d] = "(" + R[s1] + " - " + R[s2] + ")"; break;
            case OP_MUL: R[d] = "(" + R[s1] + " * " + R[s2] + ")"; break;
            case OP_DIV: R[d] = "(" + R[s1] + " / " + R[s2] + ")"; break;
            case OP_LOG: R[d] = "log(" + R[s1] + ")"; break;
            case OP_SIN: R[d] = "sin(" + R[s1] + ")"; break;
            case OP_EXP: R[d] = "exp(" + R[s1] + ")"; break;
            case OP_COND: R[d] = "(" + R[s1] + " > 0 ? " + R[s2] + " : " + c_str + ")"; break;
            case OP_LOAD_CONST: R[d] = c_str; break;
        }
    }
    return R[0];
}

int main() {
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> op_dist(0, OP_COUNT - 1);
    std::uniform_int_distribution<int> reg_dist(0, 7);
    std::uniform_real_distribution<float> const_dist(-3.0f, 3.0f);

    const int POPULATION = 16384;
    const int PROGRAM_LENGTH = 32;
    const int GENERATIONS = 60;

    std::cout << "=================================================\n";
    std::cout << "   OPENMP PARALLEL LGP ENGINE + FORMULA DECODER  \n";
    std::cout << "=================================================\n";
    std::cout << " Population Size : " << POPULATION << " LGP Programs\n";
    std::cout << " CPU Threads     : " << omp_get_max_threads() << " OpenMP Threads\n";
    std::cout << "-------------------------------------------------\n\n";

    std::vector<std::vector<float>> inputs(50, std::vector<float>(2));
    std::vector<float> targets(50);
    for (int i = 0; i < 50; ++i) {
        float x0 = (i - 25) * 0.1f;
        float x1 = (i - 10) * 0.2f;
        inputs[i] = {x0, x1};
        targets[i] = protected_div(x0, x1 * x1 + 0.2f) + fast_sin(x0);
    }

    std::vector<Individual> pop(POPULATION);
    for (int p = 0; p < POPULATION; ++p) {
        pop[p].program.resize(PROGRAM_LENGTH);
        for (int i = 0; i < PROGRAM_LENGTH; ++i) {
            pop[p].program[i] = {
                (uint8_t)op_dist(rng), (uint8_t)reg_dist(rng),
                (uint8_t)reg_dist(rng), (uint8_t)reg_dist(rng),
                const_dist(rng)
            };
        }
    }

    std::cout << "Starting Parallel OpenMP Evolution...\n";
    auto start = std::chrono::high_resolution_clock::now();

    for (int g = 0; g < GENERATIONS; ++g) {
        
        // ۱. ارزیابی موازی افراد با OpenMP
        #pragma omp parallel for
        for (int p = 0; p < POPULATION; ++p) {
            float total_mse = 0.0f;
            for (size_t s = 0; s < inputs.size(); ++s) {
                float y_pred = evaluate_lgp(pop[p].program, inputs[s]);
                if (std::isnan(y_pred) || std::isinf(y_pred)) y_pred = 1e6f;
                float diff = y_pred - targets[s];
                total_mse += diff * diff;
            }
            pop[p].mse = total_mse / inputs.size();
            pop[p].fitness = pop[p].mse + (PROGRAM_LENGTH * 0.0001f);
        }

        std::sort(pop.begin(), pop.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        if (g % 10 == 0 || g == GENERATIONS - 1) {
            std::cout << " -> Gen " << std::setw(2) << g 
                      << " | Best MSE Loss: " << std::fixed << std::setprecision(6) << pop[0].mse << "\n";
        }

        // ۲. تکامل نسل بعد
        std::vector<Individual> next_pop(POPULATION);
        int elite_count = POPULATION * 0.1;
        for (int i = 0; i < elite_count; ++i) next_pop[i] = pop[i];

        std::uniform_int_distribution<int> elite_dist(0, elite_count - 1);
        std::uniform_int_distribution<int> split_dist(1, PROGRAM_LENGTH - 2);

        #pragma omp parallel for
        for (int i = elite_count; i < POPULATION; ++i) {
            unsigned int thread_seed = 1337 + g * POPULATION + i;
            std::mt19937 thread_rng(thread_seed);
            std::uniform_int_distribution<int> thread_op(0, OP_COUNT - 1);
            std::uniform_int_distribution<int> thread_reg(0, 7);
            std::uniform_real_distribution<float> thread_const(-3.0f, 3.0f);
            std::uniform_real_distribution<float> thread_prob(0.0f, 1.0f);

            int p1_idx = thread_seed % elite_count;
            int p2_idx = (thread_seed * 7) % elite_count;
            int split = 1 + (thread_seed % (PROGRAM_LENGTH - 2));

            Individual child;
            child.program.resize(PROGRAM_LENGTH);
            for (int j = 0; j < PROGRAM_LENGTH; ++j) {
                child.program[j] = (j < split) ? pop[p1_idx].program[j] : pop[p2_idx].program[j];
                if (thread_prob(thread_rng) < 0.15f) child.program[j].op = (uint8_t)thread_op(thread_rng);
                if (thread_prob(thread_rng) < 0.15f) child.program[j].dst = (uint8_t)thread_reg(thread_rng);
                if (thread_prob(thread_rng) < 0.15f) child.program[j].src1 = (uint8_t)thread_reg(thread_rng);
                if (thread_prob(thread_rng) < 0.15f) child.program[j].src2 = (uint8_t)thread_reg(thread_rng);
            }
            next_pop[i] = child;
        }
        pop = next_pop;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "-------------------------------------------------\n";
    std::cout << " ★ EVOLUTION COMPLETED IN RECORD TIME!\n";
    std::cout << "   Time Taken       : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << "   Best Final MSE   : " << std::setprecision(6) << pop[0].mse << "\n";
    std::cout << "-------------------------------------------------\n";
    std::cout << " ★ EXTRACTED DISCOVERED LGP FORMULA:\n";
    std::cout << "   y = " << decode_lgp_program(pop[0].program) << "\n";
    std::cout << "=================================================\n";

    return 0;
}
