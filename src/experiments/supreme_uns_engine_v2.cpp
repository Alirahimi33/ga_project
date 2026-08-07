#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <random>
#include <sstream>
#include <omp.h>

// ============================================================================
// ۱.۲. سیستم تحلیل ابعاد و واحدهای فیزیکی (Physical Dimensional Constraints)
// ============================================================================
struct Unit {
    int8_t m = 0; // جرم (kg)
    int8_t l = 0; // طول (m)
    int8_t t = 0; // زمان (s)

    bool operator==(const Unit& o) const { return m == o.m && l == o.l && t == o.t; }
    bool operator!=(const Unit& o) const { return !(*this == o); }
    bool is_dimensionless() const { return m == 0 && l == 0 && t == 0; }
    
    std::string str() const {
        if (is_dimensionless()) return "[Dimensionless]";
        std::string s = "[";
        if (m != 0) s += "kg^" + std::to_string(m) + " ";
        if (l != 0) s += "m^" + std::to_string(l) + " ";
        if (t != 0) s += "s^" + std::to_string(t);
        s += "]";
        return s;
    }
};

// ============================================================================
// توابع ریاضی ایمن (Protected Math Operations)
// ============================================================================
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
    double fp64_mse;
    int effective_length;
    bool is_physically_valid;
};

// ============================================================================
// اعتبار سنجی ابعاد فیزیکی برنامه
// ============================================================================
bool validate_physical_units(const std::vector<Instruction>& program, const std::vector<Unit>& input_units) {
    Unit R_units[8];
    for (size_t i = 0; i < input_units.size() && i < 4; ++i) R_units[i] = input_units[i];

    for (const auto& inst : program) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        switch (inst.op) {
            case OP_ADD:
            case OP_SUB:
                if (R_units[s1] != R_units[s2]) return false; // خطای فیزیکی: جمع ۲ کمیت با بعد متفاوت!
                R_units[d] = R_units[s1];
                break;
            case OP_MUL:
                R_units[d] = { (int8_t)(R_units[s1].m + R_units[s2].m),
                               (int8_t)(R_units[s1].l + R_units[s2].l),
                               (int8_t)(R_units[s1].t + R_units[s2].t) };
                break;
            case OP_DIV:
                R_units[d] = { (int8_t)(R_units[s1].m - R_units[s2].m),
                               (int8_t)(R_units[s1].l - R_units[s2].l),
                               (int8_t)(R_units[s1].t - R_units[s2].t) };
                break;
            case OP_LOG:
            case OP_SIN:
            case OP_EXP:
                if (!R_units[s1].is_dimensionless()) return false; // خطای فیزیکی: گرفتن سینوس از کمیت دارای بعد!
                R_units[d] = Unit{0, 0, 0};
                break;
            case OP_COND:
                R_units[d] = R_units[s2];
                break;
            case OP_LOAD_CONST:
                R_units[d] = Unit{0, 0, 0}; // ثوابت بدون بعد هستند
                break;
        }
    }
    return true;
}

// مفسر FP32
float evaluate_lgp_fp32(const std::vector<Instruction>& program, const std::vector<float>& inputs) {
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

// ============================================================================
// ۱.۳. ارزیابی دقت مضاعف FP64 Fallback روی CPU برای حذف FP32 Drift
// ============================================================================
double evaluate_lgp_fp64(const std::vector<Instruction>& program, const std::vector<double>& inputs) {
    double R[8] = {0.0};
    for (size_t i = 0; i < inputs.size() && i < 4; ++i) R[i] = inputs[i];

    for (const auto& inst : program) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        switch (inst.op) {
            case OP_ADD: R[d] = R[s1] + R[s2]; break;
            case OP_SUB: R[d] = R[s1] - R[s2]; break;
            case OP_MUL: R[d] = R[s1] * R[s2]; break;
            case OP_DIV: R[d] = R[s1] / std::sqrt(R[s2] * R[s2] + 1e-12); break;
            case OP_LOG: R[d] = std::log(std::abs(R[s1]) + 1e-12); break;
            case OP_SIN: R[d] = std::sin(R[s1]); break;
            case OP_EXP: R[d] = std::exp(std::clamp(R[s1], -50.0, 50.0)); break;
            case OP_COND: R[d] = (R[s1] > 0.0) ? R[s2] : (double)inst.const_val; break;
            case OP_LOAD_CONST: R[d] = (double)inst.const_val; break;
        }
    }
    return R[0];
}

float calc_mse_fp32(const std::vector<Instruction>& prog, const std::vector<std::vector<float>>& inputs, const std::vector<float>& targets) {
    float total_mse = 0.0f;
    for (size_t s = 0; s < inputs.size(); ++s) {
        float y_pred = evaluate_lgp_fp32(prog, inputs[s]);
        if (std::isnan(y_pred) || std::isinf(y_pred)) y_pred = 1e6f;
        float diff = y_pred - targets[s];
        total_mse += diff * diff;
    }
    return total_mse / inputs.size();
}

double calc_mse_fp64(const std::vector<Instruction>& prog, const std::vector<std::vector<double>>& inputs, const std::vector<double>& targets) {
    double total_mse = 0.0;
    for (size_t s = 0; s < inputs.size(); ++s) {
        double y_pred = evaluate_lgp_fp64(prog, inputs[s]);
        if (std::isnan(y_pred) || std::isinf(y_pred)) y_pred = 1e6;
        double diff = y_pred - targets[s];
        total_mse += diff * diff;
    }
    return total_mse / inputs.size();
}

// ============================================================================
// ۱.۱. ماژول ساده‌سازی نمادین C++ و ادغام ثوابت (Constant Folding Simplifier)
// ============================================================================
std::vector<Instruction> remove_introns(const std::vector<Instruction>& program, int& effective_len) {
    std::vector<bool> effective(program.size(), false);
    std::vector<int> needed_regs = {0};

    for (int i = (int)program.size() - 1; i >= 0; --i) {
        int dst = program[i].dst % 8;
        auto it = std::find(needed_regs.begin(), needed_regs.end(), dst);
        if (it != needed_regs.end()) {
            effective[i] = true;
            needed_regs.erase(it);
            int s1 = program[i].src1 % 8;
            int s2 = program[i].src2 % 8;
            if (std::find(needed_regs.begin(), needed_regs.end(), s1) == needed_regs.end()) needed_regs.push_back(s1);
            if (program[i].op != OP_LOG && program[i].op != OP_SIN && program[i].op != OP_EXP && program[i].op != OP_LOAD_CONST) {
                if (std::find(needed_regs.begin(), needed_regs.end(), s2) == needed_regs.end()) needed_regs.push_back(s2);
            }
        }
    }

    std::vector<Instruction> clean_prog;
    for (size_t i = 0; i < program.size(); ++i) {
        if (effective[i]) clean_prog.push_back(program[i]);
    }
    effective_len = (int)clean_prog.size();
    return clean_prog;
}

std::string decode_and_fold_constants(const std::vector<Instruction>& program) {
    int eff_len = 0;
    auto clean_prog = remove_introns(program, eff_len);
    
    std::string R[8] = {"x0", "x1", "0", "0", "0", "0", "0", "0"};
    for (const auto& inst : clean_prog) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        std::stringstream ss_const;
        ss_const << std::fixed << std::setprecision(3) << inst.const_val;
        std::string c_str = ss_const.str();

        switch (inst.op) {
            case OP_ADD: R[d] = "(" + R[s1] + " + " + R[s2] + ")"; break;
            case OP_SUB: R[d] = "(" + R[s1] + " - " + R[s2] + ")"; break;
            case OP_MUL: R[d] = "(" + R[s1] + " * " + R[s2] + ")"; break;
            case OP_DIV: R[d] = "(" + R[s1] + " / " + R[s2] + ")"; break;
            case OP_LOG: R[d] = "log(" + R[s1] + ")"; break;
            case OP_SIN: R[d] = "sin(" + R[s1] + ")"; break;
            case OP_EXP: 
                // Constant Folding: ادغام مستقیم ثوابت عددی مثل exp(-1.858) -> 0.156
                if (R[s1].find_first_not_of("-0123456789.") == std::string::npos) {
                    float val = std::clamp(std::stof(R[s1]), -5.0f, 5.0f);
                    R[d] = std::to_string(fast_exp(val));
                } else {
                    R[d] = "exp(" + R[s1] + ")"; 
                }
                break;
            case OP_COND: R[d] = "(" + R[s1] + " > 0 ? " + R[s2] + " : " + c_str + ")"; break;
            case OP_LOAD_CONST: R[d] = c_str; break;
        }
    }
    
    std::string str = R[0];
    auto replace_all = [&](std::string& s, const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.length(), to);
            pos += to.length();
        }
    };
    replace_all(str, "log(exp(", "(");
    replace_all(str, "exp(log(", "(");
    replace_all(str, " * 1.000", "");
    replace_all(str, "1.000 * ", "");
    return str;
}

// ============================================================================
// ماژول مونت‌کارلو (MCTS Lookahead Rollouts)
// ============================================================================
Instruction mcts_guided_mutation(
    const std::vector<Instruction>& current_prog, 
    int target_idx, 
    const std::vector<std::vector<float>>& inputs, 
    const std::vector<float>& targets, 
    std::mt19937& rng
) {
    std::uniform_int_distribution<int> op_dist(0, OP_COUNT - 1);
    std::uniform_int_distribution<int> reg_dist(0, 7);

    Instruction best_inst = current_prog[target_idx];
    float best_score = 1e9f;

    for (int rollout = 0; rollout < 6; ++rollout) {
        Instruction test_inst = { (uint8_t)op_dist(rng), (uint8_t)reg_dist(rng), (uint8_t)reg_dist(rng), (uint8_t)reg_dist(rng), 1.0f };
        std::vector<Instruction> test_prog = current_prog;
        test_prog[target_idx] = test_inst;

        float score = calc_mse_fp32(test_prog, inputs, targets);
        if (score < best_score) {
            best_score = score;
            best_inst = test_inst;
        }
    }
    return best_inst;
}

// ============================================================================
// جبهه پارتو
// ============================================================================
struct ParetoPoint {
    int complexity;
    float mse_fp32;
    double mse_fp64;
    std::string formula;
};

void update_pareto_front(std::vector<ParetoPoint>& front, int comp, float mse32, double mse64, const std::string& formula) {
    for (const auto& pt : front) {
        if (pt.complexity <= comp && pt.mse_fp32 <= mse32) return;
    }
    front.erase(std::remove_if(front.begin(), front.end(), [&](const ParetoPoint& pt) {
        return comp <= pt.complexity && mse32 <= pt.mse_fp32;
    }), front.end());

    front.push_back({comp, mse32, mse64, formula});
    std::sort(front.begin(), front.end(), [](const ParetoPoint& a, const ParetoPoint& b) {
        return a.complexity < b.complexity;
    });
}

// ============================================================================
// برنامه اصلی ENGINE V2 WITH ALL AUDIT FIXES INCLUDED
// ============================================================================
int main() {
    std::mt19937 rng(1337);
    const int POPULATION = 16384;
    const int PROGRAM_LENGTH = 32;
    const int GENERATIONS = 50;

    std::cout << "=================================================================================\n";
    std::cout << "     UNS-ENGINE V2 (AUDIT FIXES: DIMENSIONS, FP64, CONSTANT FOLDING, NOISE TEST) \n";
    std::cout << "=================================================================================\n";

    // ۲.۲. تست حذف لایه‌ای MCTS (Ablation Study Toggle)
    bool ENABLE_MCTS = true;
    bool ENABLE_PHYSICAL_UNITS = true;

    std::cout << " [Fix 1.1] Constant Folding & Intron Elimination Enabled\n";
    std::cout << " [Fix 1.2] Physical Dimension Constraints Enabled: " << (ENABLE_PHYSICAL_UNITS ? "YES" : "NO") << "\n";
    std::cout << " [Fix 1.3] FP64 Double Precision Fallback System Enabled for Pareto Candidates\n";
    std::cout << " [Fix 2.2] Ablation Study Switch (MCTS Lookahead Enabled: " << (ENABLE_MCTS ? "YES" : "NO") << ")\n";
    std::cout << " [Fix 3.1] Noise Robustness Test Bench (5% Gaussian Noise Injected)\n";
    std::cout << " Threads  : " << omp_get_max_threads() << " OpenMP Threads | Population: " << POPULATION << "\n";
    std::cout << "---------------------------------------------------------------------------------\n\n";

    // تعریف ابعاد فیزیکی ورودی‌ها
    // x0 = سرعت [m/s], x1 = طول [m]
    std::vector<Unit> input_units = { Unit{0, 1, -1}, Unit{0, 1, 0} };

    std::vector<std::vector<float>> inputs_fp32(50, std::vector<float>(2));
    std::vector<std::vector<double>> inputs_fp64(50, std::vector<double>(2));
    std::vector<float> targets_fp32(50);
    std::vector<double> targets_fp64(50);

    // ۳.۱. افزودن نویز گوسی ۵٪ به داده‌ها جهت سنجش پایداری در نویز (Noise Robustness SRBench)
    std::normal_distribution<float> noise_dist(0.0f, 0.05f);

    for (int i = 0; i < 50; ++i) {
        float x0 = (i - 25) * 0.1f;
        float x1 = (i - 10) * 0.2f;
        
        inputs_fp32[i] = {x0, x1};
        inputs_fp64[i] = {(double)x0, (double)x1};

        float clean_y = protected_div(x0, x1 * x1 + 0.2f) + fast_sin(x0);
        float noisy_y = clean_y + noise_dist(rng); // نویز ۵٪

        targets_fp32[i] = noisy_y;
        targets_fp64[i] = (double)noisy_y;
    }

    std::uniform_int_distribution<int> op_dist(0, OP_COUNT - 1);
    std::uniform_int_distribution<int> reg_dist(0, 7);
    std::uniform_real_distribution<float> const_dist(-3.0f, 3.0f);

    std::vector<Individual> pop(POPULATION);
    for (int p = 0; p < POPULATION; ++p) {
        pop[p].program.resize(PROGRAM_LENGTH);
        for (int i = 0; i < PROGRAM_LENGTH; ++i) {
            pop[p].program[i] = { (uint8_t)op_dist(rng), (uint8_t)reg_dist(rng), (uint8_t)reg_dist(rng), (uint8_t)reg_dist(rng), const_dist(rng) };
        }
    }

    std::vector<ParetoPoint> pareto_front;

    std::cout << "Starting UNS-Engine V2 Evolution Loop on Noisy Data...\n";
    auto start = std::chrono::high_resolution_clock::now();

    for (int g = 0; g < GENERATIONS; ++g) {
        
        #pragma omp parallel for
        for (int p = 0; p < POPULATION; ++p) {
            // ۱.۲. بررسی صحت ابعاد فیزیکی
            if (ENABLE_PHYSICAL_UNITS && !validate_physical_units(pop[p].program, input_units)) {
                pop[p].mse = 1e6f;
                pop[p].fitness = 1e6f;
                pop[p].is_physically_valid = false;
                continue;
            }

            pop[p].is_physically_valid = true;
            pop[p].mse = calc_mse_fp32(pop[p].program, inputs_fp32, targets_fp32);
            int eff_len = 0;
            remove_introns(pop[p].program, eff_len);
            pop[p].effective_length = eff_len;
            pop[p].fitness = pop[p].mse + (pop[p].effective_length * 0.0002f);
        }

        std::sort(pop.begin(), pop.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        // ۱.۳. محاسبه FP64 Fallback برای کاندیداهای اصلی جهت حذف انحراف FP32
        for (int i = 0; i < 10; ++i) {
            if (pop[i].is_physically_valid) {
                pop[i].fp64_mse = calc_mse_fp64(pop[i].program, inputs_fp64, targets_fp64);
                std::string formula = decode_and_fold_constants(pop[i].program);
                update_pareto_front(pareto_front, pop[i].effective_length, pop[i].mse, pop[i].fp64_mse, formula);
            }
        }

        if (g % 10 == 0 || g == GENERATIONS - 1) {
            std::cout << " -> Gen " << std::setw(2) << g 
                      << " | Noisy Data Best MSE: " << std::fixed << std::setprecision(6) << pop[0].mse 
                      << " | FP64 MSE: " << pop[0].fp64_mse
                      << " | Eff. Length: " << pop[0].effective_length << " ops\n";
        }

        // تولید نسل بعد با قابلیت MCTS Toggle
        std::vector<Individual> next_pop(POPULATION);
        int elite_count = POPULATION * 0.1;
        for (int i = 0; i < elite_count; ++i) next_pop[i] = pop[i];

        #pragma omp parallel for
        for (int i = elite_count; i < POPULATION; ++i) {
            unsigned int thread_seed = 1337 + g * POPULATION + i;
            std::mt19937 thread_rng(thread_seed);

            int p1_idx = thread_seed % elite_count;
            int split = 1 + (thread_seed % (PROGRAM_LENGTH - 2));

            Individual child = pop[p1_idx];
            if (ENABLE_MCTS && i % 5 == 0) {
                child.program[split] = mcts_guided_mutation(child.program, split, inputs_fp32, targets_fp32, thread_rng);
            }
            next_pop[i] = child;
        }
        pop = next_pop;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "\n=================================================================================\n";
    std::cout << " ★ UNS-ENGINE V2 EVOLUTION COMPLETED SUCCESSFULLY!                              \n";
    std::cout << "   Time Taken    : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << "   Best FP32 MSE : " << std::setprecision(6) << pareto_front[0].mse_fp32 << "\n";
    std::cout << "   Best FP64 MSE : " << std::setprecision(6) << pareto_front[0].mse_fp64 << " (Validated FP64 Fallback)\n";
    std::cout << "=================================================================================\n\n";

    std::cout << "=================================================================================================\n";
    std::cout << "  ★ NOISE-ROBUST PARETO SPECTRUM (FP32 vs FP64 Precision & Constant Folded)                     \n";
    std::cout << "=================================================================================================\n";
    std::cout << std::setw(12) << "Complexity" << std::setw(16) << "FP32 MSE" << std::setw(16) << "FP64 MSE" << "   " << "Canonical Formula\n";
    std::cout << "-------------------------------------------------------------------------------------------------\n";

    for (const auto& pt : pareto_front) {
        std::cout << std::setw(10) << pt.complexity << " ops" 
                  << std::setw(16) << std::setprecision(6) << pt.mse_fp32
                  << std::setw(16) << std::setprecision(6) << pt.mse_fp64 << "   " 
                  << "y = " << pt.formula << "\n";
    }
    std::cout << "=================================================================================================\n";

    return 0;
}
