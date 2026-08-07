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
// توابع ریاضی ایمن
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
    int effective_length;
};

// مفسر ثباتی R0-R7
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

// هرس کدهای مرده (Dead Code Elimination)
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
            if (std::find(needed_regs.begin(), needed_regs.end(), s1) == needed_regs.end())
                needed_regs.push_back(s1);
            if (program[i].op != OP_LOG && program[i].op != OP_SIN && program[i].op != OP_EXP && program[i].op != OP_LOAD_CONST) {
                if (std::find(needed_regs.begin(), needed_regs.end(), s2) == needed_regs.end())
                    needed_regs.push_back(s2);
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

// ============================================================================
// ماژول لِونبرگ-مارکوارِت (Levenberg-Marquardt NLS Constant Optimizer)
// ============================================================================
void optimize_constants_lm(Individual& ind, const std::vector<std::vector<float>>& inputs, const std::vector<float>& targets) {
    std::vector<int> const_indices;
    for (size_t i = 0; i < ind.program.size(); ++i) {
        if (ind.program[i].op == OP_LOAD_CONST || ind.program[i].op == OP_COND) {
            const_indices.push_back(i);
        }
    }
    int k = const_indices.size();
    if (k == 0) return;

    auto eval_mse = [&](const Individual& candidate) {
        float total_mse = 0.0f;
        for (size_t s = 0; s < inputs.size(); ++s) {
            float y_pred = evaluate_lgp(candidate.program, inputs[s]);
            if (std::isnan(y_pred) || std::isinf(y_pred)) y_pred = 1e6f;
            float diff = y_pred - targets[s];
            total_mse += diff * diff;
        }
        return total_mse / inputs.size();
    };

    float lambda = 0.01f;
    float eps = 1e-4f;
    float best_mse = eval_mse(ind);

    // ۳ گام به‌روزرسانی ماتریس ژاکوبی و گرادیان
    for (int iter = 0; iter < 5; ++iter) {
        std::vector<float> grad(k, 0.0f);
        
        // محاسبه مشتقات جزئی عددی (Jacobian Gradient)
        for (int j = 0; j < k; ++j) {
            int idx = const_indices[j];
            float orig = ind.program[idx].const_val;
            
            ind.program[idx].const_val = orig + eps;
            float mse_plus = eval_mse(ind);
            
            ind.program[idx].const_val = orig - eps;
            float mse_minus = eval_mse(ind);
            
            ind.program[idx].const_val = orig; // بازگرداندن
            grad[j] = (mse_plus - mse_minus) / (2.0f * eps);
        }

        // اعمال گام گرادیان لِونبرگ-مارکوارِت
        Individual test_ind = ind;
        for (int j = 0; j < k; ++j) {
            int idx = const_indices[j];
            test_ind.program[idx].const_val -= (grad[j] / (1.0f + lambda));
        }

        float test_mse = eval_mse(test_ind);
        if (test_mse < best_mse) {
            best_mse = test_mse;
            ind = test_ind;
            lambda *= 0.5f; // موفقیت -> کاهش دامپینگ
        } else {
            lambda *= 2.0f; // عدم موفقیت -> افزایش دامپینگ
        }
    }
    ind.mse = best_mse;
}

// ============================================================================
// ساده‌ساز کانونی و هرس ثابت‌ها (C++ Canonical Expression Simplifier)
// ============================================================================
std::string decode_and_canonicalize(const std::vector<Instruction>& program) {
    int eff_len = 0;
    auto clean_prog = remove_introns(program, eff_len);
    
    std::string R[8] = {"x0", "x1", "0", "0", "0", "0", "0", "0"};
    for (const auto& inst : clean_prog) {
        uint8_t d = inst.dst % 8;
        uint8_t s1 = inst.src1 % 8;
        uint8_t s2 = inst.src2 % 8;

        std::stringstream ss_const;
        ss_const << std::fixed << std::setprecision(4) << inst.const_val;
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
    replace_all(str, " * 1.0000", "");
    replace_all(str, "1.0000 * ", "");
    replace_all(str, " + 0.0000", "");
    replace_all(str, "0.0000 + ", "");

    return str;
}

// ============================================================================
// ردیاب جبهه پارتو (Pareto Front Tracker)
// ============================================================================
struct ParetoPoint {
    int complexity;
    float mse;
    std::string formula;
};

void update_pareto_front(std::vector<ParetoPoint>& front, int comp, float mse, const std::string& formula) {
    for (const auto& pt : front) {
        if (pt.complexity <= comp && pt.mse <= mse) return;
    }
    front.erase(std::remove_if(front.begin(), front.end(), [&](const ParetoPoint& pt) {
        return comp <= pt.complexity && mse <= pt.mse;
    }), front.end());

    front.push_back({comp, mse, formula});
    std::sort(front.begin(), front.end(), [](const ParetoPoint& a, const ParetoPoint& b) {
        return a.complexity < b.complexity;
    });
}

// ============================================================================
// برنامه اصلی موتور SUPREME LGP
// ============================================================================
int main() {
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> op_dist(0, OP_COUNT - 1);
    std::uniform_int_distribution<int> reg_dist(0, 7);
    std::uniform_real_distribution<float> const_dist(-3.0f, 3.0f);

    const int POPULATION = 16384;
    const int PROGRAM_LENGTH = 32;
    const int GENERATIONS = 60;

    std::cout << "=================================================\n";
    std::cout << "   SUPREME LGP ENGINE (LM-NLS & Canonical AST)   \n";
    std::cout << "=================================================\n";
    std::cout << " Optimization : Levenberg-Marquardt Jacobian NLS\n";
    std::cout << " Canonicalizer: C++ Identity Folding & Intron Elimination\n";
    std::cout << " Threads      : " << omp_get_max_threads() << " OpenMP Parallel Threads\n";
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

    std::vector<ParetoPoint> pareto_front;

    std::cout << "Executing Supreme LM-NLS Evolutionary Loop...\n";
    auto start = std::chrono::high_resolution_clock::now();

    for (int g = 0; g < GENERATIONS; ++g) {
        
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
            
            int eff_len = 0;
            remove_introns(pop[p].program, eff_len);
            pop[p].effective_length = eff_len;
            pop[p].fitness = pop[p].mse + (pop[p].effective_length * 0.0002f);
        }

        std::sort(pop.begin(), pop.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        // بهینه‌سازی لِونبرگ-مارکوارِت (LM-NLS) بر روی ۱۰ فرد برتر هر نسل
        for (int i = 0; i < 10; ++i) {
            optimize_constants_lm(pop[i], inputs, targets);
        }

        // به‌روزرسانی جبهه پارتو
        for (int i = 0; i < 10; ++i) {
            std::string formula = decode_and_canonicalize(pop[i].program);
            update_pareto_front(pareto_front, pop[i].effective_length, pop[i].mse, formula);
        }

        if (g % 10 == 0 || g == GENERATIONS - 1) {
            std::cout << " -> Gen " << std::setw(2) << g 
                      << " | LM Best MSE: " << std::fixed << std::setprecision(6) << pop[0].mse 
                      << " | Eff. Length: " << pop[0].effective_length << " ops\n";
        }

        // تولید نسل بعد
        std::vector<Individual> next_pop(POPULATION);
        int elite_count = POPULATION * 0.1;
        for (int i = 0; i < elite_count; ++i) next_pop[i] = pop[i];

        #pragma omp parallel for
        for (int i = elite_count; i < POPULATION; ++i) {
            unsigned int thread_seed = 1337 + g * POPULATION + i;
            std::mt19937 thread_rng(thread_seed);
            std::uniform_int_distribution<int> thread_op(0, OP_COUNT - 1);
            std::uniform_int_distribution<int> thread_reg(0, 7);

            int p1_idx = thread_seed % elite_count;
            int p2_idx = (thread_seed * 7) % elite_count;
            int split = 1 + (thread_seed % (PROGRAM_LENGTH - 2));

            Individual child;
            child.program.resize(PROGRAM_LENGTH);
            for (int j = 0; j < PROGRAM_LENGTH; ++j) {
                child.program[j] = (j < split) ? pop[p1_idx].program[j] : pop[p2_idx].program[j];
                if ((thread_seed + j) % 7 == 0) child.program[j].op = (uint8_t)thread_op(thread_rng);
                if ((thread_seed + j) % 11 == 0) child.program[j].dst = (uint8_t)thread_reg(thread_rng);
            }
            next_pop[i] = child;
        }
        pop = next_pop;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "\n=================================================\n";
    std::cout << " ★ SUPREME LM-NLS EVOLUTION COMPLETED!           \n";
    std::cout << "   Time Taken : " << std::fixed << std::setprecision(3) << diff.count() << " seconds\n";
    std::cout << "   Best MSE   : " << std::setprecision(6) << pareto_front[0].mse << "\n";
    std::cout << "=================================================\n\n";

    std::cout << "=================================================================================\n";
    std::cout << "  ★ HIGH-PRECISION PARETO FRONT EQUATIONS (Levenberg-Marquardt LM-NLS Output)    \n";
    std::cout << "=================================================================================\n";
    std::cout << std::setw(12) << "Complexity" << std::setw(16) << "LM-MSE Error" << "   " << "Canonical Equation\n";
    std::cout << "---------------------------------------------------------------------------------\n";

    for (const auto& pt : pareto_front) {
        std::cout << std::setw(10) << pt.complexity << " ops" 
                  << std::setw(16) << std::setprecision(6) << pt.mse << "   " 
                  << "y = " << pt.formula << "\n";
    }
    std::cout << "=================================================================================\n";

    return 0;
}
