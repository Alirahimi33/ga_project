#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

// شبیه‌سازی ارزیابی برازندگی سنگین برای جمعیت
double evaluateFitness(int id) {
    double val = 0.0;
    for (int i = 0; i < 2000000; ++i) {
        val += i * 0.0000005;
    }
    return val + id;
}

int main() {
    int populationSize = 2000;
    std::vector<double> fitness(populationSize);

    auto start = std::chrono::high_resolution_clock::now();

    // اجرای موازی حلقه ارزیابی با OpenMP
    #pragma omp parallel for
    for (int i = 0; i < populationSize; ++i) {
        fitness[i] = evaluateFitness(i);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Execution time: " << elapsed.count() << " seconds." << std::endl;
    return 0;
}
