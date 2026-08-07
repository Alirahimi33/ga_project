#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>
#include <vulkan/vulkan.h>

struct Individual {
    std::vector<float> genes;
    float fitness;
};

// تابع ارزیابی برازندگی موازی روی CPU با OpenMP
void evaluatePopulationCPU(std::vector<Individual>& population) {
    #pragma omp parallel for
    for (size_t i = 0; i < population.size(); ++i) {
        float sum = 0.0f;
        for (float gene : population[i].genes) {
            sum += gene * gene; // تابع هدف Sphere (به دنبال کمترین مقدار نزدیک به 0 هستیم)
        }
        population[i].fitness = sum;
    }
}

int main() {
    std::cout << "=== Starting Evolutionary GA Engine on Poco X7 Pro ===\n";

    // ۱. بررسی اتصال Vulkan GPU
    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GA Evolution Engine";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    if (vkCreateInstance(&createInfo, nullptr, &instance) == VK_SUCCESS) {
        std::cout << "[+] Vulkan GPU Context Active.\n";
        vkDestroyInstance(instance, nullptr);
    }

    // ۲. پارامترهای الگوریتم
    int populationSize = 1000;
    int chromosomeLength = 50;
    int generations = 100;
    int eliteCount = populationSize * 0.1; // حفظ 10 درصد برتر (Elitism)

    std::cout << "[*] Initializing population of " << populationSize << " individuals...\n";
    std::vector<Individual> population(populationSize);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (int i = 0; i < populationSize; ++i) {
        population[i].genes.resize(chromosomeLength);
        for (int j = 0; j < chromosomeLength; ++j) {
            population[i].genes[j] = dist(gen);
        }
    }

    // ۳. چرخه تکاملی واقعی
    std::cout << "[*] Running evolutionary generations...\n";
    for (int genIdx = 0; genIdx < generations; ++genIdx) {
        // الف) ارزیابی برازندگی
        evaluatePopulationCPU(population);

        // ب) مرتب‌سازی بر اساس بهترین برازندگی (کمترین مقدار)
        std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        if (genIdx % 10 == 0 || genIdx == generations - 1) {
            std::cout << "    -> Generation " << genIdx << " | Best Fitness: " << population[0].fitness << "\n";
        }

        // ج) تولید نسل جدید (ترکیب و جهش موازی با OpenMP)
        std::vector<Individual> newPopulation(populationSize);

        // حفظ افراد برتر (Elite)
        for (int i = 0; i < eliteCount; ++i) {
            newPopulation[i] = population[i];
        }

        #pragma omp parallel
        {
            unsigned int seed = 1337 + genIdx + omp_get_thread_num();
            std::mt19937 thread_gen(seed);
            std::uniform_int_distribution<int> parent_dist(0, eliteCount - 1);
            std::uniform_real_distribution<float> mut_dist(-0.5f, 0.5f);
            std::uniform_real_distribution<float> cross_dist(0.0f, 1.0f);

            #pragma omp for
            for (int i = eliteCount; i < populationSize; ++i) {
                const auto& p1 = population[parent_dist(thread_gen)];
                const auto& p2 = population[parent_dist(thread_gen)];

                Individual child;
                child.genes.resize(chromosomeLength);

                // عملیات تلاقی (Crossover) و جهش (Mutation)
                for (int j = 0; j < chromosomeLength; ++j) {
                    child.genes[j] = (cross_dist(thread_gen) < 0.5f) ? p1.genes[j] : p2.genes[j];
                    
                    // نرخ جهش 15 درصد
                    if (cross_dist(thread_gen) < 0.15f) {
                        child.genes[j] += mut_dist(thread_gen);
                    }
                }
                newPopulation[i] = child;
            }
        }
        population = newPopulation;
    }

    std::cout << "=== Optimization Completed! Final Best Fitness: " << population[0].fitness << " ===\n";
    return 0;
}
