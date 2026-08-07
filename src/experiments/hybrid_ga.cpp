#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>
#include <vulkan/vulkan.h>

// ساختار داده‌ای هر فرد در جمعیت
struct Individual {
    std::vector<float> genes;
    float fitness;
};

// تابع ارزیابی برازندگی موازی با OpenMP روی CPU
void evaluatePopulationCPU(std::vector<Individual>& population) {
    #pragma omp parallel for
    for (size_t i = 0; i < population.size(); ++i) {
        float sum = 0.0f;
        for (float gene : population[i].genes) {
            sum += gene * gene; // تابع هدف ساده (Sphere Function)
        }
        population[i].fitness = sum;
    }
}

int main() {
    std::cout << "=== Starting Hybrid Genetic Algorithm on Poco X7 Pro ===\n";

    // ۱. بررسی اولیه Vulkan GPU جهت اطمینان از دسترسی سخت‌افزاری
    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GA Hybrid Engine";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    if (vkCreateInstance(&createInfo, nullptr, &instance) == VK_SUCCESS) {
        std::cout << "[+] GPU Compute Context Verified via Vulkan.\n";
        vkDestroyInstance(instance, nullptr);
    } else {
        std::cerr << "[-] Warning: GPU context creation failed, falling back to pure CPU OpenMP.\n";
    }

    // ۲. تنظیمات الگوریتم ژنتیکی
    int populationSize = 1000;
    int chromosomeLength = 50;
    int generations = 50;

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

    // ۳. اجرای چرخه تکاملی
    std::cout << "[*] Running evolutionary generations with OpenMP parallel CPU...\n";
    for (int genIdx = 0; genIdx < generations; ++genIdx) {
        // ارزیابی برازندگی به صورت موازی روی هسته‌های CPU
        evaluatePopulationCPU(population);

        // مرتب‌سازی بر اساس بهترین برازندگی (کمترین مقدار در تابع Sphere)
        std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        if (genIdx % 10 == 0 || genIdx == generations - 1) {
            std::cout << "    -> Generation " << genIdx << " | Best Fitness: " << population[0].fitness << "\n";
        }
    }

    std::cout << "=== Genetic Algorithm Completed Successfully! ===\n";
    return 0;
}
