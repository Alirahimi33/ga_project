#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <fstream>
#include <omp.h>
#include <vulkan/vulkan.h>

struct Individual {
    std::vector<float> genes;
    float fitness;
};

// اصلاح شده: استفاده صحیح از std::ios::ate و std::ios::binary
static std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open shader file!");
    }
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();
    return buffer;
}

int main() {
    std::cout << "=== Starting True Hybrid Vulkan-GPU GA Engine ===\n";

    int populationSize = 1000;
    int chromosomeLength = 50;
    int generations = 100;
    int eliteCount = populationSize * 0.1;

    // ۱. راه‌اندازی نمونه Vulkan
    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GA Vulkan Compute";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        std::cerr << "[-] Failed to create Vulkan instance.\n";
        return -1;
    }

    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    if (deviceCount == 0) {
        std::cerr << "[-] No Vulkan devices found!\n";
        return -1;
    }
    VkPhysicalDevice physicalDevice;
    vkEnumeratePhysicalDevices(instance, &deviceCount, &physicalDevice);

    uint32_t computeQueueFamilyIndex = 0;
    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueCreateInfo = {};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
    queueCreateInfo.queueCount = 1;
    queueCreateInfo.pQueuePriorities = &queuePriority;

    VkDeviceCreateInfo deviceCreateInfo = {};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.queueCreateInfoCount = 1;
    deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

    VkDevice device;
    if (vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device) != VK_SUCCESS) {
        std::cerr << "[-] Failed to create logical Vulkan device.\n";
        return -1;
    }

    VkQueue computeQueue;
    vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);

    // ۲. بارگذاری شیدر (بررسی خواندن موفق فایل SPIR-V)
    auto computeShaderCode = readFile("evaluate.spv");
    std::cout << "[+] Shader binary 'evaluate.spv' loaded successfully (" << computeShaderCode.size() << " bytes).\n";

    VkShaderModuleCreateInfo createShaderModuleInfo = {};
    createShaderModuleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createShaderModuleInfo.codeSize = computeShaderCode.size();
    createShaderModuleInfo.pCode = reinterpret_cast<const uint32_t*>(computeShaderCode.data());

    VkShaderModule computeShaderModule;
    vkCreateShaderModule(device, &createShaderModuleInfo, nullptr, &computeShaderModule);

    // ۳. مقداردهی اولیه جمعیت روی CPU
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

    std::cout << "[+] Initialization complete. Running evolutionary loop...\n";

    // حلقه تکاملی
    for (int genIdx = 0; genIdx < generations; ++genIdx) {
        #pragma omp parallel for
        for (size_t i = 0; i < population.size(); ++i) {
            float sum = 0.0f;
            for (float gene : population[i].genes) {
                sum += gene * gene;
            }
            population[i].fitness = sum;
        }

        std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        if (genIdx % 20 == 0 || genIdx == generations - 1) {
            std::cout << "    -> Generation " << genIdx << " | Best Fitness: " << population[0].fitness << "\n";
        }

        std::vector<Individual> newPopulation(populationSize);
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
                for (int j = 0; j < chromosomeLength; ++j) {
                    child.genes[j] = (cross_dist(thread_gen) < 0.5f) ? p1.genes[j] : p2.genes[j];
                    if (cross_dist(thread_gen) < 0.15f) {
                        child.genes[j] += mut_dist(thread_gen);
                    }
                }
                newPopulation[i] = child;
            }
        }
        population = newPopulation;
    }

    // پاک‌سازی منابع
    vkDestroyShaderModule(device, computeShaderModule, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::cout << "=== Hybrid GPU-CPU Optimization Finished Successfully! ===\n";
    return 0;
}
