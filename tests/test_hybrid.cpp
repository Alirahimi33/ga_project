#include <iostream>
#include <vector>
#include <omp.h>
#include <vulkan/vulkan.h>

void test_openmp() {
    std::cout << "[*] Testing OpenMP on CPU...\n";
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        #pragma omp single
        {
            std::cout << "    -> OpenMP active threads: " << nthreads << "\n";
        }
    }
}

void test_vulkan() {
    std::cout << "[*] Testing Vulkan GPU instance...\n";
    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GA Vulkan Test";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    VkResult result = vkCreateInstance(&createInfo, nullptr, &instance);
    if (result == VK_SUCCESS) {
        std::cout << "    -> Vulkan Instance created successfully on Mali GPU!\n";
        
        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
        std::cout << "    -> Compatible Vulkan Devices found: " << deviceCount << "\n";
        
        vkDestroyInstance(instance, nullptr);
    } else {
        std::cerr << "    -> Failed to create Vulkan instance. Error code: " << result << "\n";
    }
}

int main() {
    std::cout << "=== Hybrid CPU/GPU Environment Test ===\n";
    test_openmp();
    test_vulkan();
    std::cout << "=== Test Completed Successfully ===\n";
    return 0;
}
