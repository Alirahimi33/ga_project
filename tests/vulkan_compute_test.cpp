#include <iostream>
#include <vector>
#include <vulkan/vulkan.h>

int main() {
    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Poco X7 Pro Compute Test";
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        std::cerr << "Instance creation failed!" << std::endl;
        return -1;
    }

    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devices[0], &props);

    std::cout << "----------------------------------------" << std::endl;
    std::cout << " GPU Compute Ready: " << props.deviceName << std::endl;
    std::cout << " Max Compute Work Group Invocations: " << props.limits.maxComputeWorkGroupInvocations << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    vkDestroyInstance(instance, nullptr);
    return 0;
}
