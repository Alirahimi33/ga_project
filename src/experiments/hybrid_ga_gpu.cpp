#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <omp.h>
#include <vulkan/vulkan.h>

struct Individual {
    std::vector<float> genes;
    float fitness;
};

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("failed to open shader file!");
    }
    size_t fileSize = (size_t) file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();
    return buffer;
}

uint32_t findMemoryType(VkPhysicalDevice physicalDevice, uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("failed to find suitable memory type!");
}

int main() {
    std::cout << "=== Starting Large-Scale Heterogeneous GA Engine (Pop: 16384) ===\n";

    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GA GPU Engine";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        std::cerr << "Failed to create Vulkan instance!\n";
        return -1;
    }

    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    if (deviceCount == 0) {
        std::cerr << "Failed to find GPUs with Vulkan support!\n";
        return -1;
    }
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
    VkPhysicalDevice physicalDevice = devices[0];

    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueCreateInfo = {};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = 0;
    queueCreateInfo.queueCount = 1;
    queueCreateInfo.pQueuePriorities = &queuePriority;

    VkDeviceCreateInfo deviceCreateInfo = {};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.queueCreateInfoCount = 1;
    deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

    VkDevice device;
    if (vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device) != VK_SUCCESS) {
        std::cerr << "Failed to create logical device!\n";
        return -1;
    }

    VkQueue computeQueue;
    vkGetDeviceQueue(device, 0, 0, &computeQueue);

    int populationSize = 16384;
    int chromosomeLength = 64;
    int generations = 50;
    int eliteCount = populationSize * 0.1;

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

    std::vector<float> hostGenes(populationSize * chromosomeLength);
    std::vector<float> hostFitness(populationSize);

    VkDeviceSize geneBufferSize = sizeof(float) * populationSize * chromosomeLength;
    VkDeviceSize fitnessBufferSize = sizeof(float) * populationSize;

    auto createBuffer = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory) {
        VkBufferCreateInfo bufferInfo = {};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        vkCreateBuffer(device, &bufferInfo, nullptr, &buffer);

        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

        VkMemoryAllocateInfo allocInfo = {};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(physicalDevice, memRequirements.memoryTypeBits, properties);

        vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory);
        vkBindBufferMemory(device, buffer, bufferMemory, 0);
    };

    VkBuffer geneBuffer, fitnessBuffer;
    VkDeviceMemory geneBufferMemory, fitnessBufferMemory;

    createBuffer(geneBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, geneBuffer, geneBufferMemory);
    createBuffer(fitnessBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, fitnessBuffer, fitnessBufferMemory);

    auto computeShaderCode = readFile("evaluate.spv");
    VkShaderModuleCreateInfo createShaderInfo = {};
    createShaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createShaderInfo.codeSize = computeShaderCode.size();
    createShaderInfo.pCode = reinterpret_cast<const uint32_t*>(computeShaderCode.data());

    VkShaderModule computeShaderModule;
    vkCreateShaderModule(device, &createShaderInfo, nullptr, &computeShaderModule);

    VkDescriptorSetLayoutBinding setLayoutBinding[2] = {};
    setLayoutBinding[0].binding = 0;
    setLayoutBinding[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    setLayoutBinding[0].descriptorCount = 1;
    setLayoutBinding[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    setLayoutBinding[1].binding = 1;
    setLayoutBinding[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    setLayoutBinding[1].descriptorCount = 1;
    setLayoutBinding[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo = {};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = setLayoutBinding;

    VkDescriptorSetLayout descriptorSetLayout;
    vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout);

    struct PushConstants {
        int chromosomeLength;
        int populationSize;
    } pushConstants;
    pushConstants.chromosomeLength = chromosomeLength;
    pushConstants.populationSize = populationSize;

    VkPushConstantRange pushConstantRange = {};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VkPipelineLayout pipelineLayout;
    vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout);

    VkPipelineShaderStageCreateInfo shaderStageInfo = {};
    shaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shaderStageInfo.module = computeShaderModule;
    shaderStageInfo.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo = {};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = shaderStageInfo;
    pipelineInfo.layout = pipelineLayout;

    VkPipeline computePipeline;
    vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &computePipeline);

    VkDescriptorPoolSize poolSize = {};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 2;

    VkDescriptorPoolCreateInfo poolInfo = {};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = 1;

    VkDescriptorPool descriptorPool;
    vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool);

    VkDescriptorSetAllocateInfo allocInfoSet = {};
    allocInfoSet.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfoSet.descriptorPool = descriptorPool;
    allocInfoSet.descriptorSetCount = 1;
    allocInfoSet.pSetLayouts = &descriptorSetLayout;

    VkDescriptorSet descriptorSet;
    vkAllocateDescriptorSets(device, &allocInfoSet, &descriptorSet);

    VkDescriptorBufferInfo geneBufferInfo = {geneBuffer, 0, geneBufferSize};
    VkDescriptorBufferInfo fitnessBufferInfo = {fitnessBuffer, 0, fitnessBufferSize};

    VkWriteDescriptorSet descriptorWrites[2] = {};
    descriptorWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[0].dstSet = descriptorSet;
    descriptorWrites[0].dstBinding = 0;
    descriptorWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrites[0].descriptorCount = 1;
    descriptorWrites[0].pBufferInfo = &geneBufferInfo;

    descriptorWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[1].dstSet = descriptorSet;
    descriptorWrites[1].dstBinding = 1;
    descriptorWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrites[1].descriptorCount = 1;
    descriptorWrites[1].pBufferInfo = &fitnessBufferInfo;

    vkUpdateDescriptorSets(device, 2, descriptorWrites, 0, nullptr);

    VkCommandPoolCreateInfo poolCmdInfo = {};
    poolCmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolCmdInfo.queueFamilyIndex = 0;

    VkCommandPool commandPool;
    vkCreateCommandPool(device, &poolCmdInfo, nullptr, &commandPool);

    VkCommandBufferAllocateInfo allocCmdInfo = {};
    allocCmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocCmdInfo.commandPool = commandPool;
    allocCmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocCmdInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer;
    vkAllocateCommandBuffers(device, &allocCmdInfo, &commandBuffer);

    for (int genIdx = 0; genIdx < generations; ++genIdx) {
        for (int i = 0; i < populationSize; ++i) {
            for (int j = 0; j < chromosomeLength; ++j) {
                hostGenes[i * chromosomeLength + j] = population[i].genes[j];
            }
        }

        void* data;
        vkMapMemory(device, geneBufferMemory, 0, geneBufferSize, 0, &data);
        memcpy(data, hostGenes.data(), (size_t) geneBufferSize);
        vkUnmapMemory(device, geneBufferMemory);

        VkCommandBufferBeginInfo beginInfo = {};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        vkBeginCommandBuffer(commandBuffer, &beginInfo);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pushConstants);
        
        uint32_t groupCountX = (populationSize + 255) / 256;
        vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
        vkEndCommandBuffer(commandBuffer);

        VkSubmitInfo submitInfo = {};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        vkQueueSubmit(computeQueue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(computeQueue);

        vkMapMemory(device, fitnessBufferMemory, 0, fitnessBufferSize, 0, &data);
        memcpy(hostFitness.data(), data, (size_t) fitnessBufferSize);
        vkUnmapMemory(device, fitnessBufferMemory);

        for (int i = 0; i < populationSize; ++i) {
            population[i].fitness = hostFitness[i];
        }

        std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });

        if (genIdx % 10 == 0 || genIdx == generations - 1) {
            std::cout << "    -> Generation " << genIdx << " | Best Fitness on GPU: " << population[0].fitness << "\n";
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

    vkDestroyShaderModule(device, computeShaderModule, nullptr);
    vkDestroyPipeline(device, computePipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyBuffer(device, geneBuffer, nullptr);
    vkFreeMemory(device, geneBufferMemory, nullptr);
    vkDestroyBuffer(device, fitnessBuffer, nullptr);
    vkFreeMemory(device, fitnessBufferMemory, nullptr);
    vkDestroyCommandPool(device, commandPool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::cout << "=== Large-Scale Heterogeneous Optimization Completed! ===\n";
    return 0;
}
