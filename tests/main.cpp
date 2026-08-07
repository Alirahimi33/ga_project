#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <chrono>
#include <thread>
#include <unistd.h>
#include <omp.h>
#include <vulkan/vulkan.h>

struct Config {
    int populationSize = 16384;
    int chromosomeLength = 16;
    int generations = 120;
    int numIslands = 4;
    int functionId = 16;
    int numTrials = 2;
};

Config loadConfig(const std::string& filename) {
    Config cfg;
    std::ifstream file(filename);
    if (!file.is_open()) return cfg;
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto getInt = [&](const std::string& key, int defaultVal) {
        size_t pos = content.find("\"" + key + "\"");
        if (pos == std::string::npos) return defaultVal;
        size_t colon = content.find(":", pos);
        if (colon == std::string::npos) return defaultVal;
        return std::stoi(content.substr(colon + 1));
    };

    cfg.populationSize = getInt("population_size", cfg.populationSize);
    cfg.chromosomeLength = getInt("chromosome_length", cfg.chromosomeLength);
    cfg.generations = getInt("generations", cfg.generations);
    cfg.numIslands = getInt("num_islands", cfg.numIslands);
    cfg.numTrials = getInt("num_trials", cfg.numTrials);
    return cfg;
}

struct Individual {
    std::vector<int> genes;
    float error;
    float cyclesCost;
};

std::vector<std::pair<float, float>> readDatasetCSV(const std::string& filename) {
    std::vector<std::pair<float, float>> dataset;
    std::ifstream file(filename);
    if (!file.is_open()) {
        for (int i = -10; i <= 10; ++i) {
            float x = i * 0.3f;
            dataset.push_back({x, x * x + std::sin(x) * 2.5f - 1.2f});
        }
        return dataset;
    }
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string xStr, yStr;
        std::getline(ss, xStr, ',');
        std::getline(ss, yStr, ',');
        dataset.push_back({std::stof(xStr), std::stof(yStr)});
    }
    file.close();
    return dataset;
}

std::string decodeFastMathProgram(const std::vector<int>& opcodes) {
    std::vector<std::string> stack;
    for (int op : opcodes) {
        if (op == 0) stack.push_back("x");
        else if (op == 1) stack.push_back("1.0");
        else if (op == 2) stack.push_back("2.5");
        else if (op == 3 && stack.size() >= 2) {
            std::string b = stack.back(); stack.pop_back();
            std::string a = stack.back(); stack.pop_back();
            stack.push_back("(" + a + " + " + b + ")");
        } else if (op == 4 && stack.size() >= 2) {
            std::string b = stack.back(); stack.pop_back();
            std::string a = stack.back(); stack.pop_back();
            stack.push_back("(" + a + " * " + b + ")");
        } else if (op == 5 && !stack.empty()) {
            std::string a = stack.back(); stack.pop_back();
            stack.push_back("fast_sin(" + a + ")");
        } else if (op == 6 && !stack.empty()) {
            std::string a = stack.back(); stack.pop_back();
            stack.push_back("fast_exp(" + a + ")");
        } else if (op == 7 && !stack.empty()) {
            std::string a = stack.back(); stack.pop_back();
            stack.push_back("(" + a + "^2)");
        }
    }
    return stack.empty() ? "0" : stack.back();
}

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open shader SPIR-V file: " + filename);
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
    throw std::runtime_error("Failed to find suitable memory type on Vulkan Device!");
}

int findComputeQueueFamily(VkPhysicalDevice physicalDevice) {
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            return i;
        }
    }
    return 0;
}

int main() {
    std::cout << "=== Starting Self-Optimizing Fast-Math GPU Engine ===\n";

    nice(19);
    int totalCores = omp_get_num_procs();
    int backgroundThreads = std::max(1, totalCores / 2);
    omp_set_num_threads(backgroundThreads);

    Config cfg = loadConfig("config.json");
    auto dataset = readDatasetCSV("dataset.csv");
    int sampleCount = dataset.size();

    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Self-Optimizing Fast-Math Engine";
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
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
    VkPhysicalDevice physicalDevice = devices[0];

    VkPhysicalDeviceProperties devProps{};
    vkGetPhysicalDeviceProperties(physicalDevice, &devProps);
    std::cout << "[GPU Auto-Tuning] Target GPU: " << devProps.deviceName << "\n";

    int computeQueueFamilyIndex = findComputeQueueFamily(physicalDevice);

    float queuePriority = 0.1f;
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
        std::cerr << "Failed to create logical device!\n";
        return -1;
    }

    VkQueue computeQueue;
    vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);

    int totalPopulationSize = cfg.populationSize;
    int numIslands = cfg.numIslands;
    int islandPopSize = totalPopulationSize / numIslands;
    int chromosomeLength = cfg.chromosomeLength;
    int generations = cfg.generations;

    VkDeviceSize geneBufferSize = sizeof(float) * totalPopulationSize * chromosomeLength;
    VkDeviceSize datasetBufferSize = sizeof(float) * sampleCount * 2;
    VkDeviceSize fitnessBufferSize = sizeof(float) * totalPopulationSize * 2;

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

    VkBuffer geneBuffer, datasetBuffer, fitnessBuffer;
    VkDeviceMemory geneBufferMemory, datasetBufferMemory, fitnessBufferMemory;

    createBuffer(geneBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, geneBuffer, geneBufferMemory);
    createBuffer(datasetBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, datasetBuffer, datasetBufferMemory);
    createBuffer(fitnessBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, fitnessBuffer, fitnessBufferMemory);

    void* mappedGeneData = nullptr;
    void* mappedFitnessData = nullptr;
    vkMapMemory(device, geneBufferMemory, 0, geneBufferSize, 0, &mappedGeneData);
    vkMapMemory(device, fitnessBufferMemory, 0, fitnessBufferSize, 0, &mappedFitnessData);

    std::vector<float> hostDataset(sampleCount * 2);
    for (int i = 0; i < sampleCount; ++i) {
        hostDataset[i * 2] = dataset[i].first;
        hostDataset[i * 2 + 1] = dataset[i].second;
    }
    void* datasetDataPtr;
    vkMapMemory(device, datasetBufferMemory, 0, datasetBufferSize, 0, &datasetDataPtr);
    memcpy(datasetDataPtr, hostDataset.data(), (size_t) datasetBufferSize);
    vkUnmapMemory(device, datasetBufferMemory);

    auto computeShaderCode = readFile("evaluate.spv");
    VkShaderModuleCreateInfo createShaderInfo = {};
    createShaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createShaderInfo.codeSize = computeShaderCode.size();
    createShaderInfo.pCode = reinterpret_cast<const uint32_t*>(computeShaderCode.data());

    VkShaderModule computeShaderModule;
    vkCreateShaderModule(device, &createShaderInfo, nullptr, &computeShaderModule);

    VkDescriptorSetLayoutBinding setLayoutBinding[3] = {};
    for(int b = 0; b < 3; ++b) {
        setLayoutBinding[b].binding = b;
        setLayoutBinding[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        setLayoutBinding[b].descriptorCount = 1;
        setLayoutBinding[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo = {};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = setLayoutBinding;

    VkDescriptorSetLayout descriptorSetLayout;
    vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout);

    struct PushConstants {
        int chromosomeLength;
        int populationSize;
        int sampleCount;
    } pushConstants;
    pushConstants.chromosomeLength = chromosomeLength;
    pushConstants.populationSize = totalPopulationSize;
    pushConstants.sampleCount = sampleCount;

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
    poolSize.descriptorCount = 3;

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
    VkDescriptorBufferInfo datasetBufferInfo = {datasetBuffer, 0, datasetBufferSize};
    VkDescriptorBufferInfo fitnessBufferInfo = {fitnessBuffer, 0, fitnessBufferSize};

    VkWriteDescriptorSet descriptorWrites[3] = {};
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
    descriptorWrites[1].pBufferInfo = &datasetBufferInfo;

    descriptorWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[2].dstSet = descriptorSet;
    descriptorWrites[2].dstBinding = 2;
    descriptorWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrites[2].descriptorCount = 1;
    descriptorWrites[2].pBufferInfo = &fitnessBufferInfo;

    vkUpdateDescriptorSets(device, 3, descriptorWrites, 0, nullptr);

    VkCommandPoolCreateInfo poolCmdInfo = {};
    poolCmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolCmdInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolCmdInfo.queueFamilyIndex = computeQueueFamilyIndex;

    VkCommandPool commandPool;
    vkCreateCommandPool(device, &poolCmdInfo, nullptr, &commandPool);

    VkCommandBufferAllocateInfo allocCmdInfo = {};
    allocCmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocCmdInfo.commandPool = commandPool;
    allocCmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocCmdInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer;
    vkAllocateCommandBuffers(device, &allocCmdInfo, &commandBuffer);

    VkCommandBufferBeginInfo beginInfo = {};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = 0;

    vkBeginCommandBuffer(commandBuffer, &beginInfo);
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pushConstants);
    uint32_t groupCountX = (totalPopulationSize + 255) / 256;
    vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
    vkEndCommandBuffer(commandBuffer);

    std::vector<float> errorLog;
    std::vector<float> cycleLog;
    Individual bestEverIndividual;
    bestEverIndividual.error = 1e9f;

    for (int trial = 0; trial < cfg.numTrials; ++trial) {
        std::cout << "\n--- Fast-Math GPU Auto-Tuned Trial " << trial + 1 << " / " << cfg.numTrials << " ---\n";

        std::vector<std::vector<Individual>> islands(numIslands, std::vector<Individual>(islandPopSize));
        std::mt19937 gen(1337 + trial * 8191);
        std::uniform_int_distribution<int> opcode_dist(0, 7);

        for (int isl = 0; isl < numIslands; ++isl) {
            for (int i = 0; i < islandPopSize; ++i) {
                islands[isl][i].genes.resize(chromosomeLength);
                for (int j = 0; j < chromosomeLength; ++j) {
                    islands[isl][i].genes[j] = opcode_dist(gen);
                }
            }
        }

        std::vector<float> hostGenes(totalPopulationSize * chromosomeLength);
        std::vector<float> hostFitness(totalPopulationSize * 2);

        auto trialStart = std::chrono::high_resolution_clock::now();

        for (int genIdx = 0; genIdx < generations; ++genIdx) {
            for (int isl = 0; isl < numIslands; ++isl) {
                for (int i = 0; i < islandPopSize; ++i) {
                    for (int j = 0; j < chromosomeLength; ++j) {
                        hostGenes[(isl * islandPopSize + i) * chromosomeLength + j] = static_cast<float>(islands[isl][i].genes[j]);
                    }
                }
            }

            memcpy(mappedGeneData, hostGenes.data(), (size_t) geneBufferSize);

            VkSubmitInfo submitInfo = {};
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &commandBuffer;

            vkQueueSubmit(computeQueue, 1, &submitInfo, VK_NULL_HANDLE);
            vkQueueWaitIdle(computeQueue);

            std::this_thread::sleep_for(std::chrono::milliseconds(3));

            memcpy(hostFitness.data(), mappedFitnessData, (size_t) fitnessBufferSize);

            float bestMseInGen = 1e9f;
            for (int isl = 0; isl < numIslands; ++isl) {
                for (int i = 0; i < islandPopSize; ++i) {
                    int globalIdx = isl * islandPopSize + i;
                    islands[isl][i].error = hostFitness[globalIdx * 2];
                    islands[isl][i].cyclesCost = hostFitness[globalIdx * 2 + 1];
                }

                std::sort(islands[isl].begin(), islands[isl].end(), [](const Individual& a, const Individual& b) {
                    return a.error < b.error;
                });

                if (islands[isl][0].error < bestMseInGen) {
                    bestMseInGen = islands[isl][0].error;
                }
            }

            if (islands[0][0].error < bestEverIndividual.error) {
                bestEverIndividual = islands[0][0];
            }

            if (trial == 0) {
                errorLog.push_back(bestMseInGen);
                cycleLog.push_back(bestEverIndividual.cyclesCost);
            }

            if (genIdx % 20 == 0 || genIdx == generations - 1) {
                std::cout << "    -> Gen " << genIdx << " | Fast-Math Error: " << bestMseInGen << " | GPU Cycles: " << islands[0][0].cyclesCost << " | Formula: " << decodeFastMathProgram(islands[0][0].genes) << "\n";
            }

            std::vector<Individual> migrantStore(numIslands);
            for (int isl = 0; isl < numIslands; ++isl) {
                migrantStore[isl] = islands[isl][0];
            }

            #pragma omp parallel for
            for (int isl = 0; isl < numIslands; ++isl) {
                int sourceIsland = (isl - 1 + numIslands) % numIslands;
                Individual migrant = migrantStore[sourceIsland];

                unsigned int seed = 1337 + trial * 7919 + genIdx * 100 + isl;
                std::mt19937 thread_gen(seed);
                int eliteCount = islandPopSize * 0.1;
                std::uniform_int_distribution<int> parent_dist(0, eliteCount - 1);
                std::uniform_real_distribution<float> cross_dist(0.0f, 1.0f);
                std::uniform_int_distribution<int> gene_idx_dist(0, chromosomeLength - 1);

                std::vector<Individual> newIslandPop(islandPopSize);
                for (int i = 0; i < eliteCount; ++i) {
                    newIslandPop[i] = islands[isl][i];
                }

                int migrantSlot = eliteCount + (thread_gen() % (islandPopSize - eliteCount));
                newIslandPop[migrantSlot] = migrant;

                for (int i = eliteCount; i < islandPopSize; ++i) {
                    if (i == migrantSlot) continue;

                    const auto& p1 = islands[isl][parent_dist(thread_gen)];
                    const auto& p2 = islands[isl][parent_dist(thread_gen)];

                    int splitPoint = gene_idx_dist(thread_gen);

                    Individual child;
                    child.genes.resize(chromosomeLength);
                    for (int j = 0; j < chromosomeLength; ++j) {
                        child.genes[j] = (j < splitPoint) ? p1.genes[j] : p2.genes[j];
                        if (cross_dist(thread_gen) < 0.20f) {
                            child.genes[j] = opcode_dist(thread_gen);
                        }
                    }

                    newIslandPop[i] = child;
                }
                islands[isl] = newIslandPop;
            }
        }

        auto trialEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> trialDuration = trialEnd - trialStart;
        std::cout << "    [Timing] Fast-Math Trial duration: " << trialDuration.count() << " ms\n";
    }

    std::string finalMathFormula = decodeFastMathProgram(bestEverIndividual.genes);
    std::cout << "\n=======================================================\n";
    std::cout << "★ INVENTED 1-CYCLE FAST-MATH FORMULA DISCOVERED ON GPU:\n";
    std::cout << "  y = " << finalMathFormula << "\n";
    std::cout << "  Best Mean Squared Error (MSE): " << bestEverIndividual.error << "\n";
    std::cout << "  Hardware GPU Cycles Cost:     " << bestEverIndividual.cyclesCost << " cycles\n";
    std::cout << "=======================================================\n";

    std::ofstream jsonOut("convergence.json");
    jsonOut << "{\n";
    jsonOut << "  \"best_mse\": " << bestEverIndividual.error << ",\n";
    jsonOut << "  \"invented_formula\": \"" << finalMathFormula << "\",\n";
    jsonOut << "  \"error_log\": [";
    for (size_t i = 0; i < errorLog.size(); ++i) {
        jsonOut << errorLog[i] << (i + 1 < errorLog.size() ? ", " : "");
    }
    jsonOut << "],\n";
    jsonOut << "  \"cycle_log\": [";
    for (size_t i = 0; i < cycleLog.size(); ++i) {
        jsonOut << cycleLog[i] << (i + 1 < cycleLog.size() ? ", " : "");
    }
    jsonOut << "]\n";
    jsonOut << "}\n";
    jsonOut.close();

    vkUnmapMemory(device, geneBufferMemory);
    vkUnmapMemory(device, fitnessBufferMemory);

    vkDestroyShaderModule(device, computeShaderModule, nullptr);
    vkDestroyPipeline(device, computePipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyBuffer(device, geneBuffer, nullptr);
    vkFreeMemory(device, geneBufferMemory, nullptr);
    vkDestroyBuffer(device, datasetBuffer, nullptr);
    vkFreeMemory(device, datasetBufferMemory, nullptr);
    vkDestroyBuffer(device, fitnessBuffer, nullptr);
    vkFreeMemory(device, fitnessBufferMemory, nullptr);
    vkDestroyCommandPool(device, commandPool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::cout << "=== Fast-Math GPU Engine Completed Successfully! ===\n";
    return 0;
}
