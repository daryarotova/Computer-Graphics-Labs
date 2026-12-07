#include "application.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <string>

namespace application {

namespace {

const int MAX_OBJECTS = 3;
int objectCount = 3;

struct ObjectState {
    glm::vec3 position;
    glm::vec3 rotation;
    glm::vec3 scale;
    glm::vec4 tint;
    glm::vec3 albedo;
    glm::vec3 specularColor;
    float shininess;
} objects[MAX_OBJECTS];

struct CameraState {
    glm::vec3 position{0.0f, 3.0f, 8.0f};
    glm::vec3 rotationDegrees{-20.556f, 0.0f, 0.0f};
    float fovDegrees = 45.0f;
};

CameraState camera;
bool useOrthographic = false;
float orthoSize = 1.5f;

struct DirectionalLightState {
    glm::vec3 rayDirection{-0.4f, -1.0f, -0.3f};
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
};

struct AmbientLightState {
    glm::vec3 color{1.0f};
    float intensity = 0.12f;
};

DirectionalLightState directionalLight;
AmbientLightState ambientLight;

struct PointLightState {
    glm::vec3 position;
    glm::vec3 color;
    float intensity;
};

std::vector<PointLightState> pointLights = {
    {glm::vec3(0.0f, 2.0f, 2.0f), glm::vec3(1.0f), 8.0f}
};
std::string pointLightError;

struct SpotLightState {
    glm::vec3 position;
    glm::vec3 rayDirection;
    glm::vec3 color;
    float intensity;
    float innerAngleDegrees;
    float outerAngleDegrees;
};

std::vector<SpotLightState> spotLights = {
    {glm::vec3(0.0f, 2.0f, 2.0f), glm::vec3(0.0f, -0.5f, -1.0f), glm::vec3(1.0f), 12.0f, 12.0f, 20.0f}
};
std::string spotLightError;

bool isAnimating = false;
float animTime = 0.0f;
float animSpeed = 1.0f;
float orbitRadius = 1.5f;
float orbitFrequency = 1.0f;
float verticalAmplitude = 0.5f;
float verticalFrequency = 2.0f;
float spinSpeed = 45.0f;

struct Vertex {
    glm::vec3 pos;
    glm::vec3 color;
    glm::vec3 normal;
};

std::vector<Vertex> makeVertices() {
    const glm::vec3 positions[] = {
        {-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f},
        { 0.5f, -0.5f,  0.5f}, {-0.5f, -0.5f,  0.5f},
        { 0.0f,  0.5f,  0.0f}
    };

    const uint16_t faces[][3] = {
        {0, 1, 2}, {0, 2, 3},
        {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}
    };
    const glm::vec3 interiorPoint(0.0f, -0.25f, 0.0f);

    std::vector<Vertex> verts;
    verts.reserve(18);
    for (const auto& face : faces) {
        const glm::vec3& p0 = positions[face[0]];
        const glm::vec3& p1 = positions[face[1]];
        const glm::vec3& p2 = positions[face[2]];
        glm::vec3 normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        const glm::vec3 faceCenter = (p0 + p1 + p2) / 3.0f;

        if (glm::dot(normal, faceCenter - interiorPoint) < 0.0f) {
            normal = -normal;
        }

        for (uint16_t vertexIndex : face) {
            const glm::vec3& pos = positions[vertexIndex];
            const glm::vec3 color(pos.x + 0.5f, pos.y + 0.5f, pos.z + 0.5f);
            verts.push_back({pos, color, normal});
        }
    }
    return verts;
}

const std::vector<Vertex> vertices = makeVertices();
const std::vector<uint16_t> indices = [] {
    std::vector<uint16_t> result;
    result.reserve(vertices.size());
    for (size_t i = 0; i < vertices.size(); ++i) {
        result.push_back(static_cast<uint16_t>(i));
    }
    return result;
}();

struct SceneUniforms {
    glm::mat4 viewProjection;
    glm::vec4 cameraPosition;
    glm::vec4 ambientColor;
    glm::vec4 directionalDirection;
    glm::vec4 directionalColor;
    glm::uvec4 lightCounts;
};

struct ObjectUniforms {
    glm::mat4 model;
    glm::mat4 normalMatrix;
    glm::vec4 tint;
    glm::vec4 albedo;
    glm::vec4 specularColor;
    glm::vec4 materialParams;
};

struct PointLightGpu {
    glm::vec4 position;
    glm::vec4 colorIntensity;
};

struct SpotLightGpu {
    glm::vec4 position;
    glm::vec4 rayDirection;
    glm::vec4 colorIntensity;
    glm::vec4 coneCosines;
};

struct MarkerVertex {
    glm::vec3 position;
};

struct MarkerPushConstants {
    glm::mat4 model;
    glm::vec4 color;
};

static_assert(sizeof(MarkerPushConstants) <= 128, "Marker push constants must fit Vulkan's minimum guaranteed size.");

std::vector<MarkerVertex> makeUnitSphereVertices() {
    constexpr uint32_t sectors = 20;
    constexpr uint32_t stacks = 12;
    constexpr float pi = 3.14159265358979323846f;
    std::vector<MarkerVertex> result;
    result.reserve(sectors * stacks * 6);

    auto spherePoint = [](float stackAngle, float sectorAngle) {
        const float ringRadius = std::sin(stackAngle);
        return glm::vec3(
            ringRadius * std::cos(sectorAngle),
            std::cos(stackAngle),
            ringRadius * std::sin(sectorAngle)
        );
    };

    for (uint32_t stack = 0; stack < stacks; ++stack) {
        const float stack0 = pi * static_cast<float>(stack) / static_cast<float>(stacks);
        const float stack1 = pi * static_cast<float>(stack + 1) / static_cast<float>(stacks);
        for (uint32_t sector = 0; sector < sectors; ++sector) {
            const float sector0 = 2.0f * pi * static_cast<float>(sector) / static_cast<float>(sectors);
            const float sector1 = 2.0f * pi * static_cast<float>(sector + 1) / static_cast<float>(sectors);
            const glm::vec3 p00 = spherePoint(stack0, sector0);
            const glm::vec3 p01 = spherePoint(stack0, sector1);
            const glm::vec3 p10 = spherePoint(stack1, sector0);
            const glm::vec3 p11 = spherePoint(stack1, sector1);
            result.insert(result.end(), {{p00}, {p10}, {p11}, {p00}, {p11}, {p01}});
        }
    }
    return result;
}

constexpr uint32_t CONE_LINE_SEGMENTS = 24;

std::vector<MarkerVertex> makeUnitConeLineVertices() {
    constexpr float twoPi = 6.28318530717958647692f;
    std::vector<MarkerVertex> result;
    result.reserve(2 + CONE_LINE_SEGMENTS * 4);
    result.push_back({glm::vec3(0.0f)});
    result.push_back({glm::vec3(0.0f, 0.0f, 1.0f)});

    for (uint32_t segment = 0; segment < CONE_LINE_SEGMENTS; ++segment) {
        const float angle0 = twoPi * static_cast<float>(segment) / static_cast<float>(CONE_LINE_SEGMENTS);
        const float angle1 = twoPi * static_cast<float>(segment + 1) / static_cast<float>(CONE_LINE_SEGMENTS);
        const glm::vec3 rim0(std::cos(angle0), std::sin(angle0), 1.0f);
        const glm::vec3 rim1(std::cos(angle1), std::sin(angle1), 1.0f);
        result.push_back({glm::vec3(0.0f)});
        result.push_back({rim0});
        result.push_back({rim0});
        result.push_back({rim1});
    }
    return result;
}

const std::vector<MarkerVertex> unitSphereVertices = makeUnitSphereVertices();
const std::vector<MarkerVertex> unitConeLineVertices = makeUnitConeLineVertices();

bool showLightMarkers = true;

SceneUniforms sceneUniformsPending{};
ObjectUniforms objectUniformsPending[MAX_OBJECTS]{};

VkBuffer vertexBuffer;
VmaAllocation vertexBufferAllocation;
VkBuffer indexBuffer;
VmaAllocation indexBufferAllocation;

VkBuffer sceneUniformBuffer;
VmaAllocation sceneUniformAllocation;
void* sceneUniformMapped;
VkBuffer objectUniformBuffers[MAX_OBJECTS];
VmaAllocation objectUniformAllocations[MAX_OBJECTS];
void* objectUniformMapped[MAX_OBJECTS];
VkBuffer pointLightBuffer;
VmaAllocation pointLightAllocation;
void* pointLightMapped;
size_t pointLightBufferCapacity;
size_t maxPointLightCount;
size_t spotLightBufferCapacity;
size_t maxSpotLightCount;
VkBuffer spotLightBuffer;
VmaAllocation spotLightAllocation;
void* spotLightMapped;

VkDescriptorSet sceneDescriptorSet;
VkDescriptorSet objectDescriptorSets[MAX_OBJECTS];

VkDescriptorSetLayout sceneDescriptorSetLayout;
VkDescriptorSetLayout objectDescriptorSetLayout;
VkDescriptorPool descriptorPool;
VkPipelineLayout pipelineLayout;
VkPipeline graphicsPipeline;
VkBuffer markerSphereBuffer;
VmaAllocation markerSphereBufferAllocation;
VkBuffer markerConeLineBuffer;
VmaAllocation markerConeLineBufferAllocation;
VkPipelineLayout markerPipelineLayout;
VkPipeline markerSpherePipeline;
VkPipeline markerLinePipeline;

bool ensurePointLightBufferCapacity(size_t requiredCount) {
    auto& context = graphics::internal::context;
    requiredCount = std::max<size_t>(requiredCount, 1);
    if (requiredCount <= pointLightBufferCapacity) {
        pointLightError.clear();
        return true;
    }
    if (requiredCount > maxPointLightCount) {
        pointLightError = "Point light limit for this Vulkan device has been reached.";
        return false;
    }

    size_t newCapacity = std::max<size_t>(pointLightBufferCapacity, 1);
    while (newCapacity < requiredCount) {
        if (newCapacity > maxPointLightCount / 2) {
            newCapacity = maxPointLightCount;
            break;
        }
        newCapacity *= 2;
    }
    if (newCapacity < requiredCount) {
        pointLightError = "Point light buffer cannot grow beyond the device storage-buffer limit.";
        return false;
    }

    const VkDeviceSize newBufferSize = static_cast<VkDeviceSize>(newCapacity) * sizeof(PointLightGpu);
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = newBufferSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer newBuffer = VK_NULL_HANDLE;
    VmaAllocation newAllocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocationInfo{};
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &newBuffer, &newAllocation, &allocationInfo) != VK_SUCCESS) {
        pointLightError = "Unable to allocate a larger point light storage buffer.";
        return false;
    }

    VkDescriptorBufferInfo bufferDescriptor{newBuffer, 0, newBufferSize};
    VkWriteDescriptorSet descriptorWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    descriptorWrite.dstSet = sceneDescriptorSet;
    descriptorWrite.dstBinding = 1;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.pBufferInfo = &bufferDescriptor;
    vkUpdateDescriptorSets(context.device, 1, &descriptorWrite, 0, nullptr);

    vmaDestroyBuffer(context.allocator, pointLightBuffer, pointLightAllocation);
    pointLightBuffer = newBuffer;
    pointLightAllocation = newAllocation;
    pointLightMapped = allocationInfo.pMappedData;
    pointLightBufferCapacity = newCapacity;
    pointLightError.clear();
    return true;
}

bool ensureSpotLightBufferCapacity(size_t requiredCount) {
    auto& context = graphics::internal::context;
    requiredCount = std::max<size_t>(requiredCount, 1);
    if (requiredCount <= spotLightBufferCapacity) {
        spotLightError.clear();
        return true;
    }
    if (requiredCount > maxSpotLightCount) {
        spotLightError = "Spot light limit for this Vulkan device has been reached.";
        return false;
    }

    size_t newCapacity = std::max<size_t>(spotLightBufferCapacity, 1);
    while (newCapacity < requiredCount) {
        if (newCapacity > maxSpotLightCount / 2) {
            newCapacity = maxSpotLightCount;
            break;
        }
        newCapacity *= 2;
    }
    if (newCapacity < requiredCount) {
        spotLightError = "Spot light buffer cannot grow beyond the device storage-buffer limit.";
        return false;
    }

    const VkDeviceSize newBufferSize = static_cast<VkDeviceSize>(newCapacity) * sizeof(SpotLightGpu);
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = newBufferSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer newBuffer = VK_NULL_HANDLE;
    VmaAllocation newAllocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocationInfo{};
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &newBuffer, &newAllocation, &allocationInfo) != VK_SUCCESS) {
        spotLightError = "Unable to allocate a larger spot light storage buffer.";
        return false;
    }

    VkDescriptorBufferInfo bufferDescriptor{newBuffer, 0, newBufferSize};
    VkWriteDescriptorSet descriptorWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    descriptorWrite.dstSet = sceneDescriptorSet;
    descriptorWrite.dstBinding = 2;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.pBufferInfo = &bufferDescriptor;
    vkUpdateDescriptorSets(context.device, 1, &descriptorWrite, 0, nullptr);

    vmaDestroyBuffer(context.allocator, spotLightBuffer, spotLightAllocation);
    spotLightBuffer = newBuffer;
    spotLightAllocation = newAllocation;
    spotLightMapped = allocationInfo.pMappedData;
    spotLightBufferCapacity = newCapacity;
    spotLightError.clear();
    return true;
}

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) { std::cerr << "Failed: " << filename << "\n"; return {}; }
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0); file.read(buffer.data(), fileSize);
    return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo createInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shaderModule;
    if (vkCreateShaderModule(graphics::internal::context.device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        std::cerr << "Failed to create shader module\n";
        return VK_NULL_HANDLE;
    }
    return shaderModule;
}

VkPipeline createMarkerPipeline(
    VkDevice device,
    VkRenderPass renderPass,
    VkPipelineLayout layout,
    VkShaderModule vertexShader,
    VkShaderModule fragmentShader,
    VkPrimitiveTopology topology
) {
    VkPipelineShaderStageCreateInfo shaderStages[2]{};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = vertexShader;
    shaderStages[0].pName = "main";
    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = fragmentShader;
    shaderStages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(MarkerVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attribute{};
    attribute.location = 0;
    attribute.binding = 0;
    attribute.format = VK_FORMAT_R32G32B32_SFLOAT;
    attribute.offset = offsetof(MarkerVertex, position);
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 1;
    vertexInput.pVertexAttributeDescriptions = &attribute;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    inputAssembly.topology = topology;

    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo colorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &blendAttachment;

    const VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo createInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    createInfo.stageCount = 2;
    createInfo.pStages = shaderStages;
    createInfo.pVertexInputState = &vertexInput;
    createInfo.pInputAssemblyState = &inputAssembly;
    createInfo.pViewportState = &viewport;
    createInfo.pRasterizationState = &rasterizer;
    createInfo.pMultisampleState = &multisampling;
    createInfo.pDepthStencilState = &depthStencil;
    createInfo.pColorBlendState = &colorBlend;
    createInfo.pDynamicState = &dynamicState;
    createInfo.layout = layout;
    createInfo.renderPass = renderPass;
    createInfo.subpass = 0;

    VkPipeline result = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &createInfo, nullptr, &result) != VK_SUCCESS) {
        std::cerr << "Failed to create unlit marker pipeline\n";
        return VK_NULL_HANDLE;
    }
    return result;
}

} // namespace

bool initialize() {
    auto& context = graphics::internal::context;

    VkPhysicalDeviceProperties deviceProperties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &deviceProperties);
    maxPointLightCount = static_cast<size_t>(deviceProperties.limits.maxStorageBufferRange / sizeof(PointLightGpu));
    maxSpotLightCount = static_cast<size_t>(deviceProperties.limits.maxStorageBufferRange / sizeof(SpotLightGpu));
    if (maxPointLightCount == 0 || maxSpotLightCount == 0) {
        std::cerr << "The selected Vulkan device cannot fit a light in a storage buffer\n";
        return false;
    }

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        objects[i].position = glm::vec3((i - 1) * 2.5f, 0.0f, 0.0f);
        objects[i].rotation = glm::vec3(0.0f, 45.0f, 0.0f);
        objects[i].scale = glm::vec3(1.0f);
        objects[i].tint = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
        objects[i].albedo = glm::vec3(1.0f);
        objects[i].specularColor = glm::vec3(1.0f);
        objects[i].shininess = 32.0f;
    }

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = sizeof(Vertex) * vertices.size();
    bufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo allocationInfo;
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &vertexBuffer, &vertexBufferAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create vertex buffer\n";
        return false;
    }
    memcpy(allocationInfo.pMappedData, vertices.data(), bufferInfo.size);
    vmaFlushAllocation(context.allocator, vertexBufferAllocation, 0, bufferInfo.size);

    bufferInfo.size = sizeof(uint16_t) * indices.size();
    bufferInfo.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &indexBuffer, &indexBufferAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create index buffer\n";
        return false;
    }
    memcpy(allocationInfo.pMappedData, indices.data(), bufferInfo.size);
    vmaFlushAllocation(context.allocator, indexBufferAllocation, 0, bufferInfo.size);

    VkBufferCreateInfo sceneUboInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    sceneUboInfo.size = sizeof(SceneUniforms);
    sceneUboInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (vmaCreateBuffer(context.allocator, &sceneUboInfo, &allocInfo, &sceneUniformBuffer, &sceneUniformAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create scene uniform buffer\n";
        return false;
    }
    sceneUniformMapped = allocationInfo.pMappedData;

    VkBufferCreateInfo objectUboInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    objectUboInfo.size = sizeof(ObjectUniforms);
    objectUboInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (vmaCreateBuffer(context.allocator, &objectUboInfo, &allocInfo, &objectUniformBuffers[i], &objectUniformAllocations[i], &allocationInfo) != VK_SUCCESS) {
            std::cerr << "Failed to create object uniform buffer " << i << "\n";
            return false;
        }
        objectUniformMapped[i] = allocationInfo.pMappedData;
    }

    VkBufferCreateInfo pointBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    pointBufferInfo.size = sizeof(PointLightGpu);
    pointBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vmaCreateBuffer(context.allocator, &pointBufferInfo, &allocInfo, &pointLightBuffer, &pointLightAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create point light storage buffer\n";
        return false;
    }
    pointLightMapped = allocationInfo.pMappedData;
    pointLightBufferCapacity = 1;
    const PointLightGpu emptyPointLight{};
    memcpy(pointLightMapped, &emptyPointLight, sizeof(emptyPointLight));
    vmaFlushAllocation(context.allocator, pointLightAllocation, 0, sizeof(emptyPointLight));

    VkBufferCreateInfo spotBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    spotBufferInfo.size = sizeof(SpotLightGpu);
    spotBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vmaCreateBuffer(context.allocator, &spotBufferInfo, &allocInfo, &spotLightBuffer, &spotLightAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create spot light storage buffer\n";
        return false;
    }
    spotLightMapped = allocationInfo.pMappedData;
    spotLightBufferCapacity = 1;
    const SpotLightGpu emptySpotLight{};
    memcpy(spotLightMapped, &emptySpotLight, sizeof(emptySpotLight));
    vmaFlushAllocation(context.allocator, spotLightAllocation, 0, sizeof(emptySpotLight));

    auto createMarkerVertexBuffer = [&](const std::vector<MarkerVertex>& data, VkBuffer& buffer, VmaAllocation& allocation) {
        VkBufferCreateInfo markerBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        markerBufferInfo.size = sizeof(MarkerVertex) * data.size();
        markerBufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VmaAllocationInfo markerAllocationInfo{};
        if (vmaCreateBuffer(context.allocator, &markerBufferInfo, &allocInfo, &buffer, &allocation, &markerAllocationInfo) != VK_SUCCESS) {
            return false;
        }
        memcpy(markerAllocationInfo.pMappedData, data.data(), markerBufferInfo.size);
        vmaFlushAllocation(context.allocator, allocation, 0, markerBufferInfo.size);
        return true;
    };
    if (!createMarkerVertexBuffer(unitSphereVertices, markerSphereBuffer, markerSphereBufferAllocation)) {
        std::cerr << "Failed to create marker sphere vertex buffer\n";
        return false;
    }
    if (!createMarkerVertexBuffer(unitConeLineVertices, markerConeLineBuffer, markerConeLineBufferAllocation)) {
        std::cerr << "Failed to create marker cone line vertex buffer\n";
        return false;
    }

    VkDescriptorSetLayoutBinding sceneBindings[3]{};
    sceneBindings[0].binding = 0;
    sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sceneBindings[0].descriptorCount = 1;
    sceneBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    for (uint32_t binding = 1; binding <= 2; ++binding) {
        sceneBindings[binding].binding = binding;
        sceneBindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sceneBindings[binding].descriptorCount = 1;
        sceneBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sceneLayoutInfo.bindingCount = 3;
    sceneLayoutInfo.pBindings = sceneBindings;
    if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr, &sceneDescriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    VkDescriptorSetLayoutBinding objectBinding{};
    objectBinding.binding = 0;
    objectBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    objectBinding.descriptorCount = 1;
    objectBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo objectLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    objectLayoutInfo.bindingCount = 1;
    objectLayoutInfo.pBindings = &objectBinding;
    if (vkCreateDescriptorSetLayout(context.device, &objectLayoutInfo, nullptr, &objectDescriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create object descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize poolSizes[2]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = MAX_OBJECTS + 1;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 2;

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = MAX_OBJECTS + 1;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo sceneAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sceneAllocInfo.descriptorPool = descriptorPool;
    sceneAllocInfo.descriptorSetCount = 1;
    sceneAllocInfo.pSetLayouts = &sceneDescriptorSetLayout;
    if (vkAllocateDescriptorSets(context.device, &sceneAllocInfo, &sceneDescriptorSet) != VK_SUCCESS) {
        std::cerr << "Failed to allocate scene descriptor set\n";
        return false;
    }

    std::vector<VkDescriptorSetLayout> objectLayouts(MAX_OBJECTS, objectDescriptorSetLayout);
    VkDescriptorSetAllocateInfo objectAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    objectAllocInfo.descriptorPool = descriptorPool;
    objectAllocInfo.descriptorSetCount = MAX_OBJECTS;
    objectAllocInfo.pSetLayouts = objectLayouts.data();
    if (vkAllocateDescriptorSets(context.device, &objectAllocInfo, objectDescriptorSets) != VK_SUCCESS) {
        std::cerr << "Failed to allocate object descriptor sets\n";
        return false;
    }

    VkDescriptorBufferInfo sceneBufferInfos[3]{};
    sceneBufferInfos[0] = {sceneUniformBuffer, 0, sizeof(SceneUniforms)};
    sceneBufferInfos[1] = {pointLightBuffer, 0, sizeof(PointLightGpu)};
    sceneBufferInfos[2] = {spotLightBuffer, 0, sizeof(SpotLightGpu)};
    VkWriteDescriptorSet sceneWrites[3]{};
    for (uint32_t binding = 0; binding < 3; ++binding) {
        sceneWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sceneWrites[binding].dstSet = sceneDescriptorSet;
        sceneWrites[binding].dstBinding = binding;
        sceneWrites[binding].descriptorType = binding == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sceneWrites[binding].descriptorCount = 1;
        sceneWrites[binding].pBufferInfo = &sceneBufferInfos[binding];
    }
    vkUpdateDescriptorSets(context.device, 3, sceneWrites, 0, nullptr);

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        VkDescriptorBufferInfo objectBufferInfo{objectUniformBuffers[i], 0, sizeof(ObjectUniforms)};
        VkWriteDescriptorSet objectWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        objectWrite.dstSet = objectDescriptorSets[i];
        objectWrite.dstBinding = 0;
        objectWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        objectWrite.descriptorCount = 1;
        objectWrite.pBufferInfo = &objectBufferInfo;
        vkUpdateDescriptorSets(context.device, 1, &objectWrite, 0, nullptr);
    }

    auto vertShaderCode = readFile("shaders/shader.vert.spv");
    auto fragShaderCode = readFile("shaders/shader.frag.spv");
    VkShaderModule vertShaderModule = createShaderModule(vertShaderCode);
    VkShaderModule fragShaderModule = createShaderModule(fragShaderCode);
    if (vertShaderModule == VK_NULL_HANDLE || fragShaderModule == VK_NULL_HANDLE) {
        std::cerr << "Failed to load shaders\n";
        if (vertShaderModule != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        if (fragShaderModule != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo vertShaderStageInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    vertShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT; vertShaderStageInfo.module = vertShaderModule; vertShaderStageInfo.pName = "main";
    VkPipelineShaderStageCreateInfo fragShaderStageInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    fragShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT; fragShaderStageInfo.module = fragShaderModule; fragShaderStageInfo.pName = "main";
    VkPipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

    VkVertexInputBindingDescription bindingDescription{};
    bindingDescription.binding = 0; bindingDescription.stride = sizeof(Vertex); bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attributeDescriptions[3]{};
    attributeDescriptions[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
    attributeDescriptions[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)};
    attributeDescriptions[2] = {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInputInfo.vertexBindingDescriptionCount = 1; vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount = 3; vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewportState{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewportState.viewportCount = 1; viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL; rasterizer.lineWidth = 1.0f; rasterizer.cullMode = VK_CULL_MODE_NONE; rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencil.depthTestEnable = VK_TRUE; depthStencil.depthWriteEnable = VK_TRUE; depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo colorBlending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlending.attachmentCount = 1; colorBlending.pAttachments = &colorBlendAttachment;

    std::vector<VkDynamicState> dynamicStates = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamicState{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()); dynamicState.pDynamicStates = dynamicStates.data();

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    const VkDescriptorSetLayout setLayouts[] = {sceneDescriptorSetLayout, objectDescriptorSetLayout};
    pipelineLayoutInfo.setLayoutCount = 2; pipelineLayoutInfo.pSetLayouts = setLayouts;
    if (vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create pipeline layout\n";
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    VkGraphicsPipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipelineInfo.stageCount = 2; pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInputInfo; pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState; pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling; pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending; pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout; pipelineInfo.renderPass = context.render_pass; pipelineInfo.subpass = 0;
    if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphicsPipeline) != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    auto markerVertShaderCode = readFile("shaders/marker.vert.spv");
    auto markerFragShaderCode = readFile("shaders/marker.frag.spv");
    VkShaderModule markerVertShaderModule = createShaderModule(markerVertShaderCode);
    VkShaderModule markerFragShaderModule = createShaderModule(markerFragShaderCode);
    if (markerVertShaderModule == VK_NULL_HANDLE || markerFragShaderModule == VK_NULL_HANDLE) {
        std::cerr << "Failed to load unlit marker shaders\n";
        if (markerVertShaderModule != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, markerVertShaderModule, nullptr);
        if (markerFragShaderModule != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, markerFragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    VkPushConstantRange markerPushConstantRange{};
    markerPushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    markerPushConstantRange.offset = 0;
    markerPushConstantRange.size = sizeof(MarkerPushConstants);
    VkPipelineLayoutCreateInfo markerLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    markerLayoutInfo.setLayoutCount = 1;
    markerLayoutInfo.pSetLayouts = &sceneDescriptorSetLayout;
    markerLayoutInfo.pushConstantRangeCount = 1;
    markerLayoutInfo.pPushConstantRanges = &markerPushConstantRange;
    if (vkCreatePipelineLayout(context.device, &markerLayoutInfo, nullptr, &markerPipelineLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create marker pipeline layout\n";
        vkDestroyShaderModule(context.device, markerFragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, markerVertShaderModule, nullptr);
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    markerSpherePipeline = createMarkerPipeline(
        context.device, context.render_pass, markerPipelineLayout,
        markerVertShaderModule, markerFragShaderModule, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
    );
    markerLinePipeline = createMarkerPipeline(
        context.device, context.render_pass, markerPipelineLayout,
        markerVertShaderModule, markerFragShaderModule, VK_PRIMITIVE_TOPOLOGY_LINE_LIST
    );
    vkDestroyShaderModule(context.device, markerFragShaderModule, nullptr);
    vkDestroyShaderModule(context.device, markerVertShaderModule, nullptr);
    if (markerSpherePipeline == VK_NULL_HANDLE || markerLinePipeline == VK_NULL_HANDLE) {
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
    vkDestroyShaderModule(context.device, vertShaderModule, nullptr);

    return true;
}

void shutdown() {
    auto& context = graphics::internal::context;
    if (context.device != VK_NULL_HANDLE && context.graphics_queue != VK_NULL_HANDLE) {
        vkQueueWaitIdle(context.graphics_queue);
    }
    if (graphicsPipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, graphicsPipeline, nullptr);
    if (markerSpherePipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, markerSpherePipeline, nullptr);
    if (markerLinePipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, markerLinePipeline, nullptr);
    if (pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    if (markerPipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(context.device, markerPipelineLayout, nullptr);
    if (descriptorPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    if (sceneDescriptorSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(context.device, sceneDescriptorSetLayout, nullptr);
    if (objectDescriptorSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(context.device, objectDescriptorSetLayout, nullptr);

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (context.allocator != VK_NULL_HANDLE && objectUniformBuffers[i] != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, objectUniformBuffers[i], objectUniformAllocations[i]);
        }
    }
    if (context.allocator != VK_NULL_HANDLE && sceneUniformBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, sceneUniformBuffer, sceneUniformAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && pointLightBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, pointLightBuffer, pointLightAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && spotLightBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, spotLightBuffer, spotLightAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && markerSphereBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, markerSphereBuffer, markerSphereBufferAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && markerConeLineBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, markerConeLineBuffer, markerConeLineBufferAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && indexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, indexBuffer, indexBufferAllocation);
    }
    if (context.allocator != VK_NULL_HANDLE && vertexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, vertexBuffer, vertexBufferAllocation);
    }
}

void update([[maybe_unused]] double time) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(320, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Multiple Pyramids");
    ImGui::PushItemWidth(140); 

    ImGui::Text("Scene Settings");
    ImGui::SliderInt("Object Count", &objectCount, 1, MAX_OBJECTS);
    ImGui::Checkbox("Show Light Markers", &showLightMarkers);
    ImGui::Separator();

    if (ImGui::CollapsingHeader("Camera & Projection")) {
        ImGui::Checkbox("Orthographic", &useOrthographic);
        if (useOrthographic) ImGui::SliderFloat("Ortho Size", &orthoSize, 0.5f, 5.0f);
        else ImGui::SliderFloat("Field of View", &camera.fovDegrees, 30.0f, 90.0f);

        ImGui::Text("Camera Position (x, y, z)");
        ImGui::SliderFloat3("##cameraPosition", &camera.position.x, -20.0f, 20.0f);

        ImGui::Text("Camera Rotation (pitch, yaw, roll)");
        ImGui::SliderFloat3("##cameraRotation", &camera.rotationDegrees.x, -180.0f, 180.0f);
    }

    if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Directional Light Ray Direction");
        ImGui::SliderFloat3("##directionalRayDirection", &directionalLight.rayDirection.x, -1.0f, 1.0f);
        ImGui::ColorEdit3("Directional Light Color", &directionalLight.color.x);
        ImGui::SliderFloat("Directional Light Intensity", &directionalLight.intensity, 0.0f, 5.0f);

        ImGui::Separator();
        ImGui::Text("Ambient Light");
        ImGui::ColorEdit3("Ambient Color", &ambientLight.color.x);
        ImGui::SliderFloat("Ambient Intensity", &ambientLight.intensity, 0.0f, 2.0f);

        ImGui::Separator();
        ImGui::Text("Point Lights");
        if (ImGui::Button("Add Point Light")) {
            if (pointLights.size() < maxPointLightCount) {
                pointLights.push_back({glm::vec3(0.0f, 2.0f, 2.0f), glm::vec3(1.0f), 8.0f});
                pointLightError.clear();
            } else {
                pointLightError = "Point light limit for this Vulkan device has been reached.";
            }
        }
        if (!pointLightError.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.25f, 1.0f), "%s", pointLightError.c_str());
        }
        for (size_t i = 0; i < pointLights.size();) {
            ImGui::PushID(static_cast<int>(i));
            bool removePointLight = false;
            if (ImGui::TreeNode("Point Light", "Point Light %d", static_cast<int>(i + 1))) {
                ImGui::DragFloat3("Position", &pointLights[i].position.x, 0.1f);
                ImGui::ColorEdit3("Color", &pointLights[i].color.x);
                ImGui::DragFloat("Intensity", &pointLights[i].intensity, 0.1f, 0.0f, 0.0f, "%.2f");
                pointLights[i].intensity = std::max(pointLights[i].intensity, 0.0f);
                removePointLight = ImGui::SmallButton("Remove Point Light");
                ImGui::TreePop();
            }
            ImGui::PopID();
            if (removePointLight) {
                pointLights.erase(pointLights.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }

        ImGui::Separator();
        ImGui::Text("Spot Lights");
        if (ImGui::Button("Add Spot Light")) {
            if (spotLights.size() < maxSpotLightCount) {
                spotLights.push_back({
                    glm::vec3(0.0f, 2.0f, 2.0f),
                    glm::vec3(0.0f, -0.5f, -1.0f),
                    glm::vec3(1.0f),
                    12.0f,
                    12.0f,
                    20.0f
                });
                spotLightError.clear();
            } else {
                spotLightError = "Spot light limit for this Vulkan device has been reached.";
            }
        }
        if (!spotLightError.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.25f, 1.0f), "%s", spotLightError.c_str());
        }
        for (size_t i = 0; i < spotLights.size();) {
            ImGui::PushID(static_cast<int>(i));
            bool removeSpotLight = false;
            if (ImGui::TreeNode("Spot Light", "Spot Light %d", static_cast<int>(i + 1))) {
                ImGui::DragFloat3("Position", &spotLights[i].position.x, 0.1f);
                ImGui::DragFloat3("Ray Direction", &spotLights[i].rayDirection.x, 0.05f);
                ImGui::ColorEdit3("Color", &spotLights[i].color.x);
                ImGui::DragFloat("Intensity", &spotLights[i].intensity, 0.1f, 0.0f, 0.0f, "%.2f");
                spotLights[i].intensity = std::max(spotLights[i].intensity, 0.0f);

                if (ImGui::SliderFloat("Inner Cone Angle", &spotLights[i].innerAngleDegrees, 1.0f, 88.0f)) {
                    spotLights[i].outerAngleDegrees = std::max(
                        spotLights[i].outerAngleDegrees,
                        spotLights[i].innerAngleDegrees + 1.0f
                    );
                }
                ImGui::SliderFloat(
                    "Outer Cone Angle",
                    &spotLights[i].outerAngleDegrees,
                    spotLights[i].innerAngleDegrees + 1.0f,
                    89.0f
                );

                removeSpotLight = ImGui::SmallButton("Remove Spot Light");
                ImGui::TreePop();
            }
            ImGui::PopID();
            if (removeSpotLight) {
                spotLights.erase(spotLights.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    if (ImGui::CollapsingHeader("Animation")) {
        if (ImGui::Button(isAnimating ? "Pause" : "Play")) isAnimating = !isAnimating;
        ImGui::SameLine();
        if (ImGui::Button("Restart")) {
            animTime = 0.0f;
            isAnimating = true;
        }
        
        ImGui::SliderFloat("Speed", &animSpeed, 0.0f, 3.0f);
        ImGui::SliderFloat("Orbit Radius", &orbitRadius, 0.0f, 4.0f);
        ImGui::SliderFloat("Orbit Frequency##Orbit", &orbitFrequency, 0.1f, 5.0f);
        ImGui::SliderFloat("Vertical Amplitude", &verticalAmplitude, 0.0f, 2.0f);
        ImGui::SliderFloat("Vertical Frequency##Vert", &verticalFrequency, 0.1f, 5.0f);
        ImGui::SliderFloat("Spin Speed", &spinSpeed, -180.0f, 180.0f);
    }

    if (ImGui::CollapsingHeader("Objects", ImGuiTreeNodeFlags_DefaultOpen)) {
        for (int i = 0; i < objectCount; ++i) {
            ImGui::PushID(i);
            if (ImGui::TreeNode((void*)(intptr_t)i, "Pyramid %d", i + 1)) {
                ImGui::Text("Position (x, y, z)");
                ImGui::SliderFloat3("##pos", &objects[i].position.x, -5.0f, 5.0f);
                
                ImGui::Text("Rotation (x, y, z)");
                ImGui::SliderFloat3("##rot", &objects[i].rotation.x, -180.0f, 180.0f);

                ImGui::Text("Scale (x, y, z)");
                ImGui::SliderFloat3("##scale", &objects[i].scale.x, 0.1f, 3.0f);
                
                ImGui::Text("Tint Color");
                ImGui::ColorEdit3("##tint", &objects[i].tint.x, ImGuiColorEditFlags_NoInputs);

                ImGui::Text("Material");
                ImGui::ColorEdit3("Albedo", &objects[i].albedo.x);
                ImGui::ColorEdit3("Specular Color", &objects[i].specularColor.x);
                ImGui::SliderFloat("Shininess", &objects[i].shininess, 1.0f, 256.0f);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }
    
    ImGui::PopItemWidth();
    ImGui::End();

    if (isAnimating) {
        animTime += ImGui::GetIO().DeltaTime * animSpeed;
    }

    auto& context = graphics::internal::context;
    const auto& extent = context.swapchain_extent;
    if (extent.width == 0 || extent.height == 0) {
        return;
    }

    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);

    glm::mat4 proj;
    if (useOrthographic) {
        proj = glm::orthoRH_ZO(-orthoSize * aspect, orthoSize * aspect, -orthoSize, orthoSize, 0.1f, 100.0f);
    } else {
        proj = glm::perspectiveRH_ZO(glm::radians(camera.fovDegrees), aspect, 0.1f, 100.0f);
    }
    proj[1][1] *= -1.0f;

    glm::mat4 cameraTransform = glm::translate(glm::mat4(1.0f), camera.position);
    cameraTransform = glm::rotate(cameraTransform, glm::radians(camera.rotationDegrees.y), glm::vec3(0.0f, 1.0f, 0.0f));
    cameraTransform = glm::rotate(cameraTransform, glm::radians(camera.rotationDegrees.x), glm::vec3(1.0f, 0.0f, 0.0f));
    cameraTransform = glm::rotate(cameraTransform, glm::radians(camera.rotationDegrees.z), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 view = glm::inverse(cameraTransform);

    glm::vec3 rayDirection = directionalLight.rayDirection;
    const float rayDirectionLengthSquared = glm::dot(rayDirection, rayDirection);
    if (rayDirectionLengthSquared < 1.0e-6f) {
        rayDirection = glm::vec3(0.0f, -1.0f, 0.0f);
    } else {
        rayDirection /= std::sqrt(rayDirectionLengthSquared);
    }

    SceneUniforms scene_data{};
    scene_data.viewProjection = proj * view;
    scene_data.cameraPosition = glm::vec4(camera.position, 1.0f);
    scene_data.ambientColor = glm::vec4(ambientLight.color, ambientLight.intensity);
    scene_data.directionalDirection = glm::vec4(rayDirection, 0.0f);
    scene_data.directionalColor = glm::vec4(directionalLight.color, directionalLight.intensity);
    scene_data.lightCounts = glm::uvec4(
        static_cast<uint32_t>(pointLights.size()),
        static_cast<uint32_t>(spotLights.size()),
        0,
        0
    );
    sceneUniformsPending = scene_data;

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (isAnimating) {
            float phase = i * 2.0f;
            objects[i].position.x = orbitRadius * cos(animTime * orbitFrequency + phase);
            objects[i].position.z = orbitRadius * sin(animTime * orbitFrequency + phase);
            objects[i].position.y = verticalAmplitude * sin(animTime * verticalFrequency + phase);
            
            objects[i].rotation.y = std::fmod(animTime * spinSpeed, 360.0f);
            if (objects[i].rotation.y > 180.0f) objects[i].rotation.y -= 360.0f;
            if (objects[i].rotation.y < -180.0f) objects[i].rotation.y += 360.0f;
        }

        glm::mat4 model = glm::mat4(1.0f);
        model = glm::translate(model, objects[i].position);
        model = glm::rotate(model, glm::radians(objects[i].rotation.x), glm::vec3(1, 0, 0));
        model = glm::rotate(model, glm::radians(objects[i].rotation.y), glm::vec3(0, 1, 0));
        model = glm::rotate(model, glm::radians(objects[i].rotation.z), glm::vec3(0, 0, 1));
        model = glm::scale(model, objects[i].scale);

        ObjectUniforms object_data{};
        object_data.model = model;
        object_data.normalMatrix = glm::transpose(glm::inverse(model));
        object_data.tint = objects[i].tint;
        object_data.albedo = glm::vec4(objects[i].albedo, 1.0f);
        object_data.specularColor = glm::vec4(objects[i].specularColor, 1.0f);
        object_data.materialParams = glm::vec4(objects[i].shininess, 0.0f, 0.0f, 0.0f);

        objectUniformsPending[i] = object_data;
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;

    ensurePointLightBufferCapacity(pointLights.size());
    ensureSpotLightBufferCapacity(spotLights.size());
    const size_t activePointLightCount = std::min(pointLights.size(), pointLightBufferCapacity);
    std::vector<PointLightGpu> pointLightData;
    pointLightData.reserve(activePointLightCount);
    for (size_t i = 0; i < activePointLightCount; ++i) {
        pointLightData.push_back({
            glm::vec4(pointLights[i].position, 1.0f),
            glm::vec4(pointLights[i].color, std::max(pointLights[i].intensity, 0.0f))
        });
    }
    if (pointLightData.empty()) {
        const PointLightGpu emptyPointLight{};
        memcpy(pointLightMapped, &emptyPointLight, sizeof(emptyPointLight));
    } else {
        memcpy(pointLightMapped, pointLightData.data(), pointLightData.size() * sizeof(PointLightGpu));
    }
    const VkDeviceSize pointLightUploadSize = static_cast<VkDeviceSize>(std::max<size_t>(pointLightData.size(), 1)) * sizeof(PointLightGpu);
    vmaFlushAllocation(context.allocator, pointLightAllocation, 0, pointLightUploadSize);

    const size_t activeSpotLightCount = std::min(spotLights.size(), spotLightBufferCapacity);
    std::vector<SpotLightGpu> spotLightData;
    spotLightData.reserve(activeSpotLightCount);
    for (size_t i = 0; i < activeSpotLightCount; ++i) {
        glm::vec3 rayDirection = spotLights[i].rayDirection;
        const float directionLengthSquared = glm::dot(rayDirection, rayDirection);
        if (directionLengthSquared < 1.0e-6f) {
            rayDirection = glm::vec3(0.0f, -1.0f, 0.0f);
        } else {
            rayDirection /= std::sqrt(directionLengthSquared);
        }

        const float innerAngle = glm::radians(spotLights[i].innerAngleDegrees);
        const float outerAngle = glm::radians(spotLights[i].outerAngleDegrees);
        spotLightData.push_back({
            glm::vec4(spotLights[i].position, 1.0f),
            glm::vec4(rayDirection, 0.0f),
            glm::vec4(spotLights[i].color, std::max(spotLights[i].intensity, 0.0f)),
            glm::vec4(std::cos(outerAngle), std::cos(innerAngle), 0.0f, 0.0f)
        });
    }
    if (spotLightData.empty()) {
        const SpotLightGpu emptySpotLight{};
        memcpy(spotLightMapped, &emptySpotLight, sizeof(emptySpotLight));
    } else {
        memcpy(spotLightMapped, spotLightData.data(), spotLightData.size() * sizeof(SpotLightGpu));
    }
    const VkDeviceSize spotLightUploadSize = static_cast<VkDeviceSize>(std::max<size_t>(spotLightData.size(), 1)) * sizeof(SpotLightGpu);
    vmaFlushAllocation(context.allocator, spotLightAllocation, 0, spotLightUploadSize);

    sceneUniformsPending.lightCounts.x = static_cast<uint32_t>(activePointLightCount);
    sceneUniformsPending.lightCounts.y = static_cast<uint32_t>(activeSpotLightCount);
    memcpy(sceneUniformMapped, &sceneUniformsPending, sizeof(sceneUniformsPending));
    vmaFlushAllocation(context.allocator, sceneUniformAllocation, 0, sizeof(sceneUniformsPending));
    for (int i = 0; i < MAX_OBJECTS; ++i) {
        memcpy(objectUniformMapped[i], &objectUniformsPending[i], sizeof(ObjectUniforms));
        vmaFlushAllocation(context.allocator, objectUniformAllocations[i], 0, sizeof(ObjectUniforms));
    }

    if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) return;
    const VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(fd.command_buffer, &beginInfo) != VK_SUCCESS) return;

    const VkClearValue clear_values[] = {
        { .color = { .float32 = { 0.1f, 0.1f, 0.1f, 1.0f } } }, { .depthStencil = { 1.0f, 0 } },
    };
    const VkRenderPassBeginInfo renderPassInfo{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = context.render_pass, .framebuffer = fd.framebuffer,
        .renderArea = { .extent = context.swapchain_extent }, .clearValueCount = 2, .pClearValues = clear_values,
    };

    vkCmdBeginRenderPass(fd.command_buffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);
    
    VkViewport viewport{0, 0, (float)context.swapchain_extent.width, (float)context.swapchain_extent.height, 0, 1};
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    VkRect2D scissor{{0, 0}, context.swapchain_extent};
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT16);

    for (int i = 0; i < objectCount; ++i) {
        const VkDescriptorSet descriptorSets[] = {sceneDescriptorSet, objectDescriptorSets[i]};
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 2, descriptorSets, 0, nullptr);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
    }

    if (showLightMarkers) {
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipelineLayout,
            0, 1, &sceneDescriptorSet, 0, nullptr
        );
        VkDeviceSize markerOffset = 0;
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerSpherePipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &markerSphereBuffer, &markerOffset);

        auto drawSphereMarker = [&](const glm::vec3& position, const glm::vec3& color, float radius) {
            MarkerPushConstants push{};
            push.model = glm::translate(glm::mat4(1.0f), position);
            push.model = glm::scale(push.model, glm::vec3(radius));
            push.color = glm::vec4(color, 1.0f);
            vkCmdPushConstants(
                fd.command_buffer, markerPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(push), &push
            );
            vkCmdDraw(fd.command_buffer, static_cast<uint32_t>(unitSphereVertices.size()), 1, 0, 0);
        };

        for (const PointLightState& light : pointLights) {
            drawSphereMarker(light.position, light.color, 0.12f);
        }
        for (const SpotLightState& light : spotLights) {
            drawSphereMarker(light.position, light.color, 0.14f);
        }

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerLinePipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &markerConeLineBuffer, &markerOffset);
        const uint32_t coneVertexCount = static_cast<uint32_t>(unitConeLineVertices.size() - 2);
        constexpr float coneLength = 1.0f;
        for (const SpotLightState& light : spotLights) {
            glm::vec3 rayDirection = light.rayDirection;
            const float directionLengthSquared = glm::dot(rayDirection, rayDirection);
            if (directionLengthSquared < 1.0e-6f) {
                rayDirection = glm::vec3(0.0f, -1.0f, 0.0f);
            } else {
                rayDirection /= std::sqrt(directionLengthSquared);
            }

            const glm::vec3 referenceUp = std::abs(glm::dot(rayDirection, glm::vec3(0.0f, 1.0f, 0.0f))) > 0.98f
                ? glm::vec3(1.0f, 0.0f, 0.0f)
                : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec3 right = glm::normalize(glm::cross(rayDirection, referenceUp));
            const glm::vec3 up = glm::normalize(glm::cross(right, rayDirection));

            auto makeConeModel = [&](float angleDegrees) {
                const float radius = coneLength * std::tan(glm::radians(angleDegrees));
                glm::mat4 model(1.0f);
                model[0] = glm::vec4(right * radius, 0.0f);
                model[1] = glm::vec4(up * radius, 0.0f);
                model[2] = glm::vec4(rayDirection * coneLength, 0.0f);
                model[3] = glm::vec4(light.position, 1.0f);
                return model;
            };

            MarkerPushConstants axisPush{};
            axisPush.model = makeConeModel(0.0f);
            axisPush.color = glm::vec4(light.color, 1.0f);
            vkCmdPushConstants(
                fd.command_buffer, markerPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(axisPush), &axisPush
            );
            vkCmdDraw(fd.command_buffer, 2, 1, 0, 0);

            MarkerPushConstants outerConePush{};
            outerConePush.model = makeConeModel(light.outerAngleDegrees);
            outerConePush.color = glm::vec4(light.color * 0.65f, 1.0f);
            vkCmdPushConstants(
                fd.command_buffer, markerPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(outerConePush), &outerConePush
            );
            vkCmdDraw(fd.command_buffer, coneVertexCount, 1, 2, 0);

            MarkerPushConstants innerConePush{};
            innerConePush.model = makeConeModel(light.innerAngleDegrees);
            innerConePush.color = glm::vec4(light.color, 1.0f);
            vkCmdPushConstants(
                fd.command_buffer, markerPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(innerConePush), &innerConePush
            );
            vkCmdDraw(fd.command_buffer, coneVertexCount, 1, 2, 0);
        }
    }

    vkCmdEndRenderPass(fd.command_buffer);
    if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
        std::cerr << "Failed to record command buffer\n";
    }
}

} // namespace application
