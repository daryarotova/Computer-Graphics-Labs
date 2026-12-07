#include "application.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <string>
#include "lodepng.h"

namespace application {

namespace {

constexpr int PYRAMID_OBJECT_COUNT = 3;
constexpr int FLOOR_OBJECT = 3;
constexpr int BACK_WALL_OBJECT = 4;
constexpr int LEFT_WALL_OBJECT = 5;
constexpr int MAX_OBJECTS = 6;

int objectCount = PYRAMID_OBJECT_COUNT;

constexpr int TEXTURE_COUNT = 5;
constexpr int PYRAMID_TEXTURE_COUNT = 3;

constexpr uint32_t PYRAMID_INDEX_COUNT = 18;
constexpr uint32_t PLANE_FIRST_INDEX = 18;
constexpr uint32_t PLANE_INDEX_COUNT = 6;
constexpr uint32_t SHADOW_MAP_SIZE = 2048;

const char* const texturePaths[TEXTURE_COUNT] = {
    "assets/textures/abstract_orange.png",
    "assets/textures/landscape.png",
    "assets/textures/multicolor.png",
    "assets/textures/wall_blue.png",
    "assets/textures/wood_floor.png"
};

const char* const pyramidTextureNames[PYRAMID_TEXTURE_COUNT] = {
    "Orange abstract",
    "Landscape",
    "Multicolor"
};

struct ObjectState {
    glm::vec3 position;
    glm::vec3 rotation;
    glm::vec3 scale;
    glm::vec4 tint;
    glm::vec3 albedo;
    glm::vec3 specularColor;
    float shininess;
    int textureIndex = 0;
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
float shadowArea = 18.0f;
float shadowDepthBias = 1.25f;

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

bool scrollTextures = false;
float textureTime = 0.0f;
glm::vec2 textureScrollSpeed(0.15f, 0.0f);

bool useMeltBlur = false;
float meltTime = 0.0f;
float warpStrength = 0.035f;
float blurRadius = 1.5f;

struct Vertex {
    glm::vec3 pos;
    glm::vec3 color;
    glm::vec3 normal;
    glm::vec2 uv;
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
    for (size_t faceIndex = 0; faceIndex < 6; ++faceIndex) {
        const auto& face = faces[faceIndex];
        const glm::vec3& p0 = positions[face[0]];
        const glm::vec3& p1 = positions[face[1]];
        const glm::vec3& p2 = positions[face[2]];
        glm::vec3 normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        const glm::vec3 faceCenter = (p0 + p1 + p2) / 3.0f;

        if (glm::dot(normal, faceCenter - interiorPoint) < 0.0f) {
            normal = -normal;
        }

        for (size_t cornerIndex = 0; cornerIndex < 3; ++cornerIndex) {
            const glm::vec3& pos = positions[face[cornerIndex]];
            const glm::vec3 color(pos.x + 0.5f, pos.y + 0.5f, pos.z + 0.5f);

            glm::vec2 uv;
            if (faceIndex < 2) {
                uv = glm::vec2(pos.x + 0.5f, pos.z + 0.5f);
            } else if (cornerIndex == 2) {
                uv = glm::vec2(0.5f, 0.0f);
            } else {
                uv = glm::vec2(static_cast<float>(cornerIndex), 1.0f);
            }

            verts.push_back({pos, color, normal, uv});
        }
    }

    const glm::vec3 planeNormal(0.0f, 1.0f, 0.0f);
    const glm::vec3 planeColor(1.0f);

    verts.push_back({glm::vec3(-0.5f, 0.0f, -0.5f), planeColor, planeNormal, glm::vec2(0.0f, 0.0f)});
    verts.push_back({glm::vec3( 0.5f, 0.0f, -0.5f), planeColor, planeNormal, glm::vec2(1.0f, 0.0f)});
    verts.push_back({glm::vec3( 0.5f, 0.0f,  0.5f), planeColor, planeNormal, glm::vec2(1.0f, 1.0f)});
    verts.push_back({glm::vec3(-0.5f, 0.0f,  0.5f), planeColor, planeNormal, glm::vec2(0.0f, 1.0f)});
    return verts;
}

const std::vector<Vertex> vertices = makeVertices();
const std::vector<uint16_t> indices = [] {
    std::vector<uint16_t> result;
    result.reserve(PYRAMID_INDEX_COUNT + PLANE_INDEX_COUNT);

    for (uint16_t i = 0; i < PYRAMID_INDEX_COUNT; ++i) {
        result.push_back(i);
    }

    result.insert(result.end(), {18, 19, 20, 18, 20, 21});
    return result;
}();

struct SceneUniforms {
    glm::mat4 viewProjection;
    glm::mat4 shadowViewProjection;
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
    glm::vec4 uvTransform;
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

struct TextureEffectPushConstants {
    glm::vec4 parameters;
};

static_assert(sizeof(TextureEffectPushConstants) == 16);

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

struct TextureResource {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};

TextureResource textures[TEXTURE_COUNT];

VkSampler textureSampler = VK_NULL_HANDLE;
VkFormat shadowDepthFormat = VK_FORMAT_UNDEFINED;
VkImage shadowDepthImage = VK_NULL_HANDLE;
VmaAllocation shadowDepthAllocation = nullptr;
VkImageView shadowDepthView = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;

VkBuffer sceneUniformBuffer;
VmaAllocation sceneUniformAllocation;
void* sceneUniformMapped;
VkBuffer objectUniformBuffer = VK_NULL_HANDLE;
VmaAllocation objectUniformAllocation = nullptr;
void* objectUniformMapped = nullptr;
VkDeviceSize objectUniformStride = 0;
VkDeviceSize objectUniformBufferSize = 0;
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
VkDescriptorSet objectDescriptorSets[TEXTURE_COUNT];

VkDescriptorSetLayout sceneDescriptorSetLayout;
VkDescriptorSetLayout objectDescriptorSetLayout;
VkDescriptorPool descriptorPool;
VkPipelineLayout pipelineLayout;
VkPipeline graphicsPipeline;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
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

bool uploadDeviceLocalBuffer(
    const void* data,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& destination,
    VmaAllocation& destinationAllocation
) {
    auto& context = graphics::internal::context;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = nullptr;
    VkCommandPool commandPool = VK_NULL_HANDLE;

    destination = VK_NULL_HANDLE;
    destinationAllocation = nullptr;

    auto fail = [&]() -> bool {
        if (commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(context.device, commandPool, nullptr);
        }
        if (staging != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, staging, stagingAllocation);
        }
        if (destination != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, destination, destinationAllocation);
            destination = VK_NULL_HANDLE;
            destinationAllocation = nullptr;
        }
        return false;
    };

    if (data == nullptr || size == 0) {
        return false;
    }

    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = size;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo stagingAllocInfo{};
    stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stagingAllocInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo mappedInfo{};
    if (vmaCreateBuffer(
            context.allocator,
            &stagingInfo,
            &stagingAllocInfo,
            &staging,
            &stagingAllocation,
            &mappedInfo
        ) != VK_SUCCESS) {
        return fail();
    }

    memcpy(mappedInfo.pMappedData, data, static_cast<size_t>(size));
    if (vmaFlushAllocation(context.allocator, stagingAllocation, 0, size) != VK_SUCCESS) {
        return fail();
    }

    VkBufferCreateInfo destinationInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    destinationInfo.size = size;
    destinationInfo.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    destinationInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo destinationAllocInfo{};
    destinationAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    destinationAllocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vmaCreateBuffer(
            context.allocator,
            &destinationInfo,
            &destinationAllocInfo,
            &destination,
            &destinationAllocation,
            nullptr
        ) != VK_SUCCESS) {
        return fail();
    }

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = context.graphics_queue_index;

    if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
        return fail();
    }

    VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commandInfo.commandPool = commandPool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(context.device, &commandInfo, &commandBuffer) != VK_SUCCESS) {
        return fail();
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        return fail();
    }

    VkBufferCopy copyRegion{};
    copyRegion.size = size;
    vkCmdCopyBuffer(commandBuffer, staging, destination, 1, &copyRegion);

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        return fail();
    }

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    if (vkQueueSubmit(context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
        return fail();
    }

    if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
        return fail();
    }

    vkDestroyCommandPool(context.device, commandPool, nullptr);
    vmaDestroyBuffer(context.allocator, staging, stagingAllocation);
    return true;
}

bool loadPngTexture(const char* path, TextureResource& texture) {
    auto& context = graphics::internal::context;

    std::vector<unsigned char> pixels;
    unsigned width = 0;
    unsigned height = 0;
    const unsigned decodeError = lodepng::decode(pixels, width, height, path);

    if (decodeError != 0 || width == 0 || height == 0) {
        std::cerr << "Failed to decode " << path << ": "
                  << lodepng_error_text(decodeError) << "\n";
        return false;
    }

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    if (width > properties.limits.maxImageDimension2D ||
        height > properties.limits.maxImageDimension2D) {
        std::cerr << "Texture is too large for this device: " << path << "\n";
        return false;
    }

    const VkDeviceSize imageSize = pixels.size();
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = nullptr;
    VkCommandPool commandPool = VK_NULL_HANDLE;

    auto fail = [&]() -> bool {
        if (commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(context.device, commandPool, nullptr);
        }
        if (stagingBuffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
        }
        if (texture.view != VK_NULL_HANDLE) {
            vkDestroyImageView(context.device, texture.view, nullptr);
            texture.view = VK_NULL_HANDLE;
        }
        if (texture.image != VK_NULL_HANDLE) {
            vmaDestroyImage(context.allocator, texture.image, texture.allocation);
            texture.image = VK_NULL_HANDLE;
            texture.allocation = nullptr;
        }
        return false;
    };

    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = imageSize;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo stagingAllocInfo{};
    stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stagingAllocInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo mappedInfo{};
    if (vmaCreateBuffer(
            context.allocator,
            &stagingInfo,
            &stagingAllocInfo,
            &stagingBuffer,
            &stagingAllocation,
            &mappedInfo
        ) != VK_SUCCESS) {
        return fail();
    }

    memcpy(mappedInfo.pMappedData, pixels.data(), pixels.size());
    if (vmaFlushAllocation(context.allocator, stagingAllocation, 0, imageSize) != VK_SUCCESS) {
        return fail();
    }

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {width, height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo imageAllocInfo{};
    imageAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    imageAllocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vmaCreateImage(
            context.allocator,
            &imageInfo,
            &imageAllocInfo,
            &texture.image,
            &texture.allocation,
            nullptr
        ) != VK_SUCCESS) {
        return fail();
    }

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = context.graphics_queue_index;

    if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
        return fail();
    }

    VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commandInfo.commandPool = commandPool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(context.device, &commandInfo, &commandBuffer) != VK_SUCCESS) {
        return fail();
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        return fail();
    }

    VkImageMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = texture.image;
    toTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toTransfer.subresourceRange.levelCount = 1;
    toTransfer.subresourceRange.layerCount = 1;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toTransfer
    );

    VkBufferImageCopy copyRegion{};
    copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copyRegion.imageSubresource.layerCount = 1;
    copyRegion.imageExtent = {width, height, 1};

    vkCmdCopyBufferToImage(
        commandBuffer,
        stagingBuffer,
        texture.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &copyRegion
    );

    VkImageMemoryBarrier toShader{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.image = texture.image;
    toShader.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toShader.subresourceRange.levelCount = 1;
    toShader.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toShader
    );

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        return fail();
    }

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    if (vkQueueSubmit(context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
        return fail();
    }
    if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
        return fail();
    }

    vkDestroyCommandPool(context.device, commandPool, nullptr);
    commandPool = VK_NULL_HANDLE;
    vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
    stagingBuffer = VK_NULL_HANDLE;

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(context.device, &viewInfo, nullptr, &texture.view) != VK_SUCCESS) {
        return fail();
    }

    return true;
}

} // namespace

bool initialize() {
    auto& context = graphics::internal::context;

    VkPhysicalDeviceProperties deviceProperties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &deviceProperties);
    if (SHADOW_MAP_SIZE > deviceProperties.limits.maxImageDimension2D) {
        std::cerr << "Shadow map exceeds this device's image size limit\n";
        return false;
    }
    for (VkFormat candidate : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties formatProperties{};
        vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate, &formatProperties);
        constexpr VkFormatFeatureFlags needed =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((formatProperties.optimalTilingFeatures & needed) == needed) {
            shadowDepthFormat = candidate;
            break;
        }
    }
    if (shadowDepthFormat == VK_FORMAT_UNDEFINED) {
        std::cerr << "No depth format supports both attachment and sampled use\n";
        return false;
    }
    const VkDeviceSize alignment = std::max<VkDeviceSize>(
        deviceProperties.limits.minUniformBufferOffsetAlignment, 1
    );
    objectUniformStride = (
        sizeof(ObjectUniforms) + alignment - 1
    ) / alignment * alignment;
    objectUniformBufferSize = objectUniformStride * MAX_OBJECTS;
    if (sizeof(ObjectUniforms) > deviceProperties.limits.maxUniformBufferRange ||
        objectUniformBufferSize > std::numeric_limits<uint32_t>::max()) {
        std::cerr << "Object uniform buffer exceeds this device's limits\n";
        return false;
    }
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

    objects[FLOOR_OBJECT].position = glm::vec3(0.0f, -1.0f, 0.0f);
    objects[FLOOR_OBJECT].rotation = glm::vec3(0.0f);
    objects[FLOOR_OBJECT].scale = glm::vec3(12.0f, 1.0f, 10.0f);
    objects[FLOOR_OBJECT].textureIndex = 4;

    objects[BACK_WALL_OBJECT].position = glm::vec3(0.0f, 3.0f, -5.0f);
    objects[BACK_WALL_OBJECT].rotation = glm::vec3(90.0f, 0.0f, 0.0f);
    objects[BACK_WALL_OBJECT].scale = glm::vec3(12.0f, 1.0f, 8.0f);
    objects[BACK_WALL_OBJECT].textureIndex = 3;

    objects[LEFT_WALL_OBJECT].position = glm::vec3(-6.0f, 3.0f, 0.0f);
    objects[LEFT_WALL_OBJECT].rotation = glm::vec3(0.0f, 0.0f, -90.0f);
    objects[LEFT_WALL_OBJECT].scale = glm::vec3(8.0f, 1.0f, 10.0f);
    objects[LEFT_WALL_OBJECT].textureIndex = 3;

    for (int i = FLOOR_OBJECT; i < MAX_OBJECTS; ++i) {
        objects[i].specularColor = glm::vec3(0.1f);
    }

    if (!uploadDeviceLocalBuffer(
            vertices.data(),
            sizeof(Vertex) * vertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertexBuffer,
            vertexBufferAllocation
        )) {
        std::cerr << "Failed to create vertex buffer\n";
        return false;
    }

    if (!uploadDeviceLocalBuffer(
            indices.data(),
            sizeof(uint16_t) * indices.size(),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            indexBuffer,
            indexBufferAllocation
        )) {
        std::cerr << "Failed to create index buffer\n";
        return false;
    }

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo allocationInfo{};
    
    VkBufferCreateInfo sceneUboInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    sceneUboInfo.size = sizeof(SceneUniforms);
    sceneUboInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (vmaCreateBuffer(context.allocator, &sceneUboInfo, &allocInfo, &sceneUniformBuffer, &sceneUniformAllocation, &allocationInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create scene uniform buffer\n";
        return false;
    }
    sceneUniformMapped = allocationInfo.pMappedData;

    VkBufferCreateInfo objectUboInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    objectUboInfo.size = objectUniformBufferSize;
    objectUboInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (vmaCreateBuffer(
            context.allocator, &objectUboInfo, &allocInfo,
            &objectUniformBuffer, &objectUniformAllocation, &allocationInfo
        ) != VK_SUCCESS) {
        std::cerr << "Failed to create dynamic object uniform buffer\n";
        return false;
    }
    objectUniformMapped = allocationInfo.pMappedData;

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

    if (!uploadDeviceLocalBuffer(
            unitSphereVertices.data(),
            sizeof(MarkerVertex) * unitSphereVertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            markerSphereBuffer,
            markerSphereBufferAllocation
        )) {
        std::cerr << "Failed to create marker sphere vertex buffer\n";
        return false;
    }

    if (!uploadDeviceLocalBuffer(
            unitConeLineVertices.data(),
            sizeof(MarkerVertex) * unitConeLineVertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            markerConeLineBuffer,
            markerConeLineBufferAllocation
        )) {
        std::cerr << "Failed to create marker cone line vertex buffer\n";
        return false;
    }

    for (int i = 0; i < TEXTURE_COUNT; ++i) {
        if (!loadPngTexture(texturePaths[i], textures[i])) {
            return false;
        }
    }

    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.maxLod = 0.0f;

    if (vkCreateSampler(context.device, &samplerInfo, nullptr, &textureSampler) != VK_SUCCESS) {
        std::cerr << "Failed to create texture sampler\n";
        return false;
    }

    VkImageCreateInfo shadowImageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    shadowImageInfo.imageType = VK_IMAGE_TYPE_2D;
    shadowImageInfo.format = shadowDepthFormat;
    shadowImageInfo.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1};
    shadowImageInfo.mipLevels = 1;
    shadowImageInfo.arrayLayers = 1;
    shadowImageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    shadowImageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    shadowImageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    shadowImageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    shadowImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo shadowAllocationInfo{};
    shadowAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    shadowAllocationInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateImage(context.allocator, &shadowImageInfo, &shadowAllocationInfo,
                       &shadowDepthImage, &shadowDepthAllocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow depth image\n";
        return false;
    }

    VkImageViewCreateInfo shadowViewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    shadowViewInfo.image = shadowDepthImage;
    shadowViewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    shadowViewInfo.format = shadowDepthFormat;
    shadowViewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    shadowViewInfo.subresourceRange.levelCount = 1;
    shadowViewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(context.device, &shadowViewInfo, nullptr, &shadowDepthView) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow depth view\n";
        return false;
    }

    VkSamplerCreateInfo shadowSamplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    shadowSamplerInfo.magFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.minFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    shadowSamplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    shadowSamplerInfo.compareEnable = VK_TRUE;
    shadowSamplerInfo.compareOp = VK_COMPARE_OP_LESS;
    shadowSamplerInfo.maxLod = 0.0f;
    if (vkCreateSampler(context.device, &shadowSamplerInfo, nullptr, &shadowSampler) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow comparison sampler\n";
        return false;
    }

    VkDescriptorSetLayoutBinding sceneBindings[4]{};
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
    sceneBindings[3].binding = 3;
    sceneBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sceneBindings[3].descriptorCount = 1;
    sceneBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sceneLayoutInfo.bindingCount = 4;
    sceneLayoutInfo.pBindings = sceneBindings;
    if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr, &sceneDescriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    VkDescriptorSetLayoutBinding objectBindings[2]{};
    objectBindings[0].binding = 0;
    objectBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    objectBindings[0].descriptorCount = 1;
    objectBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    objectBindings[1].binding = 1;
    objectBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    objectBindings[1].descriptorCount = 1;
    objectBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo objectLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    objectLayoutInfo.bindingCount = 2;
    objectLayoutInfo.pBindings = objectBindings;
    if (vkCreateDescriptorSetLayout(context.device, &objectLayoutInfo, nullptr, &objectDescriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create object descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize poolSizes[4]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 1;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 2;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[2].descriptorCount = TEXTURE_COUNT + 1;
    poolSizes[3].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    poolSizes[3].descriptorCount = TEXTURE_COUNT;

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.poolSizeCount = 4;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = TEXTURE_COUNT + 1;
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

    std::vector<VkDescriptorSetLayout> objectLayouts(
        TEXTURE_COUNT,
        objectDescriptorSetLayout
    );

    VkDescriptorSetAllocateInfo objectAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    objectAllocInfo.descriptorPool = descriptorPool;
    objectAllocInfo.descriptorSetCount = TEXTURE_COUNT;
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

    VkDescriptorImageInfo shadowDescriptor{};
    shadowDescriptor.sampler = shadowSampler;
    shadowDescriptor.imageView = shadowDepthView;
    shadowDescriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet shadowWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    shadowWrite.dstSet = sceneDescriptorSet;
    shadowWrite.dstBinding = 3;
    shadowWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    shadowWrite.descriptorCount = 1;
    shadowWrite.pImageInfo = &shadowDescriptor;
    vkUpdateDescriptorSets(context.device, 1, &shadowWrite, 0, nullptr);

    VkDescriptorBufferInfo objectBufferInfo{
        objectUniformBuffer, 0, sizeof(ObjectUniforms)
    };
    for (int textureIndex = 0; textureIndex < TEXTURE_COUNT; ++textureIndex) {
        VkDescriptorImageInfo textureDescriptor{};
        textureDescriptor.sampler = textureSampler;
        textureDescriptor.imageView = textures[textureIndex].view;
        textureDescriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet objectWrites[2]{};

        objectWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        objectWrites[0].dstSet = objectDescriptorSets[textureIndex];
        objectWrites[0].dstBinding = 0;
        objectWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        objectWrites[0].descriptorCount = 1;
        objectWrites[0].pBufferInfo = &objectBufferInfo;

        objectWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        objectWrites[1].dstSet = objectDescriptorSets[textureIndex];
        objectWrites[1].dstBinding = 1;
        objectWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        objectWrites[1].descriptorCount = 1;
        objectWrites[1].pImageInfo = &textureDescriptor;

        vkUpdateDescriptorSets(context.device, 2, objectWrites, 0, nullptr);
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

    VkVertexInputAttributeDescription attributeDescriptions[4]{};
    attributeDescriptions[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
    attributeDescriptions[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)};
    attributeDescriptions[2] = {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};
    attributeDescriptions[3] = {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)};

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount = 4;
    vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions;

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
    VkPushConstantRange textureEffectRange{};
    textureEffectRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    textureEffectRange.offset = 0;
    textureEffectRange.size = sizeof(TextureEffectPushConstants);

    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &textureEffectRange;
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

    auto shadowShaderCode = readFile("shaders/shadow.vert.spv");
    VkShaderModule shadowShaderModule = createShaderModule(shadowShaderCode);
    if (shadowShaderModule == VK_NULL_HANDLE) {
        std::cerr << "Failed to load shadow vertex shader\n";
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo shadowStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    shadowStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    shadowStage.module = shadowShaderModule;
    shadowStage.pName = "main";

    VkPipelineVertexInputStateCreateInfo shadowVertexInput = vertexInputInfo;
    shadowVertexInput.vertexAttributeDescriptionCount = 1;

    VkPipelineRasterizationStateCreateInfo shadowRasterizer = rasterizer;
    shadowRasterizer.depthBiasEnable = VK_TRUE;

    VkPipelineColorBlendStateCreateInfo shadowColorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    const VkDynamicState shadowStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    VkPipelineDynamicStateCreateInfo shadowDynamicState{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    shadowDynamicState.dynamicStateCount = 3;
    shadowDynamicState.pDynamicStates = shadowStates;

    VkPipelineRenderingCreateInfo shadowRenderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    shadowRenderingInfo.depthAttachmentFormat = shadowDepthFormat;

    VkGraphicsPipelineCreateInfo shadowPipelineInfo = pipelineInfo;
    shadowPipelineInfo.pNext = &shadowRenderingInfo;
    shadowPipelineInfo.stageCount = 1;
    shadowPipelineInfo.pStages = &shadowStage;
    shadowPipelineInfo.pVertexInputState = &shadowVertexInput;
    shadowPipelineInfo.pRasterizationState = &shadowRasterizer;
    shadowPipelineInfo.pColorBlendState = &shadowColorBlend;
    shadowPipelineInfo.pDynamicState = &shadowDynamicState;
    shadowPipelineInfo.renderPass = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                  &shadowPipelineInfo, nullptr, &shadowPipeline) != VK_SUCCESS) {
        std::cerr << "Failed to create dynamic-rendering shadow pipeline\n";
        vkDestroyShaderModule(context.device, shadowShaderModule, nullptr);
        vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
        vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
        return false;
    }
    vkDestroyShaderModule(context.device, shadowShaderModule, nullptr);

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
    if (textureSampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, textureSampler, nullptr);
    }
    if (shadowSampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, shadowSampler, nullptr);
    }
    if (shadowDepthView != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, shadowDepthView, nullptr);
    }
    if (context.allocator != VK_NULL_HANDLE && shadowDepthImage != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, shadowDepthImage, shadowDepthAllocation);
    }
    
    for (TextureResource& texture : textures) {
        if (texture.view != VK_NULL_HANDLE) {
            vkDestroyImageView(context.device, texture.view, nullptr);
        }
        if (context.allocator != VK_NULL_HANDLE && texture.image != VK_NULL_HANDLE) {
            vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        }
    }

    if (graphicsPipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, graphicsPipeline, nullptr);
    if (shadowPipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, shadowPipeline, nullptr);
    if (markerSpherePipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, markerSpherePipeline, nullptr);
    if (markerLinePipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, markerLinePipeline, nullptr);
    if (pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    if (markerPipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(context.device, markerPipelineLayout, nullptr);
    if (descriptorPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    if (sceneDescriptorSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(context.device, sceneDescriptorSetLayout, nullptr);
    if (objectDescriptorSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(context.device, objectDescriptorSetLayout, nullptr);

    if (context.allocator != VK_NULL_HANDLE && objectUniformBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, objectUniformBuffer, objectUniformAllocation);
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
    ImGui::SliderInt("Object Count", &objectCount, 1, PYRAMID_OBJECT_COUNT);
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

    if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Shadow area", &shadowArea, 8.0f, 40.0f, "%.1f units");
        ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 5.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Animation")) {
        if (ImGui::Button(isAnimating ? "Pause" : "Play")) isAnimating = !isAnimating;
        ImGui::SameLine();
        if (ImGui::Button("Restart")) {
            animTime = 0.0f;
            textureTime = 0.0f;
            isAnimating = true;
            meltTime = 0.0f;
        }
        
        ImGui::SliderFloat("Speed", &animSpeed, 0.0f, 3.0f);
        ImGui::SliderFloat("Orbit Radius", &orbitRadius, 0.0f, 4.0f);
        ImGui::SliderFloat("Orbit Frequency##Orbit", &orbitFrequency, 0.1f, 5.0f);
        ImGui::SliderFloat("Vertical Amplitude", &verticalAmplitude, 0.0f, 2.0f);
        ImGui::SliderFloat("Vertical Frequency##Vert", &verticalFrequency, 0.1f, 5.0f);
        ImGui::SliderFloat("Spin Speed", &spinSpeed, -180.0f, 180.0f);
        ImGui::Checkbox("Scroll pyramid textures", &scrollTextures);
        ImGui::SliderFloat2("Texture UV speed", &textureScrollSpeed.x, -1.0f, 1.0f);
        ImGui::Checkbox("Melt blur: Pyramid 1", &useMeltBlur);
        ImGui::SliderFloat("Warp strength", &warpStrength, 0.0f, 0.12f);
        ImGui::SliderFloat("Blur radius", &blurRadius, 0.0f, 4.0f);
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
                ImGui::Combo(
                    "Texture",
                    &objects[i].textureIndex,
                    pyramidTextureNames,
                    PYRAMID_TEXTURE_COUNT
                );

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

    if (scrollTextures) {
        textureTime += ImGui::GetIO().DeltaTime;
    }

    if (useMeltBlur) {
        meltTime += ImGui::GetIO().DeltaTime;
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
    const glm::vec3 shadowCenter(0.0f);
    const glm::vec3 shadowEye = shadowCenter - rayDirection * 20.0f;
    const glm::vec3 shadowUp = std::abs(glm::dot(rayDirection, glm::vec3(0.0f, 1.0f, 0.0f))) > 0.95f
        ? glm::vec3(0.0f, 0.0f, 1.0f)
        : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::mat4 shadowView = glm::lookAtRH(shadowEye, shadowCenter, shadowUp);
    const float halfShadowArea = shadowArea * 0.5f;
    glm::mat4 shadowProjection = glm::orthoRH_ZO(
        -halfShadowArea, halfShadowArea,
        -halfShadowArea, halfShadowArea,
        0.1f, 50.0f
    );
    shadowProjection[1][1] *= -1.0f;
    scene_data.shadowViewProjection = shadowProjection * shadowView;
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
        if (isAnimating && i < PYRAMID_OBJECT_COUNT) {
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
        glm::vec2 uvScale(1.0f);

        if (i == FLOOR_OBJECT) {
            uvScale = glm::vec2(6.0f, 5.0f);
        } else if (i == BACK_WALL_OBJECT) {
            uvScale = glm::vec2(6.0f, 4.0f);
        } else if (i == LEFT_WALL_OBJECT) {
            uvScale = glm::vec2(4.0f, 5.0f);
        }

        glm::vec2 uvOffset(0.0f);
        if (i < PYRAMID_OBJECT_COUNT) {
            uvOffset = textureTime * textureScrollSpeed;
        }

        object_data.uvTransform = glm::vec4(uvScale, uvOffset);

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
    auto* objectUniformBytes = static_cast<unsigned char*>(objectUniformMapped);
    for (int i = 0; i < MAX_OBJECTS; ++i) {
        const VkDeviceSize offset = static_cast<VkDeviceSize>(i) * objectUniformStride;
        memcpy(objectUniformBytes + static_cast<size_t>(offset),
               &objectUniformsPending[i], sizeof(ObjectUniforms));
    }
    vmaFlushAllocation(context.allocator, objectUniformAllocation, 0, objectUniformBufferSize);

    if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) return;
    const VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(fd.command_buffer, &beginInfo) != VK_SUCCESS) return;

    VkImageMemoryBarrier toShadowDepth{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShadowDepth.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toShadowDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toShadowDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShadowDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShadowDepth.image = shadowDepthImage;
    toShadowDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toShadowDepth.subresourceRange.levelCount = 1;
    toShadowDepth.subresourceRange.layerCount = 1;
    toShadowDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    vkCmdPipelineBarrier(
        fd.command_buffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toShadowDepth
    );

    VkRenderingAttachmentInfo shadowAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    shadowAttachment.imageView = shadowDepthView;
    shadowAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    shadowAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    shadowAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo shadowRendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    shadowRendering.renderArea.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE};
    shadowRendering.layerCount = 1;
    shadowRendering.pDepthAttachment = &shadowAttachment;

    vkCmdBeginRendering(fd.command_buffer, &shadowRendering);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    VkViewport shadowViewport{0.0f, 0.0f, static_cast<float>(SHADOW_MAP_SIZE),
                              static_cast<float>(SHADOW_MAP_SIZE), 0.0f, 1.0f};
    vkCmdSetViewport(fd.command_buffer, 0, 1, &shadowViewport);
    VkRect2D shadowScissor{{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};
    vkCmdSetScissor(fd.command_buffer, 0, 1, &shadowScissor);
    vkCmdSetDepthBias(fd.command_buffer, shadowDepthBias, 0.0f, 1.0f);

    VkDeviceSize shadowVertexOffset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &shadowVertexOffset);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT16);
    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (i >= objectCount && i < FLOOR_OBJECT) continue;
        const VkDescriptorSet sets[] = {sceneDescriptorSet, objectDescriptorSets[objects[i].textureIndex]};
        const uint32_t dynamicOffset = static_cast<uint32_t>(
            static_cast<VkDeviceSize>(i) * objectUniformStride
        );
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout, 0, 2, sets, 1, &dynamicOffset
        );
        vkCmdDrawIndexed(
            fd.command_buffer,
            i < FLOOR_OBJECT ? PYRAMID_INDEX_COUNT : PLANE_INDEX_COUNT,
            1, i < FLOOR_OBJECT ? 0 : PLANE_FIRST_INDEX, 0, 0
        );
    }
    vkCmdEndRendering(fd.command_buffer);

    VkImageMemoryBarrier toShadowSample{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShadowSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toShadowSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShadowSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toShadowSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShadowSample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShadowSample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShadowSample.image = shadowDepthImage;
    toShadowSample.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toShadowSample.subresourceRange.levelCount = 1;
    toShadowSample.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(
        fd.command_buffer,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toShadowSample
    );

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
        const VkDescriptorSet descriptorSets[] = {
            sceneDescriptorSet,
            objectDescriptorSets[objects[i].textureIndex]
        };
        const uint32_t dynamicOffset = static_cast<uint32_t>(
            static_cast<VkDeviceSize>(i) * objectUniformStride
        );

        vkCmdBindDescriptorSets(
            fd.command_buffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout,
            0, 2, descriptorSets, 1, &dynamicOffset
        );

        TextureEffectPushConstants effectPush{};
        effectPush.parameters = glm::vec4(
            meltTime,
            useMeltBlur && i == 0 ? 1.0f : 0.0f,
            warpStrength,
            blurRadius
        );

        vkCmdPushConstants(
            fd.command_buffer,
            pipelineLayout,
            VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(effectPush),
            &effectPush
        );

        vkCmdDrawIndexed(
            fd.command_buffer,
            PYRAMID_INDEX_COUNT,
            1, 0, 0, 0
        );
    }

    TextureEffectPushConstants plainPush{};
    plainPush.parameters = glm::vec4(meltTime, 0.0f, warpStrength, blurRadius);

    vkCmdPushConstants(
        fd.command_buffer,
        pipelineLayout,
        VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(plainPush),
        &plainPush
    );

    for (int i = FLOOR_OBJECT; i < MAX_OBJECTS; ++i) {
        const VkDescriptorSet descriptorSets[] = {
            sceneDescriptorSet,
            objectDescriptorSets[objects[i].textureIndex]
        };
        const uint32_t dynamicOffset = static_cast<uint32_t>(
            static_cast<VkDeviceSize>(i) * objectUniformStride
        );

        vkCmdBindDescriptorSets(
            fd.command_buffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout,
            0, 2, descriptorSets, 1, &dynamicOffset
        );

        vkCmdDrawIndexed(
            fd.command_buffer,
            PLANE_INDEX_COUNT,
            1,
            PLANE_FIRST_INDEX,
            0,
            0
        );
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
