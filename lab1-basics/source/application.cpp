#include "application.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstddef>
#include <cstring>
#include <cmath>

namespace application {

namespace {

const int MAX_OBJECTS = 3;
int objectCount = 3;

struct ObjectState {
    glm::vec3 position;
    glm::vec3 rotation;
    glm::vec3 scale;
    glm::vec4 tint;
} objects[MAX_OBJECTS];

bool useOrthographic = false;
float fov = 45.0f;
float orthoSize = 1.5f;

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
};

std::vector<Vertex> makeVertices() {
    std::vector<Vertex> verts = {
        {{-0.5f, -0.5f, -0.5f}, {}}, {{ 0.5f, -0.5f, -0.5f}, {}},
        {{ 0.5f, -0.5f,  0.5f}, {}}, {{-0.5f, -0.5f,  0.5f}, {}},
        {{ 0.0f,  0.5f,  0.0f}, {}}
    };
    for (auto& v : verts) {
        v.color = glm::vec3(v.pos.x + 0.5f, v.pos.y + 0.5f, v.pos.z + 0.5f);
    }
    return verts;
}

const std::vector<Vertex> vertices = makeVertices();
const std::vector<uint16_t> indices = {
    0, 1, 2,  0, 2, 3,  0, 1, 4,  1, 2, 4,  2, 3, 4,  3, 0, 4
};

struct Uniforms {
    glm::mat4 mvp;
    glm::vec4 tint;
};

VkBuffer vertexBuffer;
VmaAllocation vertexBufferAllocation;
VkBuffer indexBuffer;
VmaAllocation indexBufferAllocation;

VkBuffer uniformBuffers[MAX_OBJECTS];
VmaAllocation uniformAllocations[MAX_OBJECTS];
void* uniformMapped[MAX_OBJECTS];
VkDescriptorSet descriptorSets[MAX_OBJECTS];

VkDescriptorSetLayout descriptorSetLayout;
VkDescriptorPool descriptorPool;
VkPipelineLayout pipelineLayout;
VkPipeline graphicsPipeline;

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

} // namespace

bool initialize() {
    auto& context = graphics::internal::context;

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        objects[i].position = glm::vec3((i - 1) * 2.5f, 0.0f, 0.0f);
        objects[i].rotation = glm::vec3(0.0f, 45.0f, 0.0f);
        objects[i].scale = glm::vec3(1.0f);
        objects[i].tint = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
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

    VkBufferCreateInfo uboInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    uboInfo.size = sizeof(Uniforms);
    uboInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (vmaCreateBuffer(context.allocator, &uboInfo, &allocInfo, &uniformBuffers[i], &uniformAllocations[i], &allocationInfo) != VK_SUCCESS) {
            std::cerr << "Failed to create uniform buffer " << i << "\n";
            return false;
        }
        uniformMapped[i] = allocationInfo.pMappedData;
    }

    VkDescriptorSetLayoutBinding uboLayoutBinding{};
    uboLayoutBinding.binding = 0;
    uboLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    uboLayoutBinding.descriptorCount = 1;
    uboLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &uboLayoutBinding;
    if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSize.descriptorCount = MAX_OBJECTS;

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = MAX_OBJECTS;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }
    std::vector<VkDescriptorSetLayout> layouts(MAX_OBJECTS, descriptorSetLayout);
    VkDescriptorSetAllocateInfo descAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    descAllocInfo.descriptorPool = descriptorPool;
    descAllocInfo.descriptorSetCount = MAX_OBJECTS;
    descAllocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(context.device, &descAllocInfo, descriptorSets) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor sets\n";
        return false;
    }

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        VkDescriptorBufferInfo bufferDescInfo{};
        bufferDescInfo.buffer = uniformBuffers[i];
        bufferDescInfo.offset = 0;
        bufferDescInfo.range = sizeof(Uniforms);

        VkWriteDescriptorSet descriptorWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        descriptorWrite.dstSet = descriptorSets[i];
        descriptorWrite.dstBinding = 0;
        descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        descriptorWrite.descriptorCount = 1;
        descriptorWrite.pBufferInfo = &bufferDescInfo;
        vkUpdateDescriptorSets(context.device, 1, &descriptorWrite, 0, nullptr);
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
    VkVertexInputAttributeDescription attributeDescriptions[2]{};
    attributeDescriptions[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
    attributeDescriptions[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)};

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInputInfo.vertexBindingDescriptionCount = 1; vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount = 2; vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions;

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
    pipelineLayoutInfo.setLayoutCount = 1; pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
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
    if (pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    if (descriptorPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    if (descriptorSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);

    for (int i = 0; i < MAX_OBJECTS; ++i) {
        if (context.allocator != VK_NULL_HANDLE && uniformBuffers[i] != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, uniformBuffers[i], uniformAllocations[i]);
        }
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
    ImGui::Separator();

    if (ImGui::CollapsingHeader("Camera & Projection")) {
        ImGui::Checkbox("Orthographic", &useOrthographic);
        if (useOrthographic) ImGui::SliderFloat("Ortho Size", &orthoSize, 0.5f, 5.0f);
        else ImGui::SliderFloat("Field of View", &fov, 30.0f, 90.0f);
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
    float aspect = (float)context.swapchain_extent.width / (float)context.swapchain_extent.height;
    
    glm::mat4 proj;
    if (useOrthographic) {
        proj = glm::orthoRH_ZO(-orthoSize * aspect, orthoSize * aspect, -orthoSize, orthoSize, 0.1f, 100.0f);
    } else {
        proj = glm::perspectiveRH_ZO(glm::radians(fov), aspect, 0.1f, 100.0f);
    }
    proj[1][1] *= -1.0f;

    glm::mat4 view = glm::lookAt(glm::vec3(0.0f, 3.0f, 8.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));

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

        Uniforms object_data{};
        object_data.mvp = proj * view * model;
        object_data.tint = objects[i].tint;

        memcpy(uniformMapped[i], &object_data, sizeof(object_data));
        vmaFlushAllocation(context.allocator, uniformAllocations[i], 0, sizeof(object_data));
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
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
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSets[i], 0, nullptr);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
        std::cerr << "Failed to record command buffer\n";
    }
}

} // namespace application
