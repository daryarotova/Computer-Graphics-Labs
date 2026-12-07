#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform SceneBuffer {
    mat4 viewProjection;
    mat4 shadowViewProjection;
} scene;

layout(set = 1, binding = 0) uniform ObjectBuffer {
    mat4 model;
} objectData;

void main() {
    gl_Position = scene.shadowViewProjection * objectData.model * vec4(inPosition, 1.0);
}
