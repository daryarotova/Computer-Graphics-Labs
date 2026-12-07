#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform SceneBuffer {
    mat4 viewProjection;
} scene;

layout(push_constant) uniform MarkerPushConstants {
    mat4 model;
    vec4 color;
} marker;

layout(location = 0) out vec4 markerColor;

void main() {
    gl_Position = scene.viewProjection * marker.model * vec4(inPosition, 1.0);
    markerColor = marker.color;
}
