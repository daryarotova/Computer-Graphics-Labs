#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;

layout(set = 0, binding = 0) uniform SceneBuffer {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambientColor;
    vec4 directionalDirection;
    vec4 directionalColor;
    uvec4 lightCounts;
} scene;

layout(set = 1, binding = 0) uniform ObjectBuffer {
    mat4 model;
    mat4 normalMatrix;
    vec4 tint;
    vec4 albedo;
    vec4 specularColor;
    vec4 materialParams;
} objectData;

layout(location = 0) out vec3 vertColor;
layout(location = 1) out vec3 worldPosition;
layout(location = 2) out vec3 worldNormal;

void main() {
    vec4 localPosition = vec4(inPosition, 1.0);
    gl_Position = scene.viewProjection * objectData.model * localPosition;
    vertColor = inColor * objectData.tint.rgb;
    worldPosition = (objectData.model * localPosition).xyz;
    worldNormal = normalize(mat3(objectData.normalMatrix) * inNormal);
}
