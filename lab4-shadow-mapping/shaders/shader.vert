#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inUV;

layout(set = 0, binding = 0) uniform SceneBuffer {
    mat4 viewProjection;
    mat4 shadowViewProjection;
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
    vec4 uvTransform;
} objectData;

layout(location = 0) out vec3 vertColor;
layout(location = 1) out vec3 worldPosition;
layout(location = 2) out vec3 worldNormal;
layout(location = 3) out vec2 vertUV;
layout(location = 4) out vec4 shadowPosition;

void main() {
    vec4 localPosition = vec4(inPosition, 1.0);
    vec4 worldPosition4 = objectData.model * localPosition;
    gl_Position = scene.viewProjection * worldPosition4;
    vertColor = inColor * objectData.tint.rgb;
    worldPosition = worldPosition4.xyz;
    worldNormal = normalize(mat3(objectData.normalMatrix) * inNormal);
    vertUV = inUV;
    shadowPosition = scene.shadowViewProjection * worldPosition4;
}
