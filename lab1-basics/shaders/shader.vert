#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(set = 0, binding = 0) uniform BufferObject {
    mat4 mvp;
    vec4 tint;
} object;

layout(location = 0) out vec3 vertColor;

void main() {
    gl_Position = object.mvp * vec4(inPosition, 1.0);
    vertColor = inColor * object.tint.rgb; 
}