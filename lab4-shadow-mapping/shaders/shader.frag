#version 450

layout(location = 0) in vec3 vertColor;
layout(location = 1) in vec3 worldPosition;
layout(location = 2) in vec3 worldNormal;
layout(location = 3) in vec2 vertUV;
layout(location = 4) in vec4 shadowPosition;
layout(location = 0) out vec4 outColor;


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

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform TextureEffectPushConstants {
    vec4 parameters;
} textureEffect;

struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};

struct SpotLight {
    vec4 position;
    vec4 rayDirection;
    vec4 colorIntensity;
    vec4 coneCosines;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight lights[];
} pointLights;

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight lights[];
} spotLights;

vec3 safeNormalize(vec3 value, vec3 fallbackValue) {
    float lengthSquared = dot(value, value);
    return lengthSquared > 1.0e-8 ? value * inversesqrt(lengthSquared) : fallbackValue;
}

vec3 modelBlinnPhong(
    vec3 normal,
    vec3 lightDirection,
    vec3 viewDirection,
    vec3 baseColor,
    vec3 specularColor,
    float shininess
) {
    float NdotL = max(dot(normal, lightDirection), 0.0);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }

    vec3 halfVector = safeNormalize(lightDirection + viewDirection, normal);
    float specular = pow(
        max(dot(normal, halfVector), 0.0),
        max(shininess, 1.0)
    );

    return baseColor * NdotL + specularColor * specular;
}

void main() {
    vec3 N = safeNormalize(worldNormal, vec3(0.0, 1.0, 0.0));
    vec3 L = -safeNormalize(scene.directionalDirection.xyz, vec3(0.0, -1.0, 0.0));
    vec3 V = safeNormalize(scene.cameraPosition.xyz - worldPosition, N);
    
    vec2 sampledUV = vertUV * objectData.uvTransform.xy + objectData.uvTransform.zw;
    vec3 sampledColor;

    if (textureEffect.parameters.y > 0.5) {
        float time = textureEffect.parameters.x;
        float strength = textureEffect.parameters.z;
        float radius = textureEffect.parameters.w * (0.75 + 0.25 * sin(time * 1.3));

        vec2 warpedUV = sampledUV + strength * vec2(
            sin(sampledUV.y * 12.0 + time * 1.5) + 0.35 * sin(sampledUV.y * 24.0 - time * 0.8),
            0.6 * sin(sampledUV.x * 10.0 - time * 1.1)
        );

        vec2 sampleStep = fwidth(warpedUV) * radius;
        vec3 sum = vec3(0.0);

        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float weight = (x == 0 ? 2.0 : 1.0)
                    * (y == 0 ? 2.0 : 1.0);
                vec2 offset = vec2(float(x), float(y)) * sampleStep;
                sum += texture(albedoTexture, warpedUV + offset).rgb * weight;
            }
        }

        vec3 colorModulation = vec3(
            0.90 + 0.10 * sin(time * 0.7),
            0.90 + 0.10 * sin(time * 0.7 + 2.094),
            0.90 + 0.10 * sin(time * 0.7 + 4.189)
        );

        sampledColor = (sum / 16.0) * colorModulation;
    } else {
        sampledColor = texture(albedoTexture, sampledUV).rgb;
    }

    vec3 baseColor = sampledColor * objectData.albedo.rgb * objectData.tint.rgb;
    
    float shininess = max(objectData.materialParams.x, 1.0);
    vec3 ambient = scene.ambientColor.rgb * scene.ambientColor.a * baseColor;
    float sunlight = 1.0;
    if (shadowPosition.w > 0.0) {
        vec3 shadowCoord = shadowPosition.xyz / shadowPosition.w;
        shadowCoord.xy = shadowCoord.xy * 0.5 + 0.5;
        if (all(greaterThanEqual(shadowCoord, vec3(0.0))) &&
            all(lessThanEqual(shadowCoord, vec3(1.0)))) {
            sunlight = texture(shadowMap, shadowCoord);
        }
    }
    vec3 direct = sunlight * scene.directionalColor.rgb * scene.directionalColor.a *
        modelBlinnPhong(N, L, V, baseColor, objectData.specularColor.rgb, shininess);

    vec3 pointLighting = vec3(0.0);
    uint pointLightCount = min(scene.lightCounts.x, uint(pointLights.lights.length()));
    for (uint i = 0; i < pointLightCount; ++i) {
        PointLight pointLight = pointLights.lights[i];
        vec3 toLight = pointLight.position.xyz - worldPosition;
        float distanceSquared = max(dot(toLight, toLight), 1.0e-4);
        vec3 pointL = safeNormalize(toLight, N);
        vec3 pointRadiance = pointLight.colorIntensity.rgb *
            max(pointLight.colorIntensity.a, 0.0) / distanceSquared;
        pointLighting += pointRadiance *
            modelBlinnPhong(N, pointL, V, baseColor, objectData.specularColor.rgb, shininess);
    }

    vec3 spotLighting = vec3(0.0);
    uint spotLightCount = min(scene.lightCounts.y, uint(spotLights.lights.length()));
    for (uint i = 0; i < spotLightCount; ++i) {
        SpotLight spotLight = spotLights.lights[i];
        vec3 toLight = spotLight.position.xyz - worldPosition;
        float distanceSquared = max(dot(toLight, toLight), 1.0e-4);
        vec3 spotL = safeNormalize(toLight, N);

        float coneCosine = dot(safeNormalize(spotLight.rayDirection.xyz, vec3(0.0, -1.0, 0.0)), -spotL);
        float coneFactor = smoothstep(spotLight.coneCosines.x, spotLight.coneCosines.y, coneCosine);
        if (coneFactor > 0.0) {
            vec3 spotRadiance = spotLight.colorIntensity.rgb *
                max(spotLight.colorIntensity.a, 0.0) * coneFactor / distanceSquared;
            spotLighting += spotRadiance *
                modelBlinnPhong(N, spotL, V, baseColor, objectData.specularColor.rgb, shininess);
        }
    }

    outColor = vec4(ambient + direct + pointLighting + spotLighting, 1.0);
}
