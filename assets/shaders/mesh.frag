#version 450
// Nebula mesh fragment shader: a compact physically based lighting model
// (GGX specular + Lambert diffuse, the same family as glTF's PBR) with up to
// 8 directional/point/spot lights. Everything is linear; the sRGB swapchain
// encodes the result for the display.

layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec2 inUv;

layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 projection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 fog;
    ivec4 lightCount;
    vec4 lightData[32];
} frame;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 albedo;
    vec4 emissive;
    vec4 params; // x = roughness, y = metallic, z = unlit, w = selected
} push;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

// GGX/Trowbridge-Reitz normal distribution: how many microfacets face halfway
// between light and view. Roughness widens the highlight.
float distributionGGX(vec3 n, vec3 h, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = max(dot(n, h), 0.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term: microfacets shadowing each other.
float geometrySchlick(float ndv, float roughness) {
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return ndv / (ndv * (1.0 - k) + k);
}

// Fresnel-Schlick: surfaces reflect more at grazing angles. Metals tint the
// reflection with their albedo (f0), dielectrics reflect a neutral 4%.
vec3 fresnelSchlick(float cosTheta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    vec4 base = push.albedo * inColor;
    if (push.params.z > 0.5) { // unlit: editor helpers, debug drawing
        outColor = vec4(base.rgb + push.emissive.rgb * push.emissive.w, base.a);
        return;
    }

    vec3 n = normalize(inNormal);
    vec3 v = normalize(frame.cameraPosition.xyz - inWorldPosition);
    float roughness = clamp(push.params.x, 0.04, 1.0);
    float metallic = clamp(push.params.y, 0.0, 1.0);
    vec3 f0 = mix(vec3(0.04), base.rgb, metallic);

    vec3 result = frame.ambient.rgb * base.rgb;

    for (int i = 0; i < frame.lightCount.x; ++i) {
        vec4 positionType = frame.lightData[i * 4 + 0]; // xyz position, w type
        vec4 directionRange = frame.lightData[i * 4 + 1];
        vec4 colorIntensity = frame.lightData[i * 4 + 2];
        vec4 spot = frame.lightData[i * 4 + 3]; // x = cos(inner), y = cos(outer)

        vec3 l;
        float attenuation = 1.0;
        if (positionType.w < 0.5) { // directional: direction only, no falloff
            l = normalize(-directionRange.xyz);
        } else {
            vec3 toLight = positionType.xyz - inWorldPosition;
            float distance = length(toLight);
            l = toLight / max(distance, 1e-4);
            float range = max(directionRange.w, 0.01);
            // Smooth window that reaches exactly zero at range, over the
            // physical inverse-square falloff.
            float window = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
            attenuation = window * window / max(distance * distance, 0.01);
            if (positionType.w > 1.5) { // spot cone
                float cosAngle = dot(normalize(directionRange.xyz), -l);
                attenuation *= smoothstep(spot.y, spot.x, cosAngle);
            }
        }

        vec3 radiance = colorIntensity.rgb * colorIntensity.w * attenuation;
        vec3 h = normalize(v + l);
        float ndl = max(dot(n, l), 0.0);
        float ndv = max(dot(n, v), 0.0);

        float d = distributionGGX(n, h, roughness);
        float g = geometrySchlick(ndv, roughness) * geometrySchlick(ndl, roughness);
        vec3 f = fresnelSchlick(max(dot(h, v), 0.0), f0);
        vec3 specular = d * g * f / max(4.0 * ndv * ndl, 1e-4);

        // Energy conservation: what specular reflects, diffuse cannot.
        vec3 diffuseWeight = (vec3(1.0) - f) * (1.0 - metallic);
        result += (diffuseWeight * base.rgb / PI + specular) * radiance * ndl;
    }

    result += push.emissive.rgb * push.emissive.w;
    if (push.params.w > 0.5) result += vec3(0.08, 0.06, 0.0); // selection tint

    // Exponential fog by distance from the camera.
    if (frame.fog.w > 0.0) {
        float distance = length(frame.cameraPosition.xyz - inWorldPosition);
        float factor = 1.0 - exp(-frame.fog.w * frame.fog.w * distance * distance);
        result = mix(result, frame.fog.rgb, clamp(factor, 0.0, 1.0));
    }

    outColor = vec4(result, base.a);
}
