#version 450
// Nebula mesh vertex shader.
// Per-frame data (camera, lights) comes from a uniform buffer; per-object data
// (model matrix, material) from push constants, which are the fastest way to
// hand a small amount of data to a draw call.

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec2 inUv;

layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 projection;
    vec4 cameraPosition; // xyz = world position
    vec4 ambient;        // rgb = ambient light colour
    vec4 fog;            // rgb = fog colour, w = density (0 = off)
    ivec4 lightCount;    // x = number of valid lights
    // Each light: position/type, direction/range, colour/intensity, spot cosines.
    vec4 lightData[32];
} frame;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 albedo;
    vec4 emissive; // rgb = colour, w = intensity
    vec4 params;   // x = roughness, y = metallic, z = unlit, w = selected
    vec4 uvParams; // xy = uv scale, z = normal scale, w = AO strength
} push;

layout(location = 0) out vec3 outWorldPosition;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec4 outColor;
layout(location = 3) out vec2 outUv;

void main() {
    vec4 world = push.model * vec4(inPosition, 1.0);
    outWorldPosition = world.xyz;
    // Normals must not be scaled the way positions are; the inverse transpose
    // keeps them perpendicular under non-uniform scale.
    outNormal = mat3(transpose(inverse(push.model))) * inNormal;
    outColor = inColor;
    outUv = inUv;
    gl_Position = frame.projection * frame.view * world;
}
