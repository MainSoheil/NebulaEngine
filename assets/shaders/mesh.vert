#version 450
// Nebula mesh vertex shader.
// Per-frame data (camera, lights) comes from a uniform buffer; per-object data
// (model matrix, material) from push constants, which are the fastest way to
// hand a small amount of data to a draw call.

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec2 inUv;

// Must match FrameUniform in RendererImpl.hpp exactly (std140, every
// member 16-byte aligned); the same block is declared in every shader.
layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 projection;
    mat4 invViewProjection;
    mat4 shadowViewProjection;
    vec4 cameraPosition; // xyz = world position
    vec4 ambient;        // rgb = flat ambient colour
    vec4 fog;            // rgb = fog colour, w = density (0 = off)
    ivec4 lightCount;    // x = lights, y = shadow light index (-1 = none),
                         // z = sky enabled, w = tone mapping mode
    // Each light: position/type, direction/range, colour/intensity, spot cosines.
    vec4 lightData[32];
    vec4 skyZenith;      // rgb = zenith colour, w = sky intensity
    vec4 skyHorizon;     // rgb = horizon colour, w = ambient intensity
    vec4 skyGround;      // rgb = ground colour
    vec4 shadowParams;   // x = depth bias, y = normal bias (m),
                         // z = PCF radius (texels), w = 1 / shadow map size
    vec4 sunDirection;   // xyz = direction TO the sun, w = 1 if a sun exists
    vec4 sunColor;       // rgb = sun colour, w = sun intensity
    vec4 skySh[4];       // L0+L1 SH of sky radiance (rgb per coeff)
    vec4 postParams;     // x = exposure, y = output is sRGB-encoded by HW
    mat4 spotShadowViewProjection[4]; // per spot shadow slot (M10)
    vec4 spotShadowParams[4];  // x bias, y normal bias, z PCF radius, w 1/size
    vec4 pointShadowParams[2]; // same, per point cube slot
    vec4 pointShadowRange[2];  // x near, y far (metres) per point slot
    ivec4 shadowSlots[2];      // shadow code per light (renderMath::assignShadowSlots)
    vec4 bloomParams;          // x threshold, y soft knee, z intensity, w enabled
} frame;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 albedo;
    vec4 emissive; // rgb = colour, w = intensity
    vec4 params;   // x = roughness, y = metallic, z = flags, w = alpha cutoff (see mesh.frag)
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
