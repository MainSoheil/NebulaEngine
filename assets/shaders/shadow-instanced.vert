#version 450
// Instanced shadow caster (M9): shadow.vert with the per-instance
// model from the same set-2 storage buffer instanced.vert reads, so an
// instanced field casts shadows in one draw call too.

layout(location = 0) in vec3 inPosition;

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
} frame;

struct Instance {
    mat4 model;
    vec4 color;
};
layout(set = 2, binding = 0) readonly buffer Instances {
    Instance instances[];
};

layout(push_constant) uniform Push {
    mat4 model;
    vec4 albedo;
    vec4 emissive;
    vec4 params;
    vec4 uvParams;
} push;

void main() {
    mat4 model = push.model * instances[gl_InstanceIndex].model;
    gl_Position = frame.shadowViewProjection * model * vec4(inPosition, 1.0);
}
