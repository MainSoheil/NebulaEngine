#version 450
// Instanced mesh vertex shader (M9): mesh.vert plus a per-instance
// model matrix and colour tint from a storage buffer (set 2, so set 1
// stays the material maps mesh.frag declares). gl_InstanceIndex picks
// the instance; the whole field is one draw call. Push constants carry
// the material exactly as in mesh.vert; push.model is identity for
// instanced draws (instances already hold world matrices) but is still
// applied, so a caller can transform the whole field cheaply.

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec2 inUv;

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

layout(location = 0) out vec3 outWorldPosition;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec4 outColor;
layout(location = 3) out vec2 outUv;

void main() {
    Instance instance = instances[gl_InstanceIndex];
    mat4 model = push.model * instance.model;
    vec4 world = model * vec4(inPosition, 1.0);
    outWorldPosition = world.xyz;
    outNormal = mat3(transpose(inverse(model))) * inNormal;
    outColor = inColor * instance.color;
    outUv = inUv;
    gl_Position = frame.projection * frame.view * world;
}
