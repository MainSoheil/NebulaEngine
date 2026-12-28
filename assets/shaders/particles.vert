#version 450
// Particle billboards (M9): one instanced quad per particle, expanded
// in the vertex shader from the compute buffer. No vertex buffer: the
// quad corners come from gl_VertexIndex, the particle from
// gl_InstanceIndex. Dead particles (age >= lifetime) collapse to a
// clipped degenerate quad, so the draw count is always the capacity
// and no compaction pass is needed -- the vertex cost of dead
// particles is the price, and it is small next to fragment cost.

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

struct Particle {
    vec4 posAge;
    vec4 velLife;
};
layout(set = 1, binding = 0) readonly buffer Particles {
    Particle particles[];
};

layout(push_constant) uniform Push {
    mat4 model;       // emitter world (local-space sim) or identity
    vec4 startColor;  // linear RGBA, RGB may exceed 1 (HDR glow)
    vec4 endColor;
    vec4 sizeParams;  // startSize, endSize, seed (as float bits via int), selected
} push;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outUv; // [-1, 1] across the sprite

uint hash(uint value) {
    value = value * 747796405u + 2891336453u;
    value = ((value >> ((value >> 28u) + 4u)) ^ value) * 277803737u;
    return (value >> 22u) ^ value;
}

void main() {
    // Two triangles, corners in [-1, 1].
    const vec2 corners[6] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
                                   vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    vec2 corner = corners[gl_VertexIndex];
    Particle particle = particles[gl_InstanceIndex];
    float age = particle.posAge.w;
    float lifetime = particle.velLife.w;
    if (age >= lifetime || lifetime <= 0.0) {
        outColor = vec4(0.0);
        outUv = corner;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // outside the clip volume
        return;
    }
    float t = clamp(age / lifetime, 0.0, 1.0);
    // Per-particle size variation from the same hash family as spawn,
    // so sprites are not all identical discs.
    uint seed = floatBitsToUint(push.sizeParams.z);
    float sizeJitter = 0.7 + 0.6 * (float(hash(seed ^ uint(gl_InstanceIndex) * 0x85ebca6bu) >> 8u) *
                                     (1.0 / 16777216.0));
    float size = mix(push.sizeParams.x, push.sizeParams.y, t) * sizeJitter;
    vec3 centre = vec3(push.model * vec4(particle.posAge.xyz, 1.0));
    // Camera right/up are the rows of the view rotation, i.e. its
    // columns transposed: view[0][0], view[1][0], view[2][0] is the
    // world-space direction of camera +X.
    vec3 cameraRight = vec3(frame.view[0][0], frame.view[1][0], frame.view[2][0]);
    vec3 cameraUp = vec3(frame.view[0][1], frame.view[1][1], frame.view[2][1]);
    vec3 world = centre + (cameraRight * corner.x + cameraUp * corner.y) * (size * 0.5);
    outColor = mix(push.startColor, push.endColor, t);
    // Fade in fast, out over the last quarter of life: no popping at
    // birth or death even when the authored end alpha is not zero.
    outColor.a *= smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.72, t);
    if (push.sizeParams.w > 0.5) outColor.rgb += vec3(0.25); // editor selection lift
    outUv = corner;
    gl_Position = frame.projection * frame.view * vec4(world, 1.0);
}
