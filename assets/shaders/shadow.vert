#version 450
// Depth-only shadow pass (M5 directional, M10 spot + point cube faces):
// render the casters from the light's point of view into a depth image. There is deliberately no fragment shader: the
// hardware writes depth from gl_Position, and alpha-tested materials are
// excluded from casting (documented in RendererImpl.hpp), so nothing needs
// to run per fragment. The mesh pass samples this image with manual PCF.

layout(location = 0) in vec3 inPosition;
// Locations 1-3 (normal/colour/uv) exist in the vertex buffer but are not
// declared: a pipeline may bind a buffer with more attributes than the
// shader reads.

// Must match FrameUniform in RendererImpl.hpp exactly (see sky.frag).
// The per-pass shadow camera travels in push constants instead, so one
// pipeline serves the directional map, every spot slot and all six
// point-cube faces without rewriting the uniform between passes.
layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 projection;
    mat4 invViewProjection;
    mat4 shadowViewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 fog;
    ivec4 lightCount;
    vec4 lightData[32];
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 skyGround;
    vec4 shadowParams;
    vec4 sunDirection;
    vec4 sunColor;
    vec4 skySh[4];       // L0+L1 SH of sky radiance (rgb per coeff)
    vec4 postParams;
    mat4 spotShadowViewProjection[4]; // per spot shadow slot (M10)
    vec4 spotShadowParams[4];  // x bias, y normal bias, z PCF radius, w 1/size
    vec4 pointShadowParams[2]; // same, per point cube slot
    vec4 pointShadowRange[2];  // x near, y far (metres) per point slot
    ivec4 shadowSlots[2];      // shadow code per light (renderMath::assignShadowSlots)
    vec4 bloomParams;          // x threshold, y soft knee, z intensity, w enabled
} frame;

// Model + shadow camera: exactly the 128-byte push-constant budget, in
// the same range the mesh pass uses, so one pipeline layout serves both.
layout(push_constant) uniform Push {
    mat4 model;
    mat4 shadowViewProjection;
} push;

void main() {
    gl_Position = push.shadowViewProjection * push.model * vec4(inPosition, 1.0);
}
