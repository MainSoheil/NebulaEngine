#version 450
// Depth-only shadow pass (M5): render the casters from the sun's point of
// view into a depth image. There is deliberately no fragment shader: the
// hardware writes depth from gl_Position, and alpha-tested materials are
// excluded from casting (documented in RendererImpl.hpp), so nothing needs
// to run per fragment. The mesh pass samples this image with manual PCF.

layout(location = 0) in vec3 inPosition;
// Locations 1-3 (normal/colour/uv) exist in the vertex buffer but are not
// declared: a pipeline may bind a buffer with more attributes than the
// shader reads.

// Must match FrameUniform in RendererImpl.hpp exactly (see sky.frag); only
// shadowViewProjection is used here.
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
} frame;

// Only the model matrix is read; the push-constant range is the same
// 128-byte block the mesh pass uses, so one pipeline layout serves both.
layout(push_constant) uniform Push {
    mat4 model;
} push;

void main() {
    gl_Position = frame.shadowViewProjection * push.model * vec4(inPosition, 1.0);
}
