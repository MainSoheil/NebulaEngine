#version 450
// Bloom bright-pass + blur (M10). One shader, three fullscreen draws at
// half resolution: mode 0 extracts the exposure-scaled bright part of
// the HDR frame, mode 1 is a separable 9-tap Gaussian blur run twice
// (horizontal, then vertical, ping-ponging two targets). The tone-map
// pass composites the result before the curve, so bloom rolls off with
// the rest of the image instead of clipping on top of it.
//
// The bright-pass maths mirrors renderMath::bloomContribution on the
// CPU (soft threshold on post-exposure luminance); change one, change
// both. Exposure is applied here, before the threshold, which is what
// makes the threshold exposure-aware.

layout(location = 0) in vec2 inUv;

// Must match FrameUniform in RendererImpl.hpp exactly (see sky.frag).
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
    vec4 skySh[4];
    vec4 postParams; // x = exposure
    mat4 spotShadowViewProjection[4];
    vec4 spotShadowParams[4];
    vec4 pointShadowParams[2];
    vec4 pointShadowRange[2];
    ivec4 shadowSlots[2];
    vec4 bloomParams; // x threshold, y soft knee, z intensity, w enabled
} frame;

// Source image for this pass (HDR target for the bright pass, the other
// bloom target for a blur pass). Its own descriptor set, so the three
// passes never rewrite a descriptor the frame is already using.
layout(set = 1, binding = 0) uniform sampler2D sourceColor;

// x = mode (0 bright, 1 blur), yz = blur step in uv (texel * radius).
layout(push_constant) uniform Push {
    vec4 passParams;
} push;

layout(location = 0) out vec4 outColor;

void main() {
    if (push.passParams.x < 0.5) {
        vec3 exposed = max(texture(sourceColor, inUv).rgb, vec3(0.0))
                     * max(frame.postParams.x, 0.0); // exposure
        float luminance = dot(exposed, vec3(0.2126, 0.7152, 0.0722));
        float threshold = frame.bloomParams.x;
        float knee = max(threshold * clamp(frame.bloomParams.y, 0.0, 1.0), 1e-5);
        float x = clamp((luminance - threshold + knee) / (2.0 * knee), 0.0, 1.0);
        float weight = x * x * (3.0 - 2.0 * x); // smoothstep soft threshold
        outColor = vec4(exposed * weight, 1.0);
        return;
    }
    // 9-tap Gaussian (sigma ~2 texels), one axis per draw.
    vec2 stepUv = push.passParams.yz;
    vec3 color = texture(sourceColor, inUv).rgb * 0.227027;
    color += texture(sourceColor, inUv + stepUv * 1.0).rgb * 0.194595;
    color += texture(sourceColor, inUv - stepUv * 1.0).rgb * 0.194595;
    color += texture(sourceColor, inUv + stepUv * 2.0).rgb * 0.121622;
    color += texture(sourceColor, inUv - stepUv * 2.0).rgb * 0.121622;
    color += texture(sourceColor, inUv + stepUv * 3.0).rgb * 0.054054;
    color += texture(sourceColor, inUv - stepUv * 3.0).rgb * 0.054054;
    color += texture(sourceColor, inUv + stepUv * 4.0).rgb * 0.016216;
    color += texture(sourceColor, inUv - stepUv * 4.0).rgb * 0.016216;
    outColor = vec4(color, 1.0);
}
