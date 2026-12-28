#version 450
// Tone mapping (M5): the scene renders into a linear HDR target
// (RGBA16F when the GPU supports it); this pass squeezes it into display
// range and writes it to the swapchain image (sandbox) or the editor
// viewport image. Both are sRGB-format images on every normal surface, so
// the values written here stay linear and the hardware encodes them to
// sRGB on write. If a surface ever offers only a UNORM format, postParams.y
// is 0 and this shader applies the sRGB-ish gamma itself instead.
//
// The curves mirror renderMath::toneMap on the CPU; change one, change both.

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
    ivec4 lightCount; // w = tone mapping mode (0 none, 1 Reinhard, 2 ACES)
    vec4 lightData[32];
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 skyGround;
    vec4 shadowParams;
    vec4 sunDirection;
    vec4 sunColor;
    vec4 skySh[4];       // L0+L1 SH of sky radiance (rgb per coeff)
    vec4 postParams; // x = exposure, y = 1 if HW sRGB-encodes the output
} frame;

// The HDR scene target for this frame slot (set 0, binding 2). In the LDR
// fallback this is an sRGB image: sampling decodes it back to linear, so
// the maths below is identical either way, just with clipped inputs.
layout(set = 0, binding = 2) uniform sampler2D sceneColor;

layout(location = 0) out vec4 outColor;

// Narkowicz's fitted ACES approximation: filmic highlight roll-off with
// no lookup table. Input is linear HDR, output is linear display range.
vec3 aces(vec3 color) {
    return clamp(color * (2.51 * color + 0.03)
               / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 color = max(texture(sceneColor, inUv).rgb, vec3(0.0));
    color *= max(frame.postParams.x, 0.0); // exposure
    if (frame.lightCount.w == 1) {
        color = color / (1.0 + color); // Reinhard
    } else if (frame.lightCount.w == 2) {
        color = aces(color);
    } else {
        // None: unclamped; the output format clamps on write.
    }
    if (frame.postParams.y < 0.5) {
        color = pow(color, vec3(1.0 / 2.2)); // UNORM output: encode manually
    }
    outColor = vec4(color, 1.0);
}
