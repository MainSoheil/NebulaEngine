#version 450
// Soft round sprite: alpha falls off radially so billboards read as
// glowing motes / soft puffs instead of squares. This is sprite-space
// softness; true soft particles (fading where the sprite intersects
// scene depth) would need the depth buffer as a sampled image and are
// documented future work. Output is linear HDR into the scene target,
// tone mapped with everything else.

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec2 inUv;
layout(location = 0) out vec4 outColor;

void main() {
    float radius2 = dot(inUv, inUv);
    if (radius2 > 1.0) discard;
    float falloff = pow(1.0 - radius2, 1.5);
    float alpha = inColor.a * falloff;
    if (alpha < 0.003) discard;
    outColor = vec4(inColor.rgb, alpha);
}
