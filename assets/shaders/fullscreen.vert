#version 450
// Fullscreen triangle for the sky and tone-mapping passes. One triangle
// bigger than the screen beats a quad: no vertex buffer, no diagonal seam.
// These passes use a positive viewport height (unlike the mesh pass), so
// NDC (-1,-1) is the framebuffer's top-left corner and outUv (0,0) is the
// top-left of the image being sampled / written.

layout(location = 0) out vec2 outUv;

void main() {
    vec2 position = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    outUv = position;
    gl_Position = vec4(position * 2.0 - 1.0, 0.0, 1.0);
}
