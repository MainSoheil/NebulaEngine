# 6. Materials, Textures & Shaders

## Materials

`Material` is a small PBR description: `albedo` (linear RGBA; alpha < 1 means
transparent), `roughness` (0 mirror → 1 diffuse), `metallic` (0 dielectric →
1 metal), `emissive` colour × intensity, and `unlit` for editor helpers.
Vertex colours multiply albedo. Texture maps (albedo/normal/roughness/
metallic/AO/emissive) are the next material milestone; fields are already
named after the maps they will become, and UVs already flow through vertices.

## Lighting model

The fragment shader implements GGX specular + Lambert diffuse with Fresnel,
energy conservation, inverse-square point/spot falloff with a smooth range
window, spot cones, ambient light and exponential fog. Up to 8 lights per
frame (`FrameData::kMaxLights`): directional, point and spot.

## Shaders & pipeline

Sources live in `assets/shaders/mesh.vert` / `mesh.frag`. CMake runs `glslc`
and embeds the SPIR-V as C++ arrays, so the executable never searches for
shader files at runtime and shader compile errors fail the build.

Data flow per draw: a **uniform buffer** (per frame: view/projection, camera,
ambient, fog, lights) bound once, plus **push constants** (per object: model
matrix + material, 112 bytes). Four pipelines share that layout: opaque,
transparent (alpha blend, no depth write, sorted back-to-front), wireframe
(if the GPU supports `fillModeNonSolid`), and line-list for grid/axes.
Depth is `D32_SFLOAT` (or the best supported), one image per frame in flight.
