# 13. Textures & descriptors

Version 0.3 adds the full texture path: CPU pixels → staging buffer → GPU
image with mip chain → descriptor set → fragment shader. This part explains
each step and how to use it.

## What a texture is in Nebula

`TextureData` (`nebula/renderer/Texture.hpp`) is plain CPU data: width,
height, RGBA8 pixels, a colour-space tag, and a `source` string for scene
files. Like `MeshData` it has an id+version; the renderer uploads it on
first use, caches the GPU image, and re-uploads if you edit pixels and call
`touch()`. No Vulkan types appear in the public header.

Two ways to get one:

```cpp
// From a file (PNG/JPEG/BMP/TGA/GIF). You choose the colour space by role:
material.baseColorMap = loadTexture("assets/brick.png", TextureColorSpace::Srgb);
material.normalMap    = loadTexture("assets/brick-normal.png", TextureColorSpace::Linear);

// Procedurally, no file needed (demos, tests, placeholders):
material.baseColorMap = makeCheckerTexture("Checker", 256, 4,
    {0.85f, 0.30f, 0.20f, 1.0f}, {0.95f, 0.85f, 0.70f, 1.0f}, TextureColorSpace::Srgb);
material.roughnessMap = makeNoiseTexture("Rough", 256, 42, 0.1f, 0.9f,
                                         TextureColorSpace::Linear);
material.normalMap    = makeBumpNormalTexture("Bumps", 256, 4.0f, 1.2f);
```

Generators: `makeSolidTexture`, `makeCheckerTexture`, `makeStripesTexture`,
`makeNoiseTexture` (tileable fbm), `makeBumpNormalTexture`,
`makeRadialTexture`. Each records a `procedural:...` descriptor in
`source`, so scene files can rebuild it exactly.

## Colour space: the one rule that matters

Base-colour and emissive maps are **sRGB**: the GPU decodes them to linear
while sampling (`VK_FORMAT_R8G8B8A8_SRGB`). Normal, roughness, metallic and
AO maps are **linear** data (`..._UNORM`): decoding them would corrupt the
lighting maths. Nebula decides by map role — in `loadTexture` you pass it,
in scene files the key decides (`baseColorMap`/`emissiveMap` → sRGB, the
rest → linear). Getting this wrong is the classic "washed out / too dark"
bug; the format choice in `Renderer::gpuTexture` is where it is enforced.

## Materials: scalars × maps

Every map multiplies its scalar field, so old untextured materials render
identically and texturing is additive detail:

| Map | Multiplies | Channel |
|---|---|---|
| `baseColorMap` | `albedo` (incl. alpha) | RGBA |
| `normalMap` | geometric normal (tangent space, +Y up) | RGB |
| `roughnessMap` | `roughness` | R |
| `metallicMap` | `metallic` | R |
| `aoMap` | ambient light only | R |
| `emissiveMap` | `emissive * emissiveIntensity` | RGB |

Plus `uvScale` (tiling), `normalScale`, `aoStrength`. A null map binds a
neutral fallback (white / flat normal / black), so the shader always
samples all six bindings with no branches. Set `material.baseColorAlpha`
if your base-colour map's alpha should make the object transparent.

## How it reaches the GPU

`Renderer::gpuTexture` (in `engine/src/renderer/vulkan/Renderer.cpp`):

1. **Staging buffer** (host-visible) holds the pixels; the image itself is
   device-local, because the GPU reads it every frame and the CPU never
   does.
2. **Layout transitions**: `Undefined → TransferDst` (copy in), then each
   mip level `TransferDst → TransferSrc` (blit source) `→ ShaderReadOnly`.
   Barriers state stage+access on both sides (synchronization2).
3. **Mip generation** by `blitImage` down the chain, when the format
   supports linear filtering (queried, not assumed). Mips stop distant
   textures from shimmering and are what anisotropy samples between.
4. **Image view** over all mip levels; one **shared sampler** (trilinear,
   Repeat wrapping, up to 8× anisotropy if the GPU offers it).

Uploads happen before command recording, never during it — the same rule
as mesh uploads.

## Descriptors: two sets, two lifetimes

- **Set 0** — per-frame uniform (camera, lights, fog), one per frame in
  flight, rewritten every frame.
- **Set 1** — per-material: six combined image samplers (bindings 0–5 in
  the table order above). Sets are cached by the six textures' id+version,
  allocated from a pool with `eFreeDescriptorSet`, and bound per draw item.

Splitting by update frequency is the point: changing material never
rebinds frame data, and the frame uniform never waits on textures.
Per-object scalars (model matrix, albedo, roughness, uv params) ride in
**push constants** — now exactly 128 bytes, the guaranteed minimum. The
next per-object field must move into a uniform buffer.

## Normal mapping without tangents

The vertex format has no tangent attribute. The fragment shader builds a
tangent frame from screen-space derivatives of position and UV (the
cotangent-frame method), transforms the sampled tangent-space normal into
world space, and lights with that. It works on any mesh with UVs; seams and
mirrored UVs are where explicit tangents (glTF import, M6) will do better.

## Scene files

Maps serialize by source, next to the other material fields:

```
entity "Cube" mesh Cube albedo 1 1 1 1 roughness 0.9 \
  baseColorMap "procedural:checker:256:4:0.85,0.3,0.2,1:0.95,0.85,0.7,1" \
  normalMap "assets/brick-normal.png" uvScale 2 2 normalScale 0.8
```

A missing file warns and keeps the scalar material — one bad path never
loses the whole scene.

## Extending it

- **New procedural generator**: add a function in `Texture.cpp`, give it a
  `procedural:<kind>:...` source, teach `resolveTextureSource` to rebuild
  it, add a test. That is the whole recipe.
- **Per-texture sampler settings** (clamp-to-edge for atlases/skyboxes):
  add fields to `TextureData`, key the sampler cache by them, and include
  them in the material-set cache key.
- **Compressed formats** (BC7/ASTC): a format field on `TextureData` plus
  a loader that produces blocks; the upload path already only cares about
  bytes, extent and format.
