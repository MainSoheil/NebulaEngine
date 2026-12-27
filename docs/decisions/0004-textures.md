# ADR 0004: Textures — vendored stb_image, procedural assets, two descriptor sets

## Decision
- Image files (PNG/JPEG/BMP/TGA/GIF) load through vendored `stb_image.h`
  (public domain / MIT) in `third_party/stb/`, included in exactly one
  translation unit (`engine/src/renderer/Texture.cpp`) with its warnings
  silenced locally. Nothing else in the engine knows it exists.
- Procedural texture generators (checker, stripes, noise, bump-normal,
  radial, solid) produce real RGBA images on the CPU and carry a
  `procedural:...` source descriptor, so demos, tests and scene files can
  use textured materials with no binary assets in the repository.
- Materials own six optional maps (base colour, normal, roughness,
  metallic, AO, emissive). Scalars stay multipliers; null maps bind neutral
  fallback textures. Colour maps are sRGB images, data maps are linear —
  decided by map role at load/serialization time, never by file type.
- Descriptor sets split by update frequency: set 0 per-frame uniform,
  set 1 per-material six combined image samplers, cached by texture
  identity (id+version). One shared trilinear/anisotropic Repeat sampler.
- Normal mapping uses a derivative (cotangent) tangent frame in the shader;
  no per-vertex tangents yet.

## Why
- A correct PNG+JPEG decoder is a project of its own; Nebula's learning
  budget belongs to Vulkan. stb_image is the industry-standard single
  header, public domain, and removable in an afternoon if that changes.
- Binary demo textures cannot round-trip through every tool Nebula uses
  (and bloat history); procedural maps are deterministic, testable, and
  teach what a texture actually is: pixels plus a colour-space promise.
- Per-material descriptor sets are the standard shape glTF (M6) will need;
  caching by identity keeps binding cheap without a resource manager.

## Consequences
- Push constants are now exactly 128 bytes (the guaranteed minimum); the
  next per-object data must move into a uniform buffer.
- Texture cache is unbounded until shutdown (like the mesh cache); eviction
  is future work when asset counts justify it.
- One sampler policy for all textures; clamp-to-edge assets (skyboxes,
  atlases) will need per-texture sampler settings later.
- Roughness/metallic/AO read separate textures' R channels; glTF's packed
  ORM texture will be unpacked or sampled with channel swizzles in M6.
