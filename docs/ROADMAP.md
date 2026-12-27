# Roadmap

## Done
**M1 – Foundation.** Reproducible MinGW build, application loop, fixed timestep, SDL3
window and input, Vulkan 1.3 device and swapchain, resize, synchronization, validation,
clear screen, tests.

**M2 – Scene & rendering foundation (0.2).** glslc shader pipeline with embedded
SPIR-V, depth buffering, vertex/index buffers with a GPU mesh cache, procedural
primitives (plane/cube/sphere/cylinder/cone/grid/axes) and custom meshes,
Transform/Camera (perspective + orthographic), Scene/Entity hierarchy with
parent-child transforms, PBR materials, directional/point/spot lights (max 8),
fog, transparency, frustum culling, wireframe debug view, editor core
(selection, ray picking, gizmo modes/axis constraints/snapping, hierarchy
operations, edit/play runtime state) with a keyboard/mouse sandbox front-end,
text scene serialization, logging history/console data, render statistics,
screenshots, Linux CMake presets, minimal example template, 12-part tutorial.

**M3 – Textures & materials (0.3).** Image loading (vendored stb_image) and
procedural texture generators with serializable descriptors; six PBR maps
(base colour/normal/roughness/metallic/AO/emissive) with correct sRGB/linear
handling, staging uploads, mip generation, anisotropic sampling, per-material
descriptor sets with neutral fallbacks, derivative normal mapping, texture
serialization, demo scene. Also: real edit/play isolation — Play snapshots
the authored scene (deep copy incl. cloned meshes/textures), simulation
mutates only the runtime copy, Stop restores the authored scene; editor
mutations are refused while playing.

## Next (dependency order)
- **M4 – ImGui editor panels.** Dear ImGui (SDL3 + Vulkan backends, dynamic
  rendering) as an opt-in CMake option: viewport, hierarchy, inspector,
  asset browser, console, profiler graphs — all bound to the existing
  `nebula::Editor` API (ADR 0002).
- **M5 – Shadows & environment.** Directional shadow mapping, skybox/
  environment lighting, HDR render target + tone mapping.
- **M6 – Model importing.** glTF/GLB loading into MeshData/Material/Scene.
- **M7 – Physics base.** Vulkan-free module: particles, gravity, orbits,
  previous/current state interpolation, tests; sandbox simulation scenes.
- **M8 – Collisions and rigid bodies.**
- **M9 – Compute.** GPU particles; instanced rendering for large counts.
- **M10+** Cloth, soft bodies, fluids, post-processing (bloom, SSAO, DOF),
  MSAA, LOD, audio.

## Rules
One milestone at a time; each lands built, tested, documented and demoed.
Optional GPU features are queried, never assumed. No feature is documented
before it exists.
