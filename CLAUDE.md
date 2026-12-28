# Nebula: instructions for development sessions

C++20, SDL3, Vulkan 1.3 via Vulkan-Hpp RAII, GLM, CMake, MinGW-w64 GCC on Windows.
The owner is learning Vulkan: explain ownership and synchronization, prefer readable code.

## Build
`cmake --preset debug && cmake --build --preset debug && ctest --preset debug`
Smoke test: `build/debug/bin/nebula_sandbox.exe --frames 300` must exit 0.
Linux: `cmake --preset linux-debug` (same source, no machine paths in presets).
Current version 0.8: scene/entities, primitives, PBR materials with six
texture maps (stb_image + procedural, ADR 0004), 3 light types with
directional shadow mapping, analytic sky + SH environment lighting, HDR
RGBA16F pipeline with ACES/Reinhard tone mapping + exposure (ADR 0006),
editor core with edit/play snapshot isolation, Dear ImGui visual editor
(vendored 1.91.8 docking, ADR 0005, NEBULA_BUILD_EDITOR), serialization,
stats with GPU timestamps, glTF/GLB model importing (vendored cgltf
1.15, ADR 0007; asset layer produces MeshData/Material/Scene, scene
files reference models by path+node+primitive), physics foundation
(M7, ADR 0008: double-precision bodies, leapfrog KDK default, uniform +
N-body gravity with disclosed softening, sequential-impulse contacts,
sleeping, diagnostics) and simulation depth (M8, ADR 0009: joints with
limits/breakable thresholds in the contact solver loop, box-box clipping
manifolds, capsule, swept CCD, XPBD cloth + pressure soft bodies with
one-way coupling; JointComponent/ClothComponent/SoftBodyComponent on
Entity, ScenePhysics builds them after bodies at Play and writes dynamic
meshes via version bump — renderer retires replaced buffers, never
waitIdle per frame; soft compliance must stay >= ~1e-6), screenshots.
Next: M9 compute (GPU particles, instancing, streaming dynamic buffers)
— see docs/ROADMAP.md. Tutorial: docs/tutorial/ (18 parts).

## Rules
- Vulkan only in `engine/src/renderer/vulkan`; SDL only in `engine/src/platform/sdl`.
  `VulkanBridge` is the sole file knowing both. Public headers include neither.
- Physics, scene and editor code never depend on Vulkan or SDL; they meet the
  renderer only through FrameData. Physics state is double precision; float
  only at the ScenePhysics write-back boundary. Authored physics data lives
  in PhysicsComponent; simulation state lives in PhysicsWorld. Editor operations land in nebula::Editor
  with a test before any UI binds to them (ADR 0002).
- Shaders: edit assets/shaders/*.vert|frag; CMake compiles+embeds SPIR-V.
  Keep FrameUniform/PushConstants layouts in sync with GLSL (static_asserts).
  Push constants are at the 128-byte limit; new per-object data needs a UBO.
- Importer types (cgltf) stay in engine/src/assets; renderer/scene/editor
  only see MeshData/Material/Entity. Import warnings, never crashes.
- Descriptors: set 0 = per-frame uniform + shadow map + HDR target,
  set 1 = per-material six maps.
  Colour maps sRGB, data maps linear — decided by role, never by file type.
- Edit/play: simulation mutates Editor::activeScene() only; authored scene
  is never touched while playing (snapshot on play, discarded on stop).
- Never link the Vulkan loader. No direct `vk*()` calls (`VK_NO_PROTOTYPES`).
- Use `vk::raii` for ownership and designated initializers for Vulkan structs.
- No `waitIdle` in the per-frame path. Fix every validation message.
- Errors: throw on failure; never swallow a Vulkan error silently.
- Naming: `PascalCase` types, `camelCase` functions, trailing `_` for private members,
  `kName` constants. 4 spaces. Comments say why.
- One milestone at a time (docs/ROADMAP.md). Claim only what was built and run.
- Update README and docs/ARCHITECTURE.md with the code.
