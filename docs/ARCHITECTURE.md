# Architecture (as of version 0.10)

## Modules and dependencies

```
editor (nebula_editor, ImGui panels) ──> EditorUi ──> renderer (offscreen viewport)
assets (ModelImporter: glTF/GLB ──> MeshData/Material/Entity; cgltf private)
sandbox ──> core (Application, Experiment, FixedTimestep, Log)
              ├──> platform (Window, Input)           SDL3 lives here
              ├──> scene (Scene, Entity, Camera, Transform, serializer)
              ├──> editor (Editor: selection, picking, gizmos)
              └──> renderer (Renderer, FrameData, Mesh, Material, Light)
renderer ──> platform/sdl/VulkanBridge                the one SDL <-> Vulkan seam
scene ──buildFrame()──> FrameData ──> renderer        plain data, no Vulkan/SDL
```

- `nebula_engine` links SDL3 and Vulkan **PRIVATE**, so the sandbox cannot include them.
- `FrameData` is the contract between scene/physics code and the renderer:
  draw items (mesh + model matrix + material), lights, camera, fog. GLM types only.
- `FixedTimestep`, scene, editor logic, frustum culling and serialization are
  pure logic and unit-tested without a GPU.
- Model importing (M6, ADR 0007) lives in the asset layer
  (`nebula/assets/ModelImporter.hpp`): vendored cgltf parses, Nebula code
  converts to MeshData/Material/Entity. The renderer never depends on the
  importer; scene files reference imported models by path+node+primitive
  and re-import on load, applying saved material overrides.
- Physics (M7, ADR 0008; M8 simulation depth, ADR 0009) is renderer-free:
  `nebula/physics/Physics.hpp` (double-precision `PhysicsWorld`, leapfrog
  KDK / semi-implicit Euler, uniform + softened N-body gravity,
  sweep-and-prune broadphase, sequential-impulse contacts with box-box
  clipping manifolds and speculative margin, capsule shape, swept CCD,
  sleeping, diagnostics) plus `Deformable.cpp` (XPBD cloth and pressure
  soft bodies, one-way coupled to rigid bodies) and `PhysicsScene.hpp`
  (`ScenePhysics` bridge). Hard joints are constraint rows in the same
  velocity loop as contacts; springs are force elements.
  `PhysicsComponent`/`JointComponent`/`ClothComponent`/`SoftBodyComponent`
  are authored data on `Entity` (inspector + serialization, joint targets
  by name/id); simulation state lives only in the world. `Editor::play()`
  builds the bridge from the runtime snapshot — bodies first, then
  joints/cloth/soft, because `PhysicsWorld::clear()` wipes all of them —
  front-ends step it from `fixedUpdate`, `stop()` discards it. Cloth/soft
  entities get a dynamic mesh in the runtime scene (world-space vertices,
  identity transform, version bump per write-back; the renderer retires
  replaced GPU buffers for one frame instead of `waitIdle`, and the mesh
  keeps one cache id for its whole life).
- Compute (M9, ADR 0010) stays behind the FrameData contract:
  `ParticleComponent`/`InstancingComponent`/`NBodyComponent` are
  authored data on `Entity` (inspector + serialization, undoable
  setters); `Scene::buildFrame` emits `ParticleDrawItem` /
  `InstancedDrawItem` / `NBodyDrawItem`; only the Vulkan renderer
  dispatches. Capability is queried at startup (queue compute bit,
  workgroup invocation/count limits, storage-buffer range — logged);
  particle workgroup size is a specialization constant
  (`min(256, limit)`), capacities clamp to queried limits, and with no
  compute the systems are skipped with a warning (no CPU fallback, by
  design). Particle state is one 32 B record per particle in a storage
  buffer, integrated by `particles.comp`, respawned by budget: the CPU
  accumulates `emissionRate * dt` with fractional carry and dead
  particles claim slots via an atomic counter — exact long-term rate,
  no sorting/free-list/readback. Rendering is one instanced billboard
  draw per system into the HDR target. Instancing expands a recipe
  deterministically on the CPU into 80 B `InstanceData` records read
  from a storage buffer at descriptor set 2 — one scene draw (plus one
  shadow draw) per field, per-field bounds culling only. Streaming:
  a per-frame-slot host-visible coherent ring buffer receives
  dynamic-mesh vertices and instance data by memcpy in
  `prepareUploads()` (after that slot's fence); vertices are copied to
  the persistent device-local buffer inside the frame command buffer,
  instances are read directly from the ring. The GPU N-body stretch
  (tiled all-pairs, ping-pong buffers, same 32 B layout, shared
  billboard pipeline) is float32 and visual, deliberately separate
  from the verified double-precision `PhysicsWorld`.
- Shadows/post (M10, ADR 0011): spot (perspective) and point (six-face
  cube) shadow maps join the directional map, caps 1 directional /
  4 spot / 2 point casters, first in scene order win, one 2D/cube map
  per slot (descriptor set 0 bindings 3-8, white fallbacks). Cube
  faces render with positive-height viewport + clockwise-front-face
  pipelines; receiver depth is planar (major-axis), not radial. MSAA
  (default 4x, clamped to queried format/device limits) multisamples
  the HDR scene pass and resolves into the HDR target before a
  half-resolution bright-pass + separable Gaussian bloom chain,
  composited in the tone-map pass. SSAO evaluated, deferred.
  Validation: `--validation`/`NEBULA_VALIDATION` toggle, sync checks
  on, exit 2 on errors (docs/VALIDATION.md, tutorial 20).
- The visual editor (`editor/`, M4) is a separate executable behind
  `NEBULA_BUILD_EDITOR`. Panels include `<imgui.h>` and call
  `nebula::Editor`; the SDL3/Vulkan ImGui backends and the offscreen
  viewport target live behind `nebula/editor/EditorUi.hpp` (pimpl, no
  ImGui/SDL/Vulkan types in the header). Dear ImGui 1.91.8 docking is
  vendored under `third_party/imgui/` (ADR 0005).

## Application lifecycle

Construction order: `Window` (SDL), then `Renderer` (Vulkan). Destruction is the reverse,
which C++ guarantees from member declaration order.

Each frame:

1. Poll events into `Input`. If minimized, sleep and skip the rest.
2. Apply simulation keys (pause, step, speed, reset).
3. `FixedTimestep::advance` gives N; call `Experiment::fixedUpdate(dt)` N times (120 Hz).
4. `Experiment::update` (per frame), then `Experiment::render(frame, alpha)`.
5. `Renderer::drawFrame(frame)`.

`alpha` says how far we are between the previous and current simulation state. Blend
with it for smooth motion at any frame rate. After a stall at most 16 steps run; the
rest of the backlog is dropped.

Physics plugs into step 3 (`Editor::stepPhysics`) and includes no renderer headers.

## Vulkan objects and ownership

| Object | What it is | Owner / lifetime |
|---|---|---|
| Instance | the app's connection to the Vulkan loader | `VulkanContext`, whole run |
| Debug messenger | routes validation messages to our log | `VulkanContext` |
| Surface | the SDL window as Vulkan sees it | `VulkanContext` |
| Physical device | a GPU we can query (nothing to destroy) | `VulkanContext` |
| Device | our session with that GPU; creates everything below | `VulkanContext` |
| Queue | where command buffers are submitted | owned by the device |
| Swapchain | the images the window shows | `Swapchain`, rebuilt on resize |
| Image views | how an image is accessed | `Swapchain` |
| Command pool / buffer | memory for, and a recorded list of, GPU commands | one per frame in flight |
| Semaphores, fence | ordering (below) | per frame or per image |
| Depth image/view | per-frame depth attachment | one per frame in flight, rebuilt on resize |
| Uniform buffer + descriptor set 0 | camera/lights/fog for the frame | one per frame in flight, host-mapped |
| Material descriptor set 1 | six combined image samplers per material | cached by texture id+version, pool of 512 |
| GPU texture cache | image/memory/view per TextureData id+version, mip chain | renderer, until shutdown |
| Sampler | trilinear, Repeat, ≤8× anisotropy (queried) | one shared by all textures |
| Pipelines (opaque/double-sided/transparent/wireframe/line) | fixed GPU state + shaders | rebuilt if swapchain format changes |
| GPU mesh cache | vertex/index buffers per MeshData id+version | renderer, until shutdown |
| Offscreen viewport image/view/depth | tone-mapped scene image sampled by ImGui | renderer, rebuilt on panel resize |
| HDR scene target | RGBA16F (queried, LDR fallback) scene colour before tone mapping | one per frame slot, rebuilt on resize |
| Shadow map | depth-only image for the first directional castShadow light | renderer, recreated on size change |
| Sky/tonemap pipelines | fullscreen-triangle passes (analytic sky, tone mapping) | rebuilt if target formats change |
| Viewport descriptor set | ImGui texture registration for the viewport | EditorUi, recreated with the target |
| Timestamp query pool | GPU frame + compute timing (4 queries) | one per frame in flight |
| Particle/N-body system | state SSBO (32 B/record) + spawn counter + params | renderer, keyed by entity; retired deferred on seed/capacity change or >600 unseen frames |
| Streaming ring | host-visible coherent buffer (transfer-src + storage) | one per frame slot, pre-sized per frame, cursor reset after slot fence |
| Instance descriptor set 2 | storage buffer view into the ring | per frame slot, pool reset in prepareUploads |

All are `vk::raii` objects. **Member order is destruction order**, so do not reorder
members without thinking about it.

## SDL3 and Vulkan

SDL creates the window with `SDL_WINDOW_VULKAN`, which loads `vulkan-1.dll`. It then
provides three things: `vkGetInstanceProcAddr` (from which Vulkan-Hpp loads every other
function), the instance extensions this window system needs, and the `VkSurfaceKHR`.

## How a frame reaches the GPU

`recordScene()` does not execute anything. It writes commands into a command
buffer in passes (M5, ADR 0006; compute section M9, ADR 0010), identical
for the sandbox swapchain and the editor viewport: (0) compute section —
streaming copies, particle/N-body dispatches (timestamped; see
Synchronization); (1) shadow passes (M10, ADR 0011) — casters drawn
depth-only into the directional map, up to four spot maps and up to two
point cube maps (six faces each, positive-height viewport: cube
sampling is Y-mirrored against the mesh convention), first
`castShadow` lights in scene order win the slots, then barriers to
shader-read; (2) HDR scene pass — analytic sky fullscreen triangle, then
meshes into the RGBA16F target (negative viewport height: the single
Y-flip), optionally multisampled and resolved into the HDR target
(MSAA count queried/clamped, default 4x), opaque first, transparent
sorted back-to-front, frustum-culled items never record; (3) bloom —
half-resolution bright pass (exposure applied before the threshold) +
separable blur, composited in (4) the tone-map pass — fullscreen
triangle sampling the HDR target, exposure + bloom + ACES/Reinhard/none
curve, writing linear values into the sRGB final image so hardware
encodes once. `submit2` hands the buffer
to the queue; `presentKHR` asks for the image to be shown. Shaders are GLSL
compiled by CMake (`glslc`) and embedded as SPIR-V arrays (ADR 0003).
Environment/post settings travel in FrameData; shadow fitting, sky SH and
tone curves are pure maths in `nebula/renderer/RenderMath.hpp`, unit-tested
without a GPU.

## Synchronization

The CPU and GPU run at the same time, so order must be stated explicitly.

| Primitive | Who waits | For what |
|---|---|---|
| Fence `finished` (per frame) | CPU | the GPU is done with this frame's command buffer |
| Semaphore `imageAvailable` (per frame) | GPU | the acquired image is ready |
| Semaphore `renderFinished` (**per image**) | presentation | rendering into that image is done |

- Two frames in flight: enough to keep the GPU busy without extra input lag.
- `renderFinished` is per image, not per frame: the CPU cannot tell when presentation has
  stopped using it, only that the image was acquired again.
- The first barrier's source stage is `ColorAttachmentOutput`, the same stage the submit
  waits at. That links the layout change to the acquire. Changing it to `eNone` produces
  a `WRITE_AFTER_READ` hazard from synchronization validation.
- The fence is reset only after a successful acquire, so an early return cannot deadlock.
- `waitIdle` is used only on swapchain recreation and shutdown.
- Compute hazards (M9) get explicit barriers, reasoned at the top of
  `RendererImpl.hpp`: particle buffer previous vertex reads + compute
  writes -> compute read/write -> vertex reads; spawn counter previous
  atomic writes -> `vkCmdFillBuffer` zero -> atomic claims; dynamic
  vertex buffers previous vertex-input reads + transfer writes ->
  transfer copy -> vertex-input reads; host-written ring/params -> a
  global host-write barrier before transfer/compute/vertex reads;
  N-body ping-pong compute -> compute between substeps, final write ->
  vertex read. Single graphics queue, two frames in flight, descriptor
  sets 0 frame / 1 material-or-particle-SSBO / 2 instances. M10 ran
  the Khronos validation layer with synchronization checks over all
  of this on lavapipe: no hazards reported (three unrelated bugs
  found and fixed — see [VALIDATION.md](VALIDATION.md)). A
  real-GPU/Windows run is still owed.

## Editor frame (M4, HDR path M5)

`EditorUi::render()` records one command buffer: the shared three-pass
scene path (shadow, HDR, tone-map) into the offscreen viewport image,
barrier to shader-read, then the ImGui pass into the acquired swapchain
image with dynamic rendering. Same fence/semaphore pattern as `drawFrame`;
`waitIdle` only when the viewport target is recreated on panel resize.
GPU frame time is measured with timestamp queries around the recorded work
and reported unavailable when the queue family cannot timestamp.

Undo/redo is snapshot-based in `nebula::Editor` (scene copy + selection,
transactions coalesce drags, cap 100). Gizmo maths is pure functions in
`nebula/editor/Gizmo.hpp`; the viewport draws handles and feeds deltas.

## Resizing

The swapchain is rebuilt when the window's pixel size changes or Vulkan reports it as
suboptimal or out of date, passing the old one as `oldSwapchain`.

Known limits: on Windows, drawing is expected to stall while a window edge is being
dragged (the OS runs its own event loop). `waitIdle` does not formally cover
presentation; `VK_KHR_swapchain_maintenance1` would close that gap later.

## Conventions

In effect now:
- Colours are linear RGB; the sRGB swapchain encodes them.
- `GLM_FORCE_RADIANS`, `GLM_FORCE_DEPTH_ZERO_TO_ONE`, set once in CMake.

- Right-handed world: **+X right, +Y up, -Z forward**. 1 unit = 1 metre.
- Vulkan's clip space has +Y down. Flip once, with a negative viewport height, and
  nowhere else (not in matrices or shaders). Front face is counter-clockwise
  under that flip.
- Materials/lights are linear-space PBR (GGX + Lambert); max 8 lights/frame.
- Texture colour space is decided by map role: base colour/emissive are sRGB
  images, normal/roughness/metallic/AO are linear. Null maps bind neutral
  fallbacks; scalars multiply maps. Push constants are at 128 bytes.
- Edit/play: `Editor::play()` deep-copies the authored scene (cloned meshes
  and textures, fresh ids); simulation mutates `activeScene()` only, editor
  mutations are refused while playing/paused, `stop()` discards the copy.
- Editor logic (`nebula::Editor`) is UI-free; front-ends bind to it (ADR 0002).
- ImGui types are confined to `editor/` and `engine/src/editor/ImGuiLayer.cpp`;
  panels never touch Vulkan resources and mutate only through `Editor`.
- Compute capability is queried, never assumed; GPU particle/N-body
  state is write-only from the CPU (no readback). `MeshData::touch()`
  with unchanged vertex/index counts means streaming upload; topology
  or index-content changes take the synchronous path.
