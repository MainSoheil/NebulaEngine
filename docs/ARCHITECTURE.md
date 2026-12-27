# Architecture (as of version 0.3)

## Modules and dependencies

```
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
- Physics does not exist yet; it will plug into `fixedUpdate` and stay
  renderer-free.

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

Physics will plug into step 3 and must not include renderer headers.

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
| Pipelines (opaque/transparent/wireframe/line) | fixed GPU state + shaders | rebuilt if swapchain format changes |
| GPU mesh cache | vertex/index buffers per MeshData id+version | renderer, until shutdown |

All are `vk::raii` objects. **Member order is destruction order**, so do not reorder
members without thinking about it.

## SDL3 and Vulkan

SDL creates the window with `SDL_WINDOW_VULKAN`, which loads `vulkan-1.dll`. It then
provides three things: `vkGetInstanceProcAddr` (from which Vulkan-Hpp loads every other
function), the instance extensions this window system needs, and the `VkSurfaceKHR`.

## How a frame reaches the GPU

`record()` does not execute anything. It writes commands into a command buffer:
transition colour+depth, begin rendering (clear), set viewport (negative height:
the single Y-flip), bind descriptor set, then per visible item bind pipeline,
push constants (model + material), bind buffers, draw. Opaque first,
transparent sorted back-to-front; frustum-culled items never record. End
rendering, transition for presentation. `submit2` hands the buffer to the
queue; `presentKHR` asks for the image to be shown. Shaders are GLSL compiled
by CMake (`glslc`) and embedded as SPIR-V arrays (ADR 0003).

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
