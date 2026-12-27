# Architecture (as of milestone 1)

## Modules and dependencies

```
sandbox ──> core (Application, Experiment, FixedTimestep, Log)
              ├──> platform (Window, Input)           SDL3 lives here
              └──> renderer (Renderer, FrameData)     Vulkan lives here
renderer ──> platform/sdl/VulkanBridge                the one SDL <-> Vulkan seam
```

- `nebula_engine` links SDL3 and Vulkan **PRIVATE**, so the sandbox cannot include them.
- `FrameData` is the contract between your code and the renderer. It holds GLM types only.
- `FixedTimestep` is pure logic and unit-tested.
- Scene and physics modules do not exist yet.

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

All are `vk::raii` objects. **Member order is destruction order**, so do not reorder
members without thinking about it.

## SDL3 and Vulkan

SDL creates the window with `SDL_WINDOW_VULKAN`, which loads `vulkan-1.dll`. It then
provides three things: `vkGetInstanceProcAddr` (from which Vulkan-Hpp loads every other
function), the instance extensions this window system needs, and the `VkSurfaceKHR`.

## How a frame reaches the GPU

`record()` does not execute anything. It writes commands into a command buffer:
change the image layout, begin rendering (which clears), end rendering, change the layout
for presentation. `submit2` hands the buffer to the queue; the GPU runs it later.
`presentKHR` then asks for the image to be shown.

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

Decided, applied when geometry arrives (milestone 3):
- Right-handed world: **+X right, +Y up, -Z forward**. 1 unit = 1 metre.
- Vulkan's clip space has +Y down. Flip once, with a negative viewport height, and
  nowhere else (not in matrices or shaders).
