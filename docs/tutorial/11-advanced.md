# 11. Advanced Topics

## Synchronization (why the renderer looks the way it does)

Two frames in flight. Per frame: a fence (CPU waits for GPU completion), an
`imageAvailable` semaphore (GPU waits for the acquired image). Per swapchain
image: a `renderFinished` semaphore (presentation waits for rendering).
`renderFinished` must be per-image because the CPU cannot observe when
presentation stops using it. The fence is reset only after a successful
acquire, or an early return would deadlock the next wait. `waitIdle` appears
only on resize, shutdown, mesh re-upload and screenshots — never per frame.
Depth images and uniform buffers are per frame slot so concurrent frames
never share attachments or mutable data.

## Frustum culling

Planes are extracted from the view-projection matrix (Gribb–Hartmann, with
the Vulkan near-plane adjustment); each draw item's world bounding sphere is
tested before recording. Culled count is in `RenderStats`.

## Transparency, fog, wireframe

Alpha < 1 items render after opaque ones, sorted back-to-front, with blending
and depth-write off. Fog is exponential-squared by camera distance in the
fragment shader. Wireframe uses a second pipeline with line polygon mode when
the GPU exposes `fillModeNonSolid`; otherwise it is disabled with a warning.

## What is deliberately not here yet

Textures/descriptors beyond the frame uniform, shadow maps, HDR/tone
mapping/bloom, MSAA, instancing, LOD, GPU particles. Each needs the
descriptor/texture foundation first; the roadmap orders them so each lands on
a working base instead of all at once.
