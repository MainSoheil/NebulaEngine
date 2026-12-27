# 10. Debugging & Performance

## Logging & console

`nebula::log::debug/info/warn/error` with `std::format` syntax. Messages go to
stderr and a bounded in-memory history (`log::history()`), which is the editor
console's data source. `log::setMinLevel` filters; validation-layer messages
arrive through the same path with subsystem context.

## Statistics (measured, never faked)

The title bar shows FPS and CPU frame ms. `Renderer::stats()` reports draw
calls, triangles, vertices, frustum-culled items, active lights, GPU mesh
cache size and viewport size for the last frame. Press `H` in the sandbox for
a hierarchy + stats dump. GPU frame time is intentionally absent until
timestamp queries land — estimated numbers would be worse than none.

## Validation & smoke tests

Debug builds enable the Khronos validation layer with synchronization checks.
`nebula_sandbox --frames 300` exits 0 only with zero validation errors
(2 = validation errors, 1 = fatal), which makes it CI-friendly.
`--screenshot out.ppm` saves the first frame for visual regression checks.
Unit tests (`ctest`) cover timestep, transforms, camera, primitives, scene
hierarchy, frustum culling, editor operations, serialization and logging —
all without a GPU.

## Common problems

- **Black screen, no errors:** check the camera is looking at the scene and
  near/far planes bracket it; press `H` to confirm draw calls > 0.
- **Object invisible from one side:** winding/normals — try `F1` wireframe.
- **Validation sync hazard:** a barrier's stage/access masks don't match the
  work they order; see `docs/ARCHITECTURE.md` synchronization table.
