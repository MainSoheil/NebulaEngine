# 3. Architecture

```
engine/include/nebula/    public API (no SDL or Vulkan headers, ever)
  core/      Application, Experiment, FixedTimestep, Log
  platform/  Window, Input
  scene/     Transform, Camera, Scene, SceneSerializer
  renderer/  FrameData, Mesh, Material, Light, Frustum, Renderer
  editor/    Editor (selection, picking, gizmos, hierarchy operations)
engine/src/               implementation; SDL only in platform/sdl,
                          Vulkan only in renderer/vulkan, VulkanBridge is
                          the single file that knows both
sandbox/                  demo scene + keyboard/mouse editor front-end
examples/minimal/         copy-me project template
assets/shaders/           GLSL sources (compiled + embedded by CMake)
tests/                    GPU-free unit tests
docs/                     this guide, ARCHITECTURE.md, ROADMAP.md, decisions/
```

## Rules that keep it clean

1. Public headers include neither SDL nor Vulkan. `nebula_engine` links both
   PRIVATE, so violating this is a compile error, not a code-review comment.
2. Scene/physics/editor logic never depends on the renderer; they meet only
   through `FrameData`.
3. RAII ownership everywhere (`vk::raii`, smart pointers). Member declaration
   order is destruction order — read the comments before reordering.
4. Errors throw with context; Vulkan errors are never swallowed. Validation
   messages are bugs to fix, not noise.
5. One consistent style: `PascalCase` types, `camelCase` functions, trailing
   `_` for private members, comments explain *why*.

## Subsystem communication

`Application` owns `Window`, `Renderer`, `Input` and the fixed timestep, and
drives an `Experiment` (your code) through `fixedUpdate` / `update` /
`render`. A typical experiment owns a `Scene` and an `Editor`; each frame the
scene fills `FrameData`, the renderer draws it and reports `RenderStats`.
Logging is a single free-function API (`nebula::log`) with an in-memory
history the editor console reads.
