# 9. Extending Nebula

## A new procedural mesh

Fill a `MeshData`, call `computeNormals()` if needed, assign it to an entity.
The renderer uploads and caches it automatically. Register a name in
`makePrimitive` if scene files / the editor create-menu should know it.

## A new material property

Add the field to `Material`, pack it into `PushConstants` in
`Renderer.cpp` (112/128 bytes used) or the frame uniform, declare it in both
shaders, use it in `mesh.frag`, extend the serializer, and document it here.
Keep the C++ and GLSL layouts in sync — the `static_assert`s catch size drift.

## A new component-like feature

Add an optional field to `Entity` (like `light`), handle it in
`Scene::buildFrame` or your experiment's `fixedUpdate`, serialize it, and add
a test. Only introduce a general component system when several features need
the same machinery.

## A new rendering feature

Work inside `engine/src/renderer/vulkan/`. Pipelines are created in
`makePipeline`; per-frame data goes in `FrameUniform`; per-object data in
push constants. Query optional GPU features before enabling them (see
`fillModeNonSolid`), never assume. Add a demo object to the sandbox scene so
the feature is visible and regression-testable with `--screenshot`.

## A new editor panel (ImGui milestone)

Panels read/write `Editor` and `Scene` only — no Vulkan types in panel code
beyond the ImGui backend. If a panel needs an operation, add it to `Editor`
first with a unit test, then bind the widget to it.

## A new subsystem (physics, audio, ...)

Create `engine/include/nebula/<name>/` + `engine/src/<name>/`, add sources to
`engine/CMakeLists.txt`, keep it free of SDL/Vulkan unless it is inherently
platform/rendering, drive it from `Experiment::fixedUpdate`, and expose debug
drawing through `FrameData` line meshes. Physics must run without a graphics
context.
