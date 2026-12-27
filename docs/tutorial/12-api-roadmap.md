# 12. API Reference & Roadmap

## Public API at a glance

- `Application` / `ApplicationConfig` — window + renderer + loop; runtime
  controls (`setPaused`, `singleStep`, `setTimeScale`, `requestScreenshot`,
  `renderStats`, `setRelativeMouse`).
- `Experiment` — your code: `fixedUpdate(dt)`, `update(input, dt)`,
  `render(frame, alpha)`, `reset()`.
- `Input` / `Key` / `MouseButton` — keyboard, mouse position/delta/wheel.
- `Scene` / `Entity` — create/destroy/reparent, world matrices, `buildFrame`.
- `Transform`, `Camera` — TRS + quaternion; perspective/orthographic, fly helpers.
- `MeshData`, `makePlane/Cube/Sphere/Cylinder/Cone/Grid/Axes/Primitive`.
- `Material`, `Light` — PBR parameters; directional/point/spot.
- `FrameData` / `DrawItem` — renderer input contract.
- `Editor` — selection, picking, gizmos, hierarchy ops, runtime state.
- `serializeScene` / `loadScene` / `saveScene` — `.nebula` text format.
- `log::debug/info/warn/error`, `log::history` — logging + console data.
- `Renderer::stats`, `RenderStats` — measured frame statistics.

Headers under `engine/include/nebula/` are the reference; each class comment
states ownership and lifetime expectations.

## Current limitations

No textures, shadows, model importing, ImGui panels, physics, audio, MSAA or
post-processing. One queue family (graphics+present), max 8 lights, mesh
cache grows until shutdown, picking uses bounding spheres (not triangles),
scene files reference built-in primitives by name.

## Roadmap

See `docs/ROADMAP.md`. Next: textures + descriptor sets, ImGui editor panels,
shadow mapping, glTF loading, physics base — in that dependency order.
