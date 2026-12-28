# 14. The visual editor (M4)

Version 0.4 adds `nebula_editor`: a Dear ImGui application for working with
scenes visually. This part explains how it is put together, how to use it,
and how to extend it. The design decision is ADR 0005; the short version is
that ImGui is vendored, optional (`NEBULA_BUILD_EDITOR`, on by default for a
top-level build), and confined to the editor layer.

## Building and running

```powershell
cmake --preset debug
cmake --build --preset debug --parallel
.\build\debug\bin\nebula_editor.exe
```

Linux: `cmake --preset linux-debug`, then `./build/linux-debug/bin/nebula_editor`.
Turn it off with `-DNEBULA_BUILD_EDITOR=OFF`; the sandbox, examples and tests
do not depend on it. CLI flags mirror the sandbox: `--frames N` (smoke run),
`--screenshot out.ppm`, `--scene file.nebula`. Without `--scene`, the editor
opens `examples/demo.nebula` when it can find it.

## The panels

- **Viewport** — the scene, rendered offscreen (below). Click to select,
  drag the coloured gizmo handles to translate/rotate/scale (`1/2/3` switch
  mode), hold Right Mouse to look around, `WASD`+`Q/E` to move, wheel to
  dolly, `F` to focus the selection. Toolbar toggles: grid, wireframe,
  local/world gizmo axes, snapping (translation grid, 15° rotation, 0.1
  scale by default).
- **Hierarchy** — the entity tree. Click to select, right-click for
  rename/duplicate/delete/create-child, drag an entity onto another to
  reparent it (drag to empty space to unparent). Cycles are refused.
- **Inspector** — name, visibility, transform, mesh assignment with geometry
  statistics, the full PBR material including the six texture map slots
  (load by path or clear), and light properties. Only properties the engine
  actually implements are editable; shadow casting is shown disabled until
  M5 implements shadow mapping.
- **Assets** — browse the project `assets/` folder by category (models,
  textures, materials, shaders, scenes), apply a texture to the selected
  material, load a scene, or import a file (copied into `assets/imported/`).
  Model importing itself arrives with glTF in M6; until then models are
  listed and can be imported to the folder but not placed.
- **Console** — the engine log history with timestamps and level filters.
  Validation messages, shader/resource errors and editor refusals all land
  here, because everything logs through `nebula::log`.
- **Profiler** — FPS, CPU frame time, GPU frame time measured with Vulkan
  timestamp queries (shown as *unavailable*, never estimated, when the
  queue family cannot timestamp), draw calls, triangles, vertices, lights,
  visible/culled counts, mesh/texture memory, and history graphs.
- **Toolbar / menus** — save/load scene, Play/Pause/Resume/Step/Stop/Reset,
  undo/redo (`Ctrl+Z`/`Ctrl+Y`), create primitives and lights.

Play uses the v0.3 snapshot isolation: the authored scene is deep-copied,
simulation mutates only the copy, editor mutations are refused while
playing, and Stop restores the authored scene exactly.

## How the viewport works (the interesting part)

The renderer used to draw straight into a swapchain image. The editor needs
the scene inside a panel, so `EditorUi::render()` records one command buffer
that does two passes:

1. **Scene pass** into an offscreen colour image (same format as the
   swapchain, so the existing pipelines are reused unchanged) with its own
   depth image. A barrier then transitions it from colour-attachment to
   shader-read layout.
2. **UI pass** into the acquired swapchain image using dynamic rendering,
   where ImGui samples the offscreen image as an ordinary texture
   (`ImGui_ImplVulkan_AddTexture` registered its descriptor set).

Same queue, same fence/semaphore pattern as `Renderer::drawFrame`, no extra
submission and no `waitIdle` per frame. The offscreen image is recreated
only when the panel size changes (one GPU wait, like swapchain recreation);
the panel reports its pixel size each frame, so high-DPI displays render at
native resolution and a resize takes effect one frame later. Minimized
windows skip presenting entirely.

Ownership, briefly: the renderer owns the offscreen image/view/depth and the
sampler; `EditorUi` owns the ImGui context, both backends, and the viewport
descriptor set; the editor application owns the scene and panels and never
sees a Vulkan handle. `EditorUi.hpp` contains no ImGui, SDL or Vulkan types.

## Undo, gizmos and where the logic lives

Panels do not edit the scene directly; they call `nebula::Editor`, the same
tested logic layer the sandbox uses (ADR 0002). Two M4 additions live there:

- **Undo/redo** is snapshot-based: before a mutation, the editor stores a
  copy of the authored scene (mesh/texture data are shared pointers, so this
  is cheap) plus the selection. One mechanism therefore undoes create,
  delete-with-subtree, duplicate, rename, reparent, transform, material and
  light edits. Continuous edits wrap themselves in a transaction
  (`beginTransaction`/`endTransaction`) so a whole inspector or gizmo drag
  is one undo step. History is capped at 100 entries and refused while
  playing.
- **Gizmo maths** (`nebula/editor/Gizmo.hpp`) is pure functions: axis
  directions in world/local space, screen projection of an axis, drag amount
  along an axis, handle hit-testing, and applying a drag to the transform
  captured at drag start — which is what makes snapping land on exact grid
  values. The viewport only draws handles and feeds mouse deltas in.

Both are covered by GPU-free unit tests (`tests/engine/EngineTests.cpp`:
`gizmoMaths`, `undoRedo`, `gizmoDragSession`).

## Input capture

ImGui gets first claim on input. Camera movement, picking and gizmo drags
only happen while the viewport is hovered and no gizmo handle is active;
keyboard shortcuts are ignored while a text field has focus
(`EditorUi::wantCaptureKeyboard()`). Interacting with a panel can therefore
never select an object or move the camera by accident.

## Extending the editor

- **A new panel**: add a function in `editor/src/main.cpp` that calls ImGui
  widgets between `ui.beginFrame()` and `ui.render(frame)`, and mutate the
  scene only through `Editor` methods (add the operation there first, with a
  test, if it does not exist).
- **A new editable property**: expose it in the inspector inside a
  transaction, apply it through an `Editor` setter, and make sure scene
  serialization round-trips it.
- **A new gizmo mode**: extend `GizmoMode`, add the maths to `Gizmo.hpp`
  with tests, draw its handles in the viewport, and route drags through
  `beginGizmoDrag`/`applyGizmoDrag`/`endGizmoDrag`.

## Honest limitations

No native file dialogs (paths are text fields), no multi-viewport OS
windows, no model placement until M6, no shadow controls until M5, asset
"materials" are browsed but there is no material file format yet, and the
profiler's GPU time covers the recorded frame work, not presentation.
