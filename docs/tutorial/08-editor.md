# 8. Using the Editor

The editor is split in two: `nebula::Editor` (logic: selection, hierarchy
operations, picking, gizmo maths, runtime state — unit-tested, no rendering)
and front-ends that drive it. Today the sandbox is the front-end
(keyboard/mouse); Dear ImGui panels are the next milestone and will call the
exact same API (see `docs/decisions/0002-editor.md`).

## Sandbox controls

- **Camera:** WASD + Q/E move, hold Right Mouse to look, wheel dolly, Shift fast.
- **Select:** Left click (ray picking against bounding spheres).
- **Manipulate:** Left-drag moves/rotates/scales the selection; `1/2/3`
  switch gizmo mode, `X/Y/Z` constrain to an axis (press again to free),
  arrow Left/Right nudge, `F` focuses the camera.
- **Create/edit:** `C` cube, `V` sphere, `Ctrl+D` duplicate, `Delete` removes.
- **View:** `Tab` edit/play mode (grid/axes/selection hidden in play),
  `G` grid, `F1` wireframe, `F2` screenshot (PPM), `H` hierarchy + stats dump.
- **Simulation:** `Space` pause, `N` single-step, `Up/Down` speed, `R` reset,
  `Esc` quit. The title bar shows FPS, frame ms, draw calls and triangles.

Edit vs play state is separated by `Editor::runtime`; editor-only entities
(grid, axes) never render in play mode, and runtime animation does not write
back into the authored scene except through the entities it owns.
