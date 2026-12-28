# Nebula Engine

A personal 3D graphics and physics simulation engine in C++20, built to learn
Vulkan and to run experiments. **Current state: version 0.10** — a scene-based
renderer with procedural geometry, PBR materials with full texture maps
(base colour, normal, roughness, metallic, AO, emissive; file loading via
vendored stb_image plus procedural generators), directional/point/spot
lighting with directional + spot + point (cube) shadow mapping
(PCF, configurable quality; caps 1 directional / 4 spot / 2 point
shadow-casting lights, ADR 0011), MSAA on the HDR target (default
4x, GPU-clamped) and bloom,
an analytic sky with spherical-harmonics environment lighting, an HDR
(RGBA16F) pipeline with ACES/Reinhard tone mapping and exposure, fog,
transparency, frustum culling, a Dear ImGui visual editor
(offscreen viewport, hierarchy, inspector, asset browser, console,
profiler, visual gizmos, undo/redo) on top of a tested editor core with
picking and real edit/play scene isolation, text scene files, render
statistics with GPU timestamp timing, glTF/GLB model importing
(vendored cgltf, ADR 0007; hierarchy, packed-ORM unpacking, alpha
modes, double-sided materials), a double-precision physics foundation
(M7: leapfrog/Euler integrators, uniform + N-body gravity with disclosed
softening, contacts with restitution/friction/sleeping, rigid-body
rotation, energy/momentum diagnostics) with simulation depth (M8:
distance/ball-socket/hinge/prismatic/spring joints with limits and
breakable thresholds, box-box clipping manifolds, capsule shape, swept
CCD, XPBD cloth with wind/pins and pressure soft bodies rendered as
dynamic meshes, joint/cloth/soft editor authoring + profiler
diagnostics), GPU compute (M9: compute-shader particle systems —
120,000-particle fountain/galaxy/fireworks demos, budget respawn,
attractor/repulsor forces, plane/sphere collision, instanced
billboards into the HDR target; instanced rendering — 4,096 crates in
one draw call from a storage buffer; streaming ring-buffer uploads
replacing synchronous staging for dynamic meshes and instance data;
and a stretch GPU N-body galaxy, all-pairs shared-memory-tiled compute,
float32 and visual — deliberately separate from the verified
double-precision physics; ADR 0010), Khronos validation-layer
verification with synchronization checks (three bugs found and fixed;
`--validation`/`NEBULA_VALIDATION`, exit code 2 on validation errors;
docs/VALIDATION.md), `--help` on both apps, and screenshots.

Stack: C++20, SDL3, Vulkan 1.3 (Vulkan-Hpp RAII, dynamic rendering), GLM,
CMake, GLSL compiled to SPIR-V at build time. Windows/MinGW is the primary
environment; Linux builds with the same CMake project.

## Quick start (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File tools\check-env.ps1   # verify the setup
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
.\build\debug\bin\nebula_editor.exe    # visual editor (M4)
.\build\debug\bin\nebula_sandbox.exe   # keyboard/mouse demo front-end
```

The editor is optional: `-DNEBULA_BUILD_EDITOR=OFF` builds engine, sandbox,
examples and tests without Dear ImGui.

Linux: `cmake --preset linux-debug && cmake --build --preset linux-debug`
then `ctest --preset linux-debug` and `./build/linux-debug/bin/nebula_sandbox`
(SDL3, Vulkan headers + Vulkan-Hpp, GLM and glslc from your distro or
`-DCMAKE_PREFIX_PATH=<prefix>`; note Ubuntu 24.04 has no `libsdl3-dev`,
so SDL3 may need a source build into a prefix — the CI workflow in
`.github/workflows/linux.yml` shows the pinned-tarball recipe).

Prerequisites and troubleshooting: [docs/tutorial/02-setup.md](docs/tutorial/02-setup.md).

## Editor

`nebula_editor` opens `examples/demo.nebula` by default (`--scene` to choose
another). Dockable panels: viewport (click select, drag gizmo handles,
`1/2/3` translate/rotate/scale, Right Mouse look, `WASD`+`Q/E` move, `F`
focus), hierarchy (drag to reparent), inspector (transform/mesh/material/
light/physics/joints/cloth/soft body/particles/instancing/N-body), asset browser, console, profiler
(incl. physics energy/momentum, joint constraint error and cloth/soft
diagnostics during Play). Toolbar: save/load, Play/Pause/
Step/Stop with snapshot isolation, local/world gizmo axes, snapping,
grid/wireframe, undo/redo (`Ctrl+Z`/`Ctrl+Y`). No native file dialogs
yet: scene/model/texture paths are text fields in the toolbar and
Assets panel. Details:
[docs/tutorial/14-visual-editor.md](docs/tutorial/14-visual-editor.md).

## Sandbox controls

- **Camera:** WASD + Q/E, hold Right Mouse to look, wheel dolly, Shift fast
- **Editor:** Left click select, Left-drag manipulate, `1/2/3` translate/
  rotate/scale, `X/Y/Z` axis constraint, `F` focus, `C`/`V` create cube/sphere,
  `Ctrl+D` duplicate, `Delete` remove
- **View:** `Tab` play/stop (runtime snapshot), `P` pause/resume, `G` grid,
  `F1` wireframe, `F2` screenshot,
  `H` hierarchy + stats
- **Post:** `4` cycle tone mapping (ACES/Reinhard/None),
  `Shift+Left/Right` exposure
- **Simulation:** `Space` pause, `N` step, `Up/Down` speed, `R` reset, `Esc` quit

CLI: `--help` lists every flag. `--frames N` smoke run (exit 0 = no validation errors),
`--validation|--no-validation` (or `NEBULA_VALIDATION=1|0`; see
[docs/VALIDATION.md](docs/VALIDATION.md)), `--play-cycles N` play/stop
stress,
`--screenshot out.ppm`, `--scene file.nebula`, `--exposure X`,
`--tonemap aces|reinhard|none`, `--model file.gltf|file.glb` (import
into the demo scene; try `assets/models/nebula-sample.gltf`),
`--physics-demo orbit|figure-eight|fountain|pile|chain|cloth|soft|stack`
with `--play` to simulate immediately,
`--particles-demo fountain|galaxy|fireworks [--particles-count N]`
(default capacity 120,000), `--instancing-demo` (4,096 crates, one
instanced draw), `--nbody-demo [--particles-count N]` (GPU N-body,
default 16,384 bodies), `--shadow-demo` (spot + point shadows),
`--post-demo` (MSAA + bloom), `--no-shadows`, `--msaa 1|2|4|8`,
`--bloom on|off`. Scene files:
`assets/scenes/particles-fountain.nebula`,
`assets/scenes/instancing-field.nebula`. Compute, particles,
instancing and streaming: [docs/tutorial/19-compute-particles.md](docs/tutorial/19-compute-particles.md).
Physics:
[docs/tutorial/17-physics.md](docs/tutorial/17-physics.md) and
[docs/tutorial/18-constraints-cloth-soft.md](docs/tutorial/18-constraints-cloth-soft.md).
Scene files: `assets/scenes/physics-{orbit,pile,chain,cloth,soft}.nebula`.
In the editor, models in the Assets panel can be placed into the scene
(undoable); see [docs/tutorial/16-model-importing.md](docs/tutorial/16-model-importing.md).

## Layout

```
engine/include/nebula/   public API (no SDL or Vulkan headers)
engine/src/              core, platform/sdl, renderer/vulkan, scene, editor, assets, physics
sandbox/                 demo scene + keyboard/mouse editor front-end
editor/                  Dear ImGui visual editor (nebula_editor)
examples/minimal/        copy-me starter project
examples/physics-orbit/  headless physics experiment (no window/GPU)
assets/shaders/          GLSL sources
assets/models/           sample glTF model (generated, see tools/)
tests/                   GPU-free unit tests
docs/tutorial/           20-part tutorial & developer guide
third_party/stb/         vendored stb_image (public domain)
third_party/imgui/       vendored Dear ImGui 1.91.8 docking (MIT)
third_party/cgltf/       vendored cgltf 1.15 (MIT)
```

## Documentation

Start with the [tutorial](docs/tutorial/README.md). Architecture:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Roadmap:
[docs/ROADMAP.md](docs/ROADMAP.md). Decisions: `docs/decisions/`.

## Goals

Rigid bodies, particles, gravity and orbits, collisions, cloth, fluids and
soft bodies, with lighting, shadows, materials and GPU compute — built
incrementally on a coherent foundation, one verified milestone at a time.
