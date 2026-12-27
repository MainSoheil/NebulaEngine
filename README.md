# Nebula Engine

A personal 3D graphics and physics simulation engine in C++20, built to learn
Vulkan and to run experiments. **Current state: version 0.3** — a scene-based
renderer with procedural geometry, PBR materials with full texture maps
(base colour, normal, roughness, metallic, AO, emissive; file loading via
vendored stb_image plus procedural generators), directional/point/spot
lighting, fog, transparency, frustum culling, an editor core with picking,
gizmos and real edit/play scene isolation (keyboard/mouse front-end in the
sandbox), text scene files, render statistics and screenshots, on top of
the milestone-1 Vulkan foundation.

Stack: C++20, SDL3, Vulkan 1.3 (Vulkan-Hpp RAII, dynamic rendering), GLM,
CMake, GLSL compiled to SPIR-V at build time. Windows/MinGW is the primary
environment; Linux builds with the same CMake project.

## Quick start (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File tools\check-env.ps1   # verify the setup
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
.\build\debug\bin\nebula_sandbox.exe
```

Linux: `cmake --preset linux-debug && cmake --build --preset linux-debug`
(SDL3, Vulkan headers, GLM and glslc from your distro or `CMAKE_PREFIX_PATH`).

Prerequisites and troubleshooting: [docs/tutorial/02-setup.md](docs/tutorial/02-setup.md).

## Sandbox controls

- **Camera:** WASD + Q/E, hold Right Mouse to look, wheel dolly, Shift fast
- **Editor:** Left click select, Left-drag manipulate, `1/2/3` translate/
  rotate/scale, `X/Y/Z` axis constraint, `F` focus, `C`/`V` create cube/sphere,
  `Ctrl+D` duplicate, `Delete` remove
- **View:** `Tab` play/stop (runtime snapshot), `P` pause/resume, `G` grid,
  `F1` wireframe, `F2` screenshot,
  `H` hierarchy + stats
- **Simulation:** `Space` pause, `N` step, `Up/Down` speed, `R` reset, `Esc` quit

CLI: `--frames N` smoke run (exit 0 = no validation errors),
`--screenshot out.ppm`, `--scene file.nebula`.

## Layout

```
engine/include/nebula/   public API (no SDL or Vulkan headers)
engine/src/              core, platform/sdl, renderer/vulkan, scene, editor
sandbox/                 demo scene + editor front-end
examples/minimal/        copy-me starter project
assets/shaders/          GLSL sources
tests/                   GPU-free unit tests
docs/tutorial/           13-part tutorial & developer guide
third_party/stb/         vendored stb_image (public domain)
```

## Documentation

Start with the [tutorial](docs/tutorial/README.md). Architecture:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Roadmap:
[docs/ROADMAP.md](docs/ROADMAP.md). Decisions: `docs/decisions/`.

## Goals

Rigid bodies, particles, gravity and orbits, collisions, cloth, fluids and
soft bodies, with lighting, shadows, materials and GPU compute — built
incrementally on a coherent foundation, one verified milestone at a time.
