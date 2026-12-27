# Nebula Engine

A small 3D graphics and physics simulation engine in C++20, built to learn Vulkan and
to run experiments. **Current state: milestone 1** — an application shell that opens a
window and clears it with Vulkan. It does not draw geometry yet.

Stack: C++20, SDL3, Vulkan 1.3 (Vulkan-Hpp RAII), GLM, CMake, MinGW-w64.

## Prerequisites (Windows 64-bit)

| What | Where the presets expect it |
|---|---|
| GCC (MSYS2 MinGW64) and `mingw32-make` | `C:/msys64/mingw64/bin` |
| CMake 3.25+ | on `PATH` |
| SDL3 3.2+, **MinGW** package | `C:/libs/SDL3` |
| LunarG Vulkan SDK 1.3+, with the GLM component | found through `VULKAN_SDK` |
| GPU driver with Vulkan 1.3 | |

**SDL3:** download `SDL3-devel-<version>-mingw.tar.gz` (not `-VC`) from the SDL releases
page and copy the *contents* of `x86_64-w64-mingw32` into `C:/libs/SDL3`, so that
`C:/libs/SDL3/lib/libSDL3.dll.a` exists.

**Vulkan:** no `vulkan-1.lib` or `libvulkan-1.dll.a` is linked. SDL loads `vulkan-1.dll`
at run time. The SDK is needed for headers, GLM and the validation layer.

Different paths? Do not edit `CMakePresets.json`; override them in a
`CMakeUserPresets.json` (ignored by git).

## Build and run (PowerShell, from the project root)

```powershell
powershell -ExecutionPolicy Bypass -File tools\check-env.ps1   # verify the setup

cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
.\build\debug\bin\nebula_sandbox.exe
```

Use `release` in place of `debug` for an optimized build without validation.
`nebula_sandbox.exe --frames 300` runs 300 frames and exits; exit code 0 means no
validation errors, 2 means there were some, 1 means a fatal error.

Controls: **Space** pause, **N** single step, **Up/Down** simulation speed,
**R** reset, **Esc** quit.

## Layout

```
engine/include/nebula/   public API (no SDL or Vulkan headers)
engine/src/core/         application loop, fixed timestep, logging
engine/src/platform/sdl/ window, input, SDL-to-Vulkan bridge
engine/src/renderer/vulkan/
sandbox/                 your experiments
tests/                   tests that need no window or GPU
docs/                    architecture, roadmap, decisions
```

## Troubleshooting

- **The compiler fails with no message:** `C:/msys64/mingw64/bin` is not on `PATH`.
  The presets add it; a hand-written `cmake` command does not.
- **"Validation requested but ... not installed":** reinstall the Vulkan SDK.
- **"No suitable GPU":** the log says why each GPU was rejected. Update the driver.
- **Changed compiler or SDL path:** delete `build/` and configure again.

## Goals

Rigid bodies, particles, gravity and orbits, collisions, cloth, fluids and soft bodies,
with lighting, shadows, materials and GPU compute. See [docs/ROADMAP.md](docs/ROADMAP.md).
