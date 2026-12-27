# 1. Introduction

Nebula is a personal C++20 3D engine for learning graphics programming and
running simulations: rigid bodies, particles, orbits, procedural geometry and
rendering experiments. It is deliberately not a game-engine clone; the same
foundation serves a physics playground, a maths visualisation or a small game.

## Stack

- **SDL3** — window, input, and loading the Vulkan loader.
- **Vulkan 1.3** via Vulkan-Hpp RAII — explicit GPU control, dynamic rendering,
  synchronization2. No abstraction hides Vulkan; you are meant to learn it.
- **GLM** — vectors, matrices, quaternions.
- **CMake** — Windows/MinGW and Linux, Debug/Release presets.
- **GLSL** shaders compiled to SPIR-V by `glslc` at build time and embedded.

## How a frame flows

```
Input (SDL) -> fixed-step simulation (120 Hz) -> per-frame update
            -> Scene::buildFrame() produces FrameData (draw items + lights)
            -> Renderer uploads new meshes, culls, records Vulkan commands
            -> submit + present (2 frames in flight)
```

The key contract is `FrameData`: plain GLM-based data with no Vulkan or SDL
types. Scene/physics code produces it; the renderer consumes it. Neither side
depends on the other, so physics can run headless and the renderer can be
replaced without touching gameplay code.

## What exists today (0.2)

Window/input, Vulkan device/swapchain with validation, depth buffering,
procedural primitives (plane/cube/sphere/cylinder/cone/grid/axes), custom
meshes, PBR materials, directional/point/spot lights (max 8), fog,
transparency, frustum culling, wireframe debug view, scene hierarchy with
parent-child transforms, text scene files, an editor core (selection, picking,
gizmos, hierarchy operations) driven by keyboard/mouse in the sandbox,
render statistics, logging with an in-memory console history, and screenshots.

Not yet: textures, shadows, model importing (glTF), ImGui panels, physics,
audio, post-processing. See the roadmap for the order they arrive in.
