# ADR 0003: Shaders compiled by CMake and embedded

## Decision
GLSL sources in `assets/shaders/` are compiled to SPIR-V by `glslc` during
the build and embedded into the engine as C++ byte arrays
(`cmake/NebulaShaders.cmake`, `cmake/EmbedBinary.cmake`).

## Why
- The executable works from any working directory; no runtime asset search.
- Shader compile errors fail the build, not the first frame.
- `glslc` already ships with the owner's Vulkan SDK; no new dependency.
- Identical behaviour on Windows/MinGW and Linux.

## Consequences
Shader edits require a rebuild (fast; only the renderer relinks). Runtime
shader hot-reloading, if wanted later, can watch the same source files and
rebuild pipelines — the embedded copy remains the fallback.
