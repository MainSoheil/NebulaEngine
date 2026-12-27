# Roadmap

## Done
**M1 – Foundation.** Reproducible MinGW build, application loop, fixed timestep, SDL3
window and input, Vulkan 1.3 device and swapchain, resize, synchronization, validation,
clear screen, tests.

## Next
**M2 – Triangle.** `glslc` compilation in CMake, shader modules, graphics pipeline.

## Later
- **M3 – Cube and camera.** Vertex/index buffers, depth buffer, push constants, fly camera.
- **M4 – Scene.** Entities with transform and mesh handle, several objects, scene switching.
- **M5 – Debug UI.** Dear ImGui (SDL3 + Vulkan backends, dynamic rendering): frame time,
  camera, simulation controls, GPU info.
- **M6 – Physics base.** Vulkan-free module: particles, gravity, orbits, previous/current
  state interpolation, tests.
- **M7 – Lighting and materials.** VMA, descriptors, textures, directional light, shadows.
- **M8 – Collisions and rigid bodies.**
- **M9 – Compute.** GPU particles.
- **M10+** Cloth, soft bodies, fluids, post-processing.
