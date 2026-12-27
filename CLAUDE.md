# Nebula: instructions for development sessions

C++20, SDL3, Vulkan 1.3 via Vulkan-Hpp RAII, GLM, CMake, MinGW-w64 GCC on Windows.
The owner is learning Vulkan: explain ownership and synchronization, prefer readable code.

## Build
`cmake --preset debug && cmake --build --preset debug && ctest --preset debug`
Smoke test: `build/debug/bin/nebula_sandbox.exe --frames 300` must exit 0.

## Rules
- Vulkan only in `engine/src/renderer/vulkan`; SDL only in `engine/src/platform/sdl`.
  `VulkanBridge` is the sole file knowing both. Public headers include neither.
- Physics and scene code never depend on Vulkan or SDL.
- Never link the Vulkan loader. No direct `vk*()` calls (`VK_NO_PROTOTYPES`).
- Use `vk::raii` for ownership and designated initializers for Vulkan structs.
- No `waitIdle` in the per-frame path. Fix every validation message.
- Errors: throw on failure; never swallow a Vulkan error silently.
- Naming: `PascalCase` types, `camelCase` functions, trailing `_` for private members,
  `kName` constants. 4 spaces. Comments say why.
- One milestone at a time (docs/ROADMAP.md). Claim only what was built and run.
- Update README and docs/ARCHITECTURE.md with the code.
