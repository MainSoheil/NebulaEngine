# ADR 0005: Dear ImGui editor, vendored, behind NEBULA_BUILD_EDITOR

## Decision
The visual editor (M4) uses Dear ImGui v1.91.8 (docking branch) with the
official SDL3 and Vulkan backends. The minimal source set is vendored under
`third_party/imgui/` (MIT licence, see `third_party/imgui/README-nebula.md`),
built as a `nebula_imgui` static library only when `NEBULA_BUILD_EDITOR=ON`
(the default for a top-level build). The editor is a dedicated executable,
`nebula_editor` (`editor/`); the sandbox does not link ImGui and keeps
working with the editor off.

## Why vendored, not FetchContent
- The Windows/MinGW build Soheil verified must keep working offline and
  reproducibly after deleting `build/`; a configure-time download breaks
  both properties and adds a network failure mode to every fresh clone.
- Same reasoning as stb_image (ADR 0004): small, stable, permissively
  licensed single-purpose libraries are vendored with their licence and an
  update procedure; large frameworks are not.
- The docking branch is used because dockable panels are the editor layout;
  it is the branch upstream recommends for editor-style tools.

## Boundaries (unchanged rules, applied to ImGui)
- Public engine headers include no ImGui, SDL or Vulkan types. The contract
  is `nebula/editor/EditorUi.hpp` (pimpl): the editor app builds panels with
  `<imgui.h>` between `beginFrame()` and `render()`, and never touches a
  Vulkan resource.
- The backends and the offscreen viewport target live in
  `engine/src/editor/ImGuiLayer.cpp` + the Vulkan renderer. The scene is
  rendered to an offscreen image (same format as the swapchain, so the
  existing pipelines are reused), barriered to shader-read, and sampled by
  ImGui as a texture; the UI pass renders to the swapchain in the same
  command buffer. One submission, no extra queue, no per-frame `waitIdle`
  (resize recreates the target with a single wait, like the swapchain).
- Panels mutate the scene only through `nebula::Editor` (ADR 0002), which
  is also where undo/redo and gizmo maths live and are unit-tested.
- `VK_NO_PROTOTYPES` still holds: the Vulkan backend is compiled with
  `IMGUI_IMPL_VULKAN_NO_PROTOTYPES` and given function pointers loaded
  through SDL's `vkGetInstanceProcAddr`. Nothing links the Vulkan loader.
- Dynamic rendering: the backend is initialised with
  `UseDynamicRendering`; `VK_KHR_dynamic_rendering` is enabled on the
  device when the GPU offers it (the backend calls the KHR entry points).

## Consequences
- `NEBULA_BUILD_EDITOR=OFF` removes ImGui and the editor executable
  entirely; engine, sandbox, examples and tests are unaffected.
- GPU frame time in the profiler comes from Vulkan timestamp queries and
  is reported as unavailable when the queue family cannot timestamp —
  never estimated.
- Multi-viewport (panels as separate OS windows) is not enabled; docking
  inside the main window only, until there is a reason to pay for it.
