# Dear ImGui (vendored)

- **Version:** 1.91.8, **docking branch** (release tag `v1.91.8-docking`).
  The docking branch is required for `ImGuiConfigFlags_DockingEnable` and
  dockable editor panels; the main branch does not have them.
- **Licence:** MIT, see `LICENSE.txt` in this directory. The vendored files
  are unmodified upstream sources; do not edit them locally — local changes
  would be lost on the next update and make diffs against upstream unreadable.

## Which files, and why

Only the core library plus the two backends Nebula uses are vendored, so the
repository does not carry examples, other platform/renderer backends, or
misc helpers we never compile:

| File | Why |
|---|---|
| `imgui.h`, `imgui.cpp` | Core API and implementation |
| `imgui_internal.h` | Required by the backends and core sources |
| `imconfig.h` | Compile-time configuration (upstream defaults) |
| `imgui_draw.cpp` | Draw lists, font atlas rendering |
| `imgui_tables.cpp` | Table widget (profiler / inspector grids) |
| `imgui_widgets.cpp` | Widgets |
| `imstb_rectpack.h`, `imstb_textedit.h`, `imstb_truetype.h` | Single-header dependencies of the core (atlas packing, text editing, font rasterising) |
| `backends/imgui_impl_sdl3.h/.cpp` | Platform backend: SDL3 window/input |
| `backends/imgui_impl_vulkan.h/.cpp` | Renderer backend: Vulkan, dynamic rendering |
| `LICENSE.txt` | MIT licence text |

Not vendored on purpose: `imgui_demo.cpp` (demo window; add it back
temporarily if ever needed for reference), all other `backends/*`, `misc/`,
`examples/`, and `docs/`.

The build (root `CMakeLists.txt`, target `nebula_imgui`) compiles these as a
static library only when `NEBULA_BUILD_EDITOR` is on, with warnings disabled
and the include directories marked `SYSTEM`. It defines
`IMGUI_IMPL_VULKAN_NO_PROTOTYPES` so the Vulkan backend loads function
pointers through SDL's loader (`ImGui_ImplVulkan_LoadFunctions`) instead of
linking the Vulkan loader — the same rule the rest of Nebula follows.

## Updating

1. Download the new docking-branch release tarball from
   <https://github.com/ocornut/imgui/releases> (tags look like
   `vX.Y.Z-docking`).
2. Replace exactly the files listed above with the new versions, keeping the
   `backends/` subdirectory layout. Check whether upstream added or renamed
   a core file (compare against the table; `imgui_tables.cpp` was such an
   addition in 1.80).
3. Update the version at the top of this file.
4. Rebuild with `NEBULA_BUILD_EDITOR=ON` and run the editor smoke test.
   Pay attention to backend `InitInfo` changes in
   `backends/imgui_impl_vulkan.h` — `engine/src/editor/ImGuiLayer.cpp` is
   the only Nebula file that fills that struct in.
