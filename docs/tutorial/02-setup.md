# 2. Installation & Setup

## Windows (primary, MinGW-w64)

| What | Where the presets expect it |
|---|---|
| GCC (MSYS2 MinGW64) + `mingw32-make` | `C:/msys64/mingw64/bin` |
| CMake 3.25+ | on `PATH` |
| SDL3 3.2+, **MinGW** package | `C:/libs/SDL3` |
| Vulkan SDK 1.3+ with GLM component | found through `VULKAN_SDK` |
| GPU with Vulkan 1.3 | |

SDL3: download `SDL3-devel-<version>-mingw.tar.gz` (not `-VC`) and copy the
*contents* of `x86_64-w64-mingw32` into `C:/libs/SDL3`, so
`C:/libs/SDL3/lib/libSDL3.dll.a` exists. The Vulkan loader is never linked —
SDL loads `vulkan-1.dll` at runtime — so there is no MSVC/MinGW import-library
problem. The SDK provides headers, GLM, `glslc` and the validation layer.

```powershell
powershell -ExecutionPolicy Bypass -File tools\check-env.ps1
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
.\build\debug\bin\nebula_sandbox.exe
```

Different install paths? Put overrides in `CMakeUserPresets.json` (git-ignored)
instead of editing `CMakePresets.json`.

## Linux

Install SDL3 (3.2+), Vulkan headers + loader dev package (`libvulkan-dev`),
GLM and `glslc` (shaderc/glslang-tools)
from your distribution, or point `CMAKE_PREFIX_PATH` at a local prefix:

```bash
cmake --preset linux-debug            # add -DCMAKE_PREFIX_PATH=/path/to/prefix if needed
cmake --build --preset linux-debug --parallel
ctest --preset linux-debug
./build/linux-debug/bin/nebula_sandbox
```

## Troubleshooting

- **Compiler fails silently (Windows):** `C:/msys64/mingw64/bin` not on PATH;
  the presets add it, hand-written cmake commands do not.
- **`glslc not found`:** install the Vulkan SDK (Windows) or shaderc (Linux).
- **Validation layer missing:** reinstall the Vulkan SDK; the engine warns and
  continues without it.
- **No suitable GPU:** the startup log says why each GPU was rejected.
- **Changed compiler/SDL path:** delete `build/` and configure again.
