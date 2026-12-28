# Vulkan validation (M10)

Nebula was built milestone by milestone (M3–M9) on a Linux box with no
validation layer installed, so synchronization and descriptor-lifetime
reasoning lived in comments. M10's first job was to get the real
`VK_LAYER_KHRONOS_validation` running and fix everything it reported.
This page records how, what it found, and how to repeat it — on Linux
here, and on Windows with the Vulkan SDK.

## Turning validation on

Validation is on by default in Debug builds and off in Release.
Either app can override that, highest precedence first:

1. `--validation` / `--no-validation` on the command line
   (`nebula_sandbox`, `nebula_editor`)
2. `NEBULA_VALIDATION=1|0|true|false|on|off|yes|no` in the environment
3. the build default

So a Release build on a real GPU can be validated without rebuilding:
`nebula_sandbox --validation --frames 300`. When validation runs, the
engine also enables the layer's synchronization checks
(`validate_sync` via `VK_EXT_layer_settings`) when the installed layer
offers them, and both apps log a summary at shutdown and exit with
code 2 if any error was reported:

```
[info ] Validation layer enabled, synchronization checks on
...
[info ] Validation summary: 0 error(s), 0 warning(s)
```

If validation is requested but the layer is not installed, the engine
logs a warning and continues without it — check for the "enabled"
line before trusting a clean run.

## Getting the layer on Linux (no root, no SDK tarball)

The 300+ MB Vulkan SDK tarball works, but the layer alone is a ~7.5 MB
Ubuntu package. What was used here (2026-12-28):

```sh
# Ubuntu pool; 1.4.357.0-1 was the newest build there. The noble
# build (1.3.275.0-1) also downloads fine if the newest needs a
# newer glibc than your box has -- check with ldd after extracting.
curl -O http://azure.archive.ubuntu.com/ubuntu/pool/universe/v/vulkan-validationlayers/vulkan-validationlayers_1.4.357.0-1_amd64.deb
mkdir validation && dpkg-deb -x vulkan-validationlayers_1.4.357.0-1_amd64.deb validation

export VK_LAYER_PATH=$PWD/validation/usr/share/vulkan/explicit_layer.d
export LD_LIBRARY_PATH=$PWD/validation/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

`VK_LAYER_PATH` points the loader at the layer manifest; the
manifest's `library_path` is a bare filename, so the `.so` directory
must also be on `LD_LIBRARY_PATH`. On this dev box the layer lives in
`deps/validation/` next to the lavapipe ICD, and runs look like:

```sh
HF=~/workspace/goals/nebula-engine/hidden_files
export LD_LIBRARY_PATH=$HF/deps/prefix/lib:$HF/deps/apt-root/usr/lib/x86_64-linux-gnu:$HF/deps/validation/usr/lib/x86_64-linux-gnu
export VK_ICD_FILENAMES=$HF/deps/apt-root/usr/share/vulkan/icd.d/lvp_icd.json
export VK_LAYER_PATH=$HF/deps/validation/usr/share/vulkan/explicit_layer.d
xvfb-run -a -s "-screen 0 1600x900x24" $HF/build-linux/bin/nebula_sandbox --frames 60
```

On Windows the Vulkan SDK installer already puts the layer where the
loader finds it; a Debug build (or `--validation`) is enough.

## First run: what it found (before → after)

Twelve headless runs (lavapipe, synchronization checks on): default
demo, `examples/demo.nebula`, glTF sample model, physics
cloth/soft/chain with `--play`, particles fountain/galaxy (120k),
instancing, N-body (2048 bodies), editor, editor with the fountain
scene. Before fixes: **76 errors, 0 warnings**, every run exiting 2.
Three distinct bugs, all in Nebula code, none of them driver noise:

| # | Error | Cause | Fix |
|---|-------|-------|-----|
| 1 | `OpExecutionMode LocalSizeId … maintenance4 feature was not enabled` (1 per run) | `particles.comp` sizes its workgroup by specialization constant, which needs the Vulkan 1.3 `maintenance4` feature; it was never queried or enabled | Query + enable `maintenance4` when offered; disable GPU particles gracefully when absent |
| 2 | `vkFreeDescriptorSets … missing FREE_DESCRIPTOR_SET_BIT` (2 per run) | Per-frame descriptor sets are RAII-freed at shutdown, but their pool was created without the free flag | Add `eFreeDescriptorSet` to the frame descriptor pool |
| 3 | `vkCmdDraw … uses set 0 but that set is not bound` (every particle/N-body frame, capped at 10 reports per run) | `particlePipelineLayout`'s push-constant range differs from `pipelineLayout`'s, so the layouts are incompatible for set 0 and binding the particle pipeline disturbed the mesh pass's set-0 binding. Lavapipe rendered anyway; a stricter driver might not | Rebind sets 0+1 in `drawParticles`/`drawNBody` |

Notably, synchronization validation reported **no hazards** across
textures/descriptors, the shadow pass, HDR/tonemap, the editor
offscreen viewport + ImGui, the streaming ring, or compute
particles/instancing/N-body — the barrier reasoning written during
M3–M9 held up.

After the fixes the same twelve runs report **0 errors, 0 warnings**
and exit 0. That is lavapipe (software Vulkan 1.4.318) evidence, not
real-GPU evidence: run `--validation` on Windows hardware before
trusting a new rendering change, and treat any message there as a
bug until proven otherwise.

## Stress runs

`nebula_sandbox --play-cycles N` toggles play/stop every 30 frames
for N cycles (snapshot → physics/dynamic meshes/particles → discard),
which is the lifetime churn most likely to expose use-after-free or
leaks under validation. Combine with `--frames` large enough to cover
the cycles (60 frames per cycle) and a physics/particles demo.
