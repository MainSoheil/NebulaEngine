# 20. Validation & debugging

Nebula was built milestone by milestone on a Linux box with no Vulkan
validation layer installed, so for M3–M9 the synchronization and
descriptor-lifetime reasoning lived in comments. The M10 polish
milestone finally ran the real Khronos validation layer — with
synchronization checks — over every demo. This part is the practical
guide: how to turn validation on (especially on Windows, where your
real GPU is), how to read what it says, what it found the first time,
and the checklist of hazards specific to this codebase. The raw
record, including the Linux recipe for obtaining the layer without the
SDK tarball, is in [docs/VALIDATION.md](../VALIDATION.md).

## Why validation, in one paragraph

Vulkan deliberately checks almost nothing at runtime: wrong barriers,
unbound descriptor sets, missing features and use-after-free are
undefined behaviour that one driver tolerates and another turns into
a crash or silent corruption. The validation layer
(`VK_LAYER_KHRONOS_validation`) is a debug-only layer between the app
and the driver that checks the API contract and reports violations
with a rule name (a "VUID") and a message. It is slow and you never
ship it, but during development it is the closest thing Vulkan has to
a type checker. "It renders fine on my GPU" without validation proves
very little; "0 errors, 0 warnings with synchronization checks on" is
evidence.

## Turning it on

Validation is **on by default in Debug builds, off in Release**. Both
apps accept an override, highest precedence first:

1. `--validation` / `--no-validation` on the command line
2. `NEBULA_VALIDATION=1|0|true|false|on|off|yes|no` in the environment
3. the build default

On Windows the Vulkan SDK installer already puts the layer where the
loader finds it, so a Debug build is enough — but check the log. A run
with validation actually active prints, near startup:

```
[info ] Validation layer enabled, synchronization checks on
```

and at shutdown:

```
[info ] Validation summary: 0 error(s), 0 warning(s)
```

If you requested validation but the layer is not installed, the engine
logs a warning and continues without it — so a clean summary means
nothing unless you saw the "enabled" line first. Both apps exit with
code **2** if any validation error was reported (0 = clean, 1 =
ordinary fatal error), which makes smoke runs scriptable:

```powershell
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
.\build\debug\bin\nebula_sandbox.exe --validation --frames 300
.\build\debug\bin\nebula_sandbox.exe --validation --shadow-demo --frames 300
.\build\debug\bin\nebula_sandbox.exe --validation --post-demo --frames 300
.\build\debug\bin\nebula_sandbox.exe --validation --particles-demo fountain --frames 300
.\build\debug\bin\nebula_editor.exe  --validation --frames 300
echo $LASTEXITCODE   # 0 clean, 2 validation errors
```

A Release build can be validated without rebuilding
(`nebula_sandbox --validation --frames 300`); that is often the
fastest way to check a rendering change on the real GPU, because
validation on top of a Debug build plus lavapipe-style software
rendering is slow. On real hardware it is merely slow-ish.

Two extra knobs worth knowing:

- `--play-cycles N` (sandbox) toggles play/stop every 30 frames for
  N cycles — snapshot, build physics/particles, discard, repeat. That
  lifetime churn is the most likely place for use-after-free or leaks,
  so combine it with a physics or particles demo under validation:
  `--physics-demo cloth --play-cycles 10 --frames 600`.
- Synchronization validation (`validate_sync`, enabled automatically
  via `VK_EXT_layer_settings` when the installed layer offers it) is
  the part that checks barriers and layout transitions for hazards —
  read-after-write, write-after-read, write-after-write on the same
  memory without a barrier between. The "synchronization checks on"
  half of the startup line tells you it engaged.

## Reading a validation message

A message looks like (abridged):

```
[error] Validation: vkCmdDraw(): ... uses set 0 but that set is not bound ...
        The Vulkan spec states: ... (VUID-vkCmdDraw-None-08600)
```

Read it in this order:

1. **The API call and the object.** Which command, which pipeline /
   descriptor set / image. Nebula logs object names where it sets
   them, so names in messages map back to renderer code.
2. **The VUID.** Search the codebase and the Vulkan spec for it; the
   spec sentence after "The Vulkan spec states:" is the actual rule.
3. **Is it ours?** In M10's first run every error was Nebula code,
   none was driver noise. Treat a message as a bug until you can
   explain, with the spec open, why it is not. Known-benign messages
   (there are currently none) belong in docs/VALIDATION.md with the
   reasoning, not in a mental ignore-list.
4. **Reproduce small.** `--frames 60` with the smallest demo that
   triggers it beats a full editor session. The layer caps repeated
   reports per rule, so counts in the summary are "at least", not
   exact.

Warnings deserve the same reading as errors; they are often the same
bug one step earlier (best-practices and performance warnings can be
judged case by case, correctness warnings cannot).

## Case studies: the three bugs the first run found

The first validated run (12 headless demos, lavapipe, synchronization
checks on) reported **76 errors, 0 warnings**, every run exiting 2.
Three distinct bugs, all instructive:

### 1. A shader feature that was never enabled

```
OpExecutionMode LocalSizeId ... maintenance4 feature was not enabled
```

`particles.comp` sizes its workgroup with a specialization constant
(`LocalSizeId`), which requires the Vulkan 1.3 `maintenance4`
feature. The code queried compute limits but never queried or enabled
that feature. Lavapipe happened to accept the shader anyway. Fix:
query `maintenance4`, enable it when offered, and disable GPU
particles gracefully (with a log line) when absent — the same
"queried, never assumed" rule as every other optional feature.
Lesson: *using* a capability in a shader is a feature dependency just
like using it in C++; the shader compiler will not warn you.

### 2. A descriptor pool that could not free

```
vkFreeDescriptorSets ... missing FREE_DESCRIPTOR_SET_BIT
```

Per-frame descriptor sets are RAII objects freed at shutdown, but
their pool was created without `eFreeDescriptorSet`. Nothing bad
happened in practice — the pool was destroyed right after — but the
contract was violated. Fix: one flag on pool creation. Lesson: RAII
wrappers make lifetime *correct*, not automatically *legal*; the pool
flags are part of the contract.

### 3. Incompatible pipeline layouts disturbing descriptor bindings

```
vkCmdDraw ... uses set 0 but that set is not bound
```

The subtle one. The particle pipeline layout's push-constant range
differs from the mesh pipeline layout's, so the two layouts are
**incompatible for set 0** even though set 0's layout is identical.
Binding the particle pipeline therefore disturbed the mesh pass's
set-0 binding, and the next mesh draw ran with set 0 unbound.
Lavapipe rendered anyway; a stricter driver might not have. Fix:
rebind sets 0+1 in `drawParticles`/`drawNBody`. Lesson: pipeline
layout compatibility is all-or-nothing per set index and depends on
push-constant ranges too — when you bind a pipeline with a different
layout, assume your descriptor bindings are gone and rebind.

Just as important is what validation did **not** find: synchronization
validation reported no hazards across textures/descriptors, the
shadow pass, HDR/tonemap, the editor offscreen viewport + ImGui, the
streaming ring, or compute particles/instancing/N-body. The barrier
reasoning written during M3–M9 held up. That is lavapipe (software
Vulkan) evidence, not real-GPU evidence — which is why the Windows
run above still matters: different driver, different feature set,
different timing.

## Nebula hazards checklist

Before trusting a rendering change, walk this list. Each item is a
place this codebase has either bitten or deliberately taken a risk:

- **Barriers and layouts.** Every image that changes role (shadow
  map, HDR target, MSAA targets, bloom ping-pong, editor viewport,
  particle SSBO) needs its transition in the same command buffer,
  before first use in the new role. Synchronization validation is
  the net; keep it on.
- **Pipeline layout changes.** Binding a pipeline whose layout differs
  (push-constant range included) invalidates descriptor bindings at
  and after the first differing set. Rebind after switching between
  mesh / particle / N-body / post pipelines (case study 3).
- **Descriptor lifetimes.** Per-frame sets, per-material set-1 cache,
  instance/particle SSBOs: nothing may be freed or rewritten while a
  submitted frame still reads it. The frame-slot ring and deferred
  retirement exist for this; new dynamic data goes through them, not
  around them.
- **Feature queries.** Anything beyond core Vulkan 1.3 — dynamic
  rendering, `maintenance4`, MSAA sample counts, format sample
  counts, compute limits — is queried and clamped, with a logged
  fallback. The SDK version is not the GPU's version.
- **Push constants are full.** 128 bytes exactly (`{model,
  shadowViewProjection}`). New per-object data needs a UBO, not a
  bigger push block; the static_asserts will stop you, believe them.
- **Shadow slot caps.** At most 1 directional + 4 spot + 2 point
  shadow-casting lights; first in scene order win, the rest are lit
  but unshadowed with a one-time warning (ADR 0011). A missing shadow
  is usually the cap, not a bug.
- **Cube shadow orientation.** Point-light cube faces render with a
  positive-height viewport and clockwise-front-face pipelines, unlike
  every other pass; receiver depth is planar (major-axis), not
  radial. Both are documented in ADR 0011 — do not "simplify" them.
- **MSAA resolve order.** The multisampled HDR target resolves into
  the HDR target before bloom and tone mapping; changing the sample
  count rebuilds pipelines after `waitIdle` (a hitch, like a resize).
- **Play/stop churn.** Snapshot isolation means Play builds a whole
  runtime scene (physics, cloth/soft dynamic meshes, particles) and
  Stop discards it. `--play-cycles` under validation is the test.
- **Editor viewport.** The scene renders to an offscreen image, then
  ImGui samples it in the swapchain pass — one command buffer, one
  submission. Resize recreates with a single `waitIdle`; minimized
  frames are skipped, not rendered at 0x0.

## A debugging workflow that works here

1. Reproduce with the smallest demo and `--frames N`.
2. Read the first validation message only; fix it; re-run. Later
   messages are often fallout.
3. If there is no validation message but the picture is wrong, use
   the A/B flags: `--no-shadows`, `--msaa 1`, `--bloom off`,
   `--tonemap none`, `--exposure X`, plus `--screenshot out.ppm`
   (and `--screenshot-after N` for simulations). One variable at a
   time.
4. Check the profiler/stats (H in the sandbox, Profiler panel in the
   editor): draw counts, shadow lights actually rendered, MSAA
   samples actually used, GPU ms split. "Actually used" numbers exist
   precisely because requested ≠ granted on real hardware.
5. For physics, the diagnostics are the validation layer: energy /
   momentum drift, joint constraint error, cloth stretch. A solver
   change that moves those numbers needs an explanation.

## What is still unverified

Honesty section, as usual: M10 validation evidence is lavapipe on
Linux. The Windows/MinGW build and the real-GPU validation run are
yours to do with the commands above; until then, treat any message
your driver reports as a bug report against Nebula, and send it back
with the demo name and `--frames` count that reproduces it.
