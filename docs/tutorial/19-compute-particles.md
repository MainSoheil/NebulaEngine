# 19. Compute, particles, instancing & streaming

M9 (version 0.9) is Nebula's first GPU compute work: particle systems
simulated entirely in a compute shader, instanced rendering for large
object counts, streaming uploads that remove the per-frame staging
stall from dynamic meshes, and — as a stretch — a GPU N-body galaxy.
Design rationale and measurements live in ADR 0010; this part is the
practical guide plus the synchronization reasoning, because compute is
where "it works on my machine" goes to die.

Try it first:

```powershell
.\build\debug\bin\nebula_sandbox.exe --particles-demo fountain
.\build\debug\bin\nebula_sandbox.exe --particles-demo galaxy
.\build\debug\bin\nebula_sandbox.exe --particles-demo fireworks
.\build\debug\bin\nebula_sandbox.exe --instancing-demo
.\build\debug\bin\nebula_sandbox.exe --nbody-demo
.\build\debug\bin\nebula_sandbox.exe --scene assets/scenes/particles-fountain.nebula
.\build\debug\bin\nebula_editor.exe  --scene assets/scenes/particles-fountain.nebula
```

`--particles-count N` sets particle capacity for the particle demos
(default 120,000 total) and body count for `--nbody-demo` (default
16,384). Press `H` in the sandbox for stats, including GPU compute
milliseconds; the same numbers are logged at frame 90 and every 600
frames, and shown in the editor profiler.

> **Timing caveat.** Every millisecond figure in this part and in
> ADR 0010 was measured on lavapipe (Mesa llvmpipe), a *software*
> Vulkan implementation, at 1280×800. Frame times include software
> rasterization and say nothing about a real GPU. Compute times are
> timestamp-measured around the dispatches and prove the paths run and
> scale as designed — they are not desktop-GPU numbers. Your Windows
> run is the first real-GPU data point; compare shapes, not absolutes.

## Capability is queried, never assumed

At startup `VulkanContext` reads and logs: whether the graphics queue
family has the compute bit, `maxComputeWorkGroupInvocations`,
`maxComputeWorkGroupCount[0]`, and `maxStorageBufferRange` (on
lavapipe: 1024 / 65535 / 128 MiB). Everything downstream adapts:

- The particle workgroup size is a specialization constant,
  `min(256, queried limit)` — the shader is compiled once and the
  driver specializes it per device.
- Capacities clamp to what the storage range and dispatch limits
  allow, with a log line when they do. Asking for 2,000,000 particles
  (the authored cap) on a small device gives you fewer, not a crash.
- If compute is unavailable, particle and N-body systems are skipped
  with a warning and the rest of the renderer is unaffected. There is
  deliberately **no CPU fallback**: silently changing performance
  characteristics by orders of magnitude is worse than an honest
  "particles off on this device" (ADR 0010). N-body additionally needs
  workgroup invocations ≥ 256, because its tile size is fixed.

This is the same rule as HDR format selection in M5: query, log,
degrade honestly.

## GPU particles

### Authored data

`ParticleComponent` (`nebula/renderer/Particles.hpp`) is plain data on
an entity — inspector-editable, serialized in scene files, undoable
via `Editor::setParticles()` (refused during Play, like every other
mutation). It covers: capacity, emission rate, lifetime + jitter,
emitter shape (point/cone/box, cone angle, box extents, direction),
speed + jitter, gravity, drag, an attractor and a repulsor
(offset/strength, Plummer-softened so forces stay finite at the
centre), plane and sphere collision with restitution and bounce
friction, start/end size, start/end HDR colour, additive or alpha
blending, looping, world or local space, seed, and culling radius.
`validationError()`, `sanitized()`, `estimatedAlive()` and
`autoCullingRadius()` keep bad values out of the renderer; the same
sanitize-don't-crash pattern as physics components.

Particles preview live in the editor viewport in edit mode; editor
pause freezes particle dt (sandbox `Space` pause does not — it pauses
the simulation clock, and particles are a renderer effect, not
physics).

### State and simulation

One 32-byte record per particle in a storage buffer: `posAge`
(position + age) and `velLife` (velocity + lifetime). `particles.comp`
integrates with semi-implicit Euler: gravity, exponential drag,
attractor/repulsor point forces, then plane/sphere collision with
restitution. One invocation per particle; 120,000 particles is ~469
workgroups of 256 — a trivial dispatch for a real GPU.

**Respawn is budget-based**, and this is the interesting part. The CPU
accumulates `emissionRate * dt` each frame, carrying the fractional
remainder, so the long-term emission rate is exact. That budget goes
to the shader; dead particles `atomicAdd` a spawn counter and those
whose claim falls inside the budget respawn. No sorting, no free-list,
no readback of how many died. An init dispatch pre-fills the
steady-state population with staggered ages so a fountain doesn't
start empty. Rate 0 means initial fill only; non-looping systems die
out. Randomness is a hash of (seed, index, spawn serial) — deterministic
for a given seed and frame sequence, with no per-particle RNG state
to store or synchronize.

Live parameter edits update in place; changing seed or capacity
recreates the GPU system through the M8 deferred-retirement mechanism
(old buffers destroyed after both frame slots' fences). Systems unseen
for more than 600 frames are retired and purged, so deleting entities
doesn't leak GPU memory.

### Rendering

One instanced billboard draw per system, no vertex buffer at all:
corners come from `gl_VertexIndex`, the particle from
`gl_InstanceIndex`. Dead particles collapse outside the clip volume in
the vertex shader, so the draw count is always the capacity and no
compaction pass is needed. Size and colour interpolate over life with
fade in/out and per-particle size jitter; alpha falls off radially in
sprite space. Depth test on, depth write off, rendered into the HDR
target and tone-mapped with everything else.

Honest limits: the soft edge is sprite-space only — true soft
particles need a depth-texture fade at intersections, which is
deferred. Alpha-blended particles are **unsorted** (sorting 100k
particles would defeat the purpose); additive blending is order-
independent and recommended, which is why the demos use it.
Collision is one plane plus one sphere — no particle-particle, no
scene-mesh collision.

## Instancing

Drawing 4,096 crates as 4,096 draw calls would spend the frame in
driver overhead. `InstancingComponent` is instead a *recipe* — grid
dimensions (columns/rows/layers), spacing, position jitter, scale
range, yaw jitter, colour gradient A→B, seed, castShadow — expanded
deterministically on the CPU (`generateInstances()`, splitmix hash)
into `InstanceData` records: a `mat4` model matrix plus a `vec4`
colour, 80 bytes, `static_assert`ed. A recipe is readable and editable
in a scene file; 4,096 authored matrices would be neither. Capacity
caps at 262,144 instances.

The renderer streams the instance records into the ring buffer (below)
and the vertex shader reads them from a storage buffer at descriptor
set 2. Set 1 stays the material maps, so `mesh.frag` is reused
unchanged — instancing is a vertex-stage concern only. Result: **one
scene draw per field**, plus one shadow draw per shadow-casting field
(`shadow-instanced.vert`). The demo proves it: 4,096 instances, 1
instanced draw, 320 KiB streamed, 0.013 ms CPU (lavapipe box).

Culling is per-field against a bounds sphere, not per-instance.
Splitting the draw for finer culling needs a compute compaction pass —
future work if a scene ever needs it. Note the deliberate subtlety: a
camera-culled field still uploads and still casts shadows, because it
can cast *into* the frame from outside it.

## Streaming uploads

Before M9, every version-bumped dynamic mesh (cloth, soft bodies)
paid a staging-buffer allocation, a submit, and a fence wait — per
mesh, per frame. Measured on the cloth demo (2 dynamic meshes/frame,
Debug, lavapipe): 0.190 ms mean per upload, and on a real GPU with
frames in flight that fence wait also drains prior work.

M9 replaces it with a per-frame-slot, host-visible coherent **ring
buffer** (transfer-source + storage usage):

1. `prepareUploads()` runs after the slot's fence wait — so the slot's
   previous frame is provably done with the ring — pre-sizes the ring
   via `estimateStreamBytes()` (growth never invalidates descriptor
   sets or pending copies mid-frame), and resets the cursor and the
   instance descriptor pool.
2. Dynamic-mesh vertices and instance data are `memcpy`'d into the
   ring. Instance data is read by the vertex shader directly from the
   ring; dynamic vertices get a copy recorded into the frame's own
   command buffer (`recordStreamCopies`) into the persistent
   device-local buffer.
3. No `waitIdle`, no extra submit, no fence stall. Same cloth demo
   after: 37 KiB, 2 uploads, 0.003 ms CPU total — roughly 100× less
   CPU, and the copy overlaps with the frame instead of blocking it.

The contract is `MeshData::touch()`: a version bump with **unchanged**
vertex/index counts means "same topology, new positions" and streams.
Count changes (or a ring failure) fall back to the old synchronous
staging upload. If you change index *content* without changing counts,
you must use the synchronous path — the streaming path copies vertices
only. This is documented on `touch()`; respect it.

## GPU N-body (stretch)

`--nbody-demo` runs all-pairs softened gravity on the GPU: 16,384
bodies by default, shared-memory tiling (256-body tiles staged through
shared memory so each body's data is read from global memory once per
tile, not once per interaction), ping-pong state buffers, semi-implicit
Euler substeps, a fixed central mass. `NBodyComponent` authors body
count (cap 262,144 before device clamping), G, softening, disc
radius/thickness, central mass, time scale, substeps, size, colours,
seed. Initial conditions are a deterministic CPU disc — centre-biased
radius, tangential circular-orbit velocity plus jitter — unit-tested
like everything else CPU-side. The state layout matches particles
(32 B/body), so it reuses the billboard pipeline, additive.

Be clear about what this is: **float32 and visual**. The verified path
remains `PhysicsWorld` (part 17): double precision, leapfrog,
oracle-checked energy drift ~5e-9. The GPU version's energy drift is
expected to be far larger and is not measured as a correctness claim.
What it buys is scale: 16,384 bodies is 268M interactions per substep
in a single dispatch. On lavapipe that took 2204.7 ms (Debug) — software
compute grinding through a quarter-billion interactions; 8,192 bodies
took 513.7 ms (Release). On any discrete GPU the tiled kernel should be
a small fraction of a frame, but that is unverified until your Windows
run. No Barnes-Hut, no tree code: all-pairs is the honest scope, and
the O(n²) wall is exactly what the body-count knob lets you feel.

## Synchronization reasoning

Compute adds hazards the graphics-only pipeline didn't have: the same
buffer is written by compute, read by the vertex shader, then written
by compute again next frame, with two frames in flight on one queue.
Every cross-frame hazard gets an explicit barrier; the full reasoning
is at the top of `engine/src/renderer/vulkan/RendererImpl.hpp` and in
ADR 0010. The shape of it:

| Resource | Hazard | Barrier |
|---|---|---|
| Particle buffer | prev compute writes + vertex reads → compute RW → vertex reads | compute↔vertex both directions |
| Spawn counter | prev atomic writes → `vkCmdFillBuffer` zero → atomic claims | transfer/compute ordering |
| Dynamic vertex buffer | prev vertex-input reads + transfer writes → transfer copy → vertex-input reads | transfer↔vertex-input |
| Ring / params (host-written) | host writes → transfer/compute/vertex reads | global host-write barrier |
| N-body ping-pong | prev compute/vertex → compute; compute→compute per substep; final write → vertex read | compute↔compute, compute→vertex |

Three principles make this tractable. **One queue, in-order
submissions**: no async compute queue, so ordering is about stages and
memory visibility, not queue ownership transfers. **Slot fences gate
reuse**: `prepareUploads` and ring reset happen only after that slot's
fence, which is what makes host writes into the ring safe.
**Deferred retirement** (from M8) handles replaced systems: nothing is
destroyed while a frame in flight might reference it.

Descriptor sets are now: 0 = frame, 1 = material maps (or the particle
SSBO in the particle pipeline layout), 2 = instances. Push constants
were already at the 128-byte limit before M9 and still are.

**The caveat that matters:** there is no validation layer on the Linux
dev box. Barrier correctness rests on the reasoning above plus clean
lavapipe runs — not on synchronization validation. The Windows
validation-layer run is still owed, and M9 is the milestone most
likely to surface a missing barrier there. If it does, the fix is a
barrier, and the table above is where to reason from.

## Experiments to try

- **Emission budget:** set a fountain's rate so `rate × lifetime` is
  well below capacity, then above it. Below: steady population ≈
  rate × lifetime. Above: population saturates at capacity and the
  budget goes unspent — no error, by design.
- **Determinism:** same seed, same frame sequence → same respawn
  pattern. Change only the seed in the inspector and watch the system
  recreate (deferred retirement in action).
- **Attractor vs gravity:** galaxy demo — attractor strength against
  drag. Too little drag and particles slingshot out; too much and the
  disc collapses into the core.
- **Instancing scale:** raise the grid toward the 262,144 cap and watch
  draw count stay at 1 while streamed bytes grow (80 B × count). The
  bottleneck moves from draw calls to vertex work — that transition is
  the lesson.
- **N-body wall:** `--nbody-demo --particles-count 4096`, then 16384,
  then 65536. Compute ms should scale ~quadratically. Compare with the
  CPU benchmark (`tools/physics_benchmark.cpp`, part 17): 800 bodies,
  8.39 ms/step, double precision, verified. Two tools, two jobs.
- **Streaming proof:** run the cloth demo (`--physics-demo cloth
  --play`) and check the stats line: streamed bytes with no per-frame
  stall. The before/after numbers are in ADR 0010.

## What's not here

True depth-fade soft particles; sorted alpha particles; per-instance
compute culling/compaction; particle-particle or scene-mesh collision;
GPU cloth/soft bodies (XPBD on compute is the natural next step — the
streaming path already removed their upload stall); Barnes-Hut;
reading GPU state back to the CPU (buffers are write-only from the
CPU's point of view, by design); async compute queue. Windows/MinGW
build, validation-layer pass, interactive editor editing of the new
sections, and real-GPU timings are all still owed verification.
