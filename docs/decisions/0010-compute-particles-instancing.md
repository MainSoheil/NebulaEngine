# ADR 0010: GPU compute, particles, instancing, streaming (M9)

Status: accepted. Implemented in v0.9 (core); measurements below are
from the Linux dev box on lavapipe (Mesa llvmpipe, a software
rasterizer) and are labelled as such wherever they appear. They prove
the paths run and scale as designed; they are not desktop-GPU numbers.

## Decision

M9 adds the first compute work to the renderer, behind the same
FrameData contract as everything else: scene/editor code authors
components, `Scene::buildFrame` turns them into `ParticleDrawItem` /
`InstancedDrawItem` / `NBodyDrawItem`, and only
`engine/src/renderer/vulkan/` knows Vulkan exists.

- **Capability is queried, never assumed.** The queue family's compute
  bit, `maxComputeWorkGroupInvocations`, `maxComputeWorkGroupCount`
  and `maxStorageBufferRange` are read at startup and logged.
  Workgroup size for particles is a specialization constant
  (`min(256, limit)`); capacities clamp to the storage range and
  dispatch limits with a log line. If compute is unavailable,
  particle/N-body systems are skipped with a warning and everything
  else renders normally. A CPU particle fallback was rejected:
  silently changing performance characteristics by orders of
  magnitude is worse than an honest "particles off on this device".
- **Particles are stateful on the GPU.** One 32-byte record per
  particle (position+age, velocity+lifetime) in a storage buffer,
  integrated by `particles.comp` (gravity, exponential drag,
  attractor/repulsor softened point forces, floor-plane and sphere
  collision, point/cone/box emitters). Respawn is budget-based: the
  CPU accumulates `emissionRate * dt` (fractional remainder carried)
  and dead particles claim budget slots with an atomic counter, so
  the long-term rate is exact with no sorting, free-list or readback.
  Randomness is a hash of (seed, index, spawn serial) -- deterministic
  for a given seed and frame sequence, no per-particle RNG state.
  Rendering is one instanced billboard draw per system into the HDR
  target (soft radial alpha, depth-tested, no depth write, additive
  or alpha blending, unsorted -- sorting 100k particles on the CPU
  would defeat the purpose). Dead particles collapse in the vertex
  shader, so draw count is always the capacity and no compaction pass
  is needed.
- **Instancing is one draw call per field**, per-instance model +
  colour from a storage buffer at descriptor set 2 (set 1 stays the
  material maps, so `mesh.frag` is reused unchanged). Instanced
  casters join the shadow pass with a matching vertex shader.
  Culling is per-field against a bounds sphere, not per-instance:
  splitting the draw for finer culling would need a compute
  compaction pass, which is future work if a scene ever needs it.
  The authored form is a recipe (`InstancingComponent`: grid, jitter,
  scale/rotation ranges, colour gradient, seed) expanded
  deterministically on the CPU, because thousands of authored
  matrices would be neither readable nor editable in a scene file.
- **Streaming uploads replace synchronous staging for per-frame
  data.** Dynamic-mesh vertices (cloth/soft) and instance lists are
  memcpy'd into a per-frame-slot host-visible ring buffer; dynamic
  vertices are copied to the persistent device-local buffer inside
  the frame's own command buffer, instance data is read by the
  vertex shader directly from the ring. Before M9 every
  version-bumped mesh paid a staging allocation, a submit and a fence
  wait per frame. The ring is pre-sized per frame so growth never
  invalidates descriptor sets or pending copies mid-frame, and slot
  reuse is safe because prepareUploads runs after that slot's fence.
- **GPU N-body is the stretch, kept separate from physics.** All-pairs
  softened gravity with shared-memory tiling (256-body tiles),
  ping-pong state buffers, semi-implicit Euler substeps, fixed
  central mass. It shares the particle billboard path (same 32-byte
  state layout; colour by initial radius). It is float32 and visual:
  the double-precision, oracle-verified path remains PhysicsWorld
  (ADR 0008). Energy drift on the GPU version is expected to be far
  larger and is not measured as a correctness claim.

## Synchronization

One queue, in-order submissions, explicit barriers for every
cross-frame hazard (full reasoning at the top of RendererImpl.hpp):
particle buffer previous vertex reads/compute writes -> compute ->
vertex reads; spawn counter atomic writes -> fill -> atomic claims;
dynamic vertex buffers previous vertex-input reads -> transfer copy
-> vertex-input reads; host ring/params writes -> shader reads via a
global host barrier. Replaced resources (particle/N-body systems on
seed/capacity change, resized dynamic meshes) retire through the M8
mechanism and are destroyed after both frame slots' fences. No
`waitIdle` in the per-frame path. There is no validation layer on the
Linux dev box, so barrier correctness rests on this reasoning plus
the Windows validation run still owed (see below).

## Measured (lavapipe software Vulkan, 1280x800)

GPU compute time is from timestamp queries around the dispatches;
frame time includes software rasterization and is not comparable to
a real GPU. Final verification runs, Release build unless noted:

| Demo | Count | Compute ms | Notes |
|---|---|---|---|
| Fountain particles | 120,000 | 1.43 | 1 draw; scene-file version 1.48 |
| Galaxy particles | 120,000 | 2.02-2.72 | 1 draw, attractor + local space |
| Fireworks particles | 120,000 (3 systems) | 1.76 | 3 draws |
| Instanced crates | 4,096 instances | -- | 1 instanced draw + 1 shadow draw; 320 KiB streamed, 0.013 ms CPU |
| N-body | 8,192 bodies | 513.7 | 67M interactions/substep, 2 substeps |
| N-body | 16,384 bodies | 2204.7 | 268M interactions/substep, 2 substeps (Debug build) |

Streaming upload, cloth demo (2 dynamic meshes/frame, Debug build):
the old synchronous staging path measured 0.190 ms mean per mesh
upload (n=198, submit + fence wait + allocation, queue drained by
the preceding frame-fence wait on lavapipe; on a real GPU with
frames in flight the wait also drains prior work). The ring path
measures 0.003 ms CPU total for both meshes (37 KiB) -- a memcpy,
with the copy recorded in the frame command buffer.

For scale: the CPU physics N-body (double precision, leapfrog, two
force evaluations per step) measured 8.39 ms/step at 800 bodies
(ADR 0008). The GPU kernel does 16,384 bodies -- 400x the pairwise
work of the 800-body case -- in a single dispatch per substep; even
on llvmpipe it completes, and on any discrete GPU the tiled kernel is
expected to be a small fraction of a frame (unverified here). That gap is
the motivation for having both paths: CPU for verified physics, GPU
for visual scale.

## Deferred, by design

- True soft particles (depth-texture fade at intersections); sprite
  radial falloff is what ships.
- Per-instance frustum culling via compute compaction; particle
  sorting for alpha blending; particle-particle collision and
  collision with scene meshes (plane + one sphere only).
- GPU cloth/soft-body simulation (XPBD on compute is the natural
  next step; the streaming path already removes their upload stall).
- Barnes-Hut / tree codes for N-body; float32 all-pairs is the
  honest scope here. Reading GPU state back to the CPU (picking,
  gameplay queries) -- the buffers are write-only from the CPU's
  point of view by design.
- Async compute queue: everything runs on the graphics queue.
  Overlapping compute with the shadow pass is possible future work;
  the barrier structure already isolates the compute section.

## Owed verification

Windows/MinGW build + validation-layer run (the barrier reasoning
above is unvalidated by a layer until then), interactive editor
particle/instancing/N-body editing, and real-GPU performance numbers.
