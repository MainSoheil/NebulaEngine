# Roadmap

## Done
**M1 – Foundation.** Reproducible MinGW build, application loop, fixed timestep, SDL3
window and input, Vulkan 1.3 device and swapchain, resize, synchronization, validation,
clear screen, tests.

**M2 – Scene & rendering foundation (0.2).** glslc shader pipeline with embedded
SPIR-V, depth buffering, vertex/index buffers with a GPU mesh cache, procedural
primitives (plane/cube/sphere/cylinder/cone/grid/axes) and custom meshes,
Transform/Camera (perspective + orthographic), Scene/Entity hierarchy with
parent-child transforms, PBR materials, directional/point/spot lights (max 8),
fog, transparency, frustum culling, wireframe debug view, editor core
(selection, ray picking, gizmo modes/axis constraints/snapping, hierarchy
operations, edit/play runtime state) with a keyboard/mouse sandbox front-end,
text scene serialization, logging history/console data, render statistics,
screenshots, Linux CMake presets, minimal example template, 12-part tutorial.

**M3 – Textures & materials (0.3).** Image loading (vendored stb_image) and
procedural texture generators with serializable descriptors; six PBR maps
(base colour/normal/roughness/metallic/AO/emissive) with correct sRGB/linear
handling, staging uploads, mip generation, anisotropic sampling, per-material
descriptor sets with neutral fallbacks, derivative normal mapping, texture
serialization, demo scene. Also: real edit/play isolation — Play snapshots
the authored scene (deep copy incl. cloned meshes/textures), simulation
mutates only the runtime copy, Stop restores the authored scene; editor
mutations are refused while playing.

**M4 – Visual editor (0.4).** Dear ImGui 1.91.8 docking (vendored, ADR
0005) behind `NEBULA_BUILD_EDITOR`, dedicated `nebula_editor` executable:
offscreen scene viewport sampled inside a dockable panel, hierarchy with
drag-drop reparenting, inspector (transform/mesh/material maps/light),
asset browser with import, console with timestamps/filters, profiler with
GPU timestamp queries and graphs, visual translate/rotate/scale gizmos
(local/world, snapping), snapshot undo/redo with transactions — all bound
to the `nebula::Editor` logic layer, gizmo maths unit-tested.

**M5 – Shadows, environment & HDR (0.5).** Directional shadow mapping
(depth-only pass, PCF, bias/normal bias, configurable map size/extent/
filter, editor controls, profiler stats; point/spot deferred), analytic
gradient sky with L0+L1 spherical-harmonics irradiance and specular
environment reflection, HDR RGBA16F scene target (queried, LDR fallback)
with ACES/Reinhard/none tone mapping and exposure, unified across sandbox
swapchain and editor viewport. MSAA/bloom/SSAO evaluated and deferred
(ADR 0006). Tutorial part 15.

**M6 – Model importing (0.6).** glTF/GLB loading into MeshData/Material/
Scene via vendored cgltf (ADR 0007): external/data-URI/embedded buffers
and images, node hierarchy with TRS + matrix decomposition, multiple
primitives, packed metallic-roughness unpacking into separate maps,
normal/occlusion/emissive, alpha modes (Opaque/Mask/Blend) and
double-sided materials in the renderer, editor placement with undo,
sandbox `--model`, scene files referencing models by path+node+primitive,
generated sample model, import warnings instead of crashes. Animation,
skins, morphs, Draco and KTX2 deferred. Tutorial part 16.

**M7 – Physics foundation (0.7).** Vulkan-free double-precision module
(ADR 0008): dynamic/kinematic/static sphere/box/plane bodies, uniform +
softened N-body gravity, leapfrog KDK (default) and semi-implicit Euler
integrators with measured conservation oracles, fixed-timestep accumulator
with pause/single-step, sweep-and-prune broadphase, sequential-impulse
contacts (restitution, Coulomb friction, positional correction, sleeping),
rigid-body rotation with inertia tensors, energy/momentum diagnostics in
the editor profiler, physics components in inspector + scene files,
edit/play snapshot stepping, sandbox demos (orbit, figure-eight, fountain,
pile), headless orbit example, measured performance table. Tutorial 17.

**M8 – Simulation depth (0.8).** Joints (distance/ball-socket/hinge/
prismatic/spring, limits, breakable) as constraint rows in the contact
solver loop, box-box clipping manifolds + speculative contacts, capsule
shape, swept CCD, XPBD cloth (pins/wind/one-way collision) and pressure
soft bodies, dynamic-mesh rendering with deferred GPU buffer retirement,
joint/cloth/soft authoring in inspector + scene files, profiler
diagnostics (constraint error, cloth/soft stats), sandbox demos
(chain/cloth/soft/stack), measured performance table. Tutorial 18,
ADR 0009. Deferred by design: joint motors, two-way coupling, tearing,
fluids, state interpolation.

**M9 – Compute (0.9).** First compute work (ADR 0010), capability
queried and clamped, graceful disable with no CPU fallback: GPU
particle systems (32 B/particle storage buffer, budget respawn via
atomic claim counter, deterministic hash RNG, point/cone/box emitters,
gravity/drag/attractor/repulsor, plane+sphere collision, instanced
billboards into HDR; 120,000-particle fountain/galaxy/fireworks
demos), instanced rendering (recipe component expanded deterministically,
80 B/instance at descriptor set 2, one scene draw + one shadow draw per
field; 4,096-crate demo), streaming uploads (per-frame-slot host-visible
ring; dynamic-mesh vertices copied inside the frame command buffer,
instance data read directly; measured ~100x less CPU than the old
synchronous staging path on the cloth demo, lavapipe), stretch GPU
N-body (shared-memory-tiled all-pairs, ping-pong, float32 visual,
16,384 bodies default), editor inspector/profiler + serialization for
all three, GPU compute timestamp in stats. Tutorial 19. Deferred by
design: true depth-fade soft particles, alpha-particle sorting,
per-instance compute culling/compaction, particle-particle/scene-mesh
collision, GPU cloth/soft, Barnes-Hut, GPU readback, async compute queue.

**M10 – Polish/validation (0.10, chosen over fluids).** Khronos
validation layer + synchronization checks over M3–M9 demos on lavapipe
(three bugs fixed: maintenance4 feature, descriptor-pool free flag,
pipeline-layout descriptor disturbance; docs/VALIDATION.md, tutorial
20); `--validation`/`NEBULA_VALIDATION` toggle with exit code 2,
`--play-cycles` stress, `--help` on both apps; spot + point (cube)
shadow maps with caps 1 directional / 4 spot / 2 point, MSAA on the
HDR target (default 4x) and bloom, all with inspector controls,
serialization and undo (ADR 0011; SSAO evaluated and deferred there);
hinge angle continuous across ±π (limits beyond ±π work, tested);
ground diagonal striping diagnosed as bump-normal texture aliasing
(not shadows/MSAA) and mitigated in the demo; examples fixed to build
as subprojects; GitHub Actions workflows prepared (Linux pinned deps,
Windows MSYS2 best-effort untested) for the owner to add manually —
the Muse GitHub App cannot push `.github/workflows/`.

## Next (dependency order)
- **Owed first:** Windows/MinGW build + real-GPU validation run
  (tutorial 20 commands), and adding the CI workflows.
- **M11 – SPH fluids** on the M9 compute foundation (spatial hashing,
  density/pressure kernels; surface rendering is the hard part).
- **M12+** SSAO/DOF, LOD, audio, GPU cloth/soft (XPBD on compute),
  per-instance culling.

## Rules
One milestone at a time; each lands built, tested, documented and demoed.
Optional GPU features are queried, never assumed. No feature is documented
before it exists.
