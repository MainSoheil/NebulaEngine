# ADR 0008: Physics foundation architecture and integrator choices (M7)

## Decision
M7 adds a Vulkan/SDL/ImGui-free physics module
(`nebula/physics/Physics.hpp` + `PhysicsScene.hpp`):

- `PhysicsWorld` owns double-precision bodies (position, quaternion
  orientation, linear/angular velocity, force/torque accumulators) and
  steps them at a fixed `dt` behind an accumulator with catch-up clamps.
- `PhysicsComponent` is the authored data: it lives on `Entity`, is
  edited in the inspector, and serializes in scene files. Simulation
  state never lives on entities.
- `ScenePhysics` is the bridge: built from a scene at Play, stepped from
  `fixedUpdate`, writes transforms back into that scene, casting double
  to float only at that boundary. `Editor::play()` builds it from the
  runtime snapshot; `stop()` discards it. The authored scene is never
  simulated, extending the v0.3 isolation guarantee to physics.
- No external physics library. Writing the foundation is the learning
  goal, and the required scope (gravity, orbits, sphere/box/plane
  contacts) is small enough to verify numerically ourselves. A library
  (Jolt, Bullet) remains an option if M8+ needs joints/vehicles/CCD at
  production quality; the component/bridge boundary is where it would
  slot in.

## Integrator
Default is kick-drift-kick (KDK) leapfrog; semi-implicit Euler is
selectable for comparison. Measured on the circular two-body preset
(dt = 0.002, softening^2 = 0.0004, t = 40, 20,000 steps), cross-checked
against Perihelion's verified JavaScript physics:

| Integrator | Relative energy drift | Momentum drift |
|---|---|---|
| Leapfrog KDK | ~5e-9 | ~3e-17 |
| Semi-implicit Euler | ~6e-6 | ~1e-17 |
| Explicit Euler (Perihelion, for contrast) | +12% | round-off |

Leapfrog is symplectic: energy error oscillates instead of growing
secularly, so orbits neither gain nor bleed energy. Momentum is
conserved to round-off by construction in all cases because N-body
forces are applied pairwise, equal and opposite. Figure-eight return
error after one period measures 0.0067 (JS oracle 0.0069); energy drift
to t = 40 measures -1.4e-7, matching the oracle. These are regression
tests, not documentation claims.

Contacts are solved after the drift with sequential impulses
(accumulated clamping, Coulomb friction, restitution velocity bias,
positional correction with slop). That breaks pure symplecticity while
contacts are active -- unavoidable with impulse methods, and why the
energy diagnostic is shown in the profiler: drift is visible, not hidden.

## Collision scope
Shapes: sphere, box, infinite plane. Pairs: sphere-sphere,
sphere-plane, box-plane (per-corner contacts, so boxes rest flat),
sphere-box, box-box (15-axis SAT; contact point is the midpoint of
support points -- an approximation, no clipping manifold yet).
Broadphase is sweep-and-prune on X with deterministic ordering.
Sleeping: bodies below speed thresholds for a sustained delay sleep and
act static until an approaching contact or explicit force wakes them.

## Performance (measured, tools/physics_benchmark.cpp, Linux -O2)
N-body is O(n^2) with two force evaluations per leapfrog step:

| Bodies | N-body ms/step | Sphere pile ms/step |
|---|---|---|
| 50 | 0.05 | 0.13 |
| 100 | 0.15 | 0.27 |
| 200 | 0.54 | 0.57 |
| 400 | 2.28 | 1.19 |
| 800 | 8.39 | -- |

At 120 Hz the step budget is 8.3 ms, so ~400 N-body bodies or ~400
awake contact bodies fit comfortably on this machine; sleeping piles
cost far less. Barnes-Hut / spatial hashing are the documented next
step if a demo needs thousands of mutually-gravitating bodies.

## Deferred, by design
Soft bodies, cloth, fluids, GPU particles/compute, joints and a
constraint solver beyond contact impulses, continuous collision
detection (fast bodies can tunnel through thin geometry -- keep speeds
and dt sane), box-box contact manifolds, compound shapes, triggers.
The module boundary (components + world + bridge) is where each lands.
