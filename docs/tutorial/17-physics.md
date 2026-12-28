# 17. Physics & simulation

M7 adds Nebula's physics foundation: a double-precision, fixed-timestep
simulation module that knows nothing about Vulkan, SDL or ImGui. This
part explains what it does, how it works internally, and how to write
your own simulation experiment with it.

## The three layers

```
PhysicsComponent   authored data on an Entity (mass, shape, velocity...)
      |            serialized in scene files, edited in the inspector
ScenePhysics       bridge: builds bodies from a scene, writes transforms back
      |
PhysicsWorld       the simulation: bodies, gravity, integrators, contacts
```

The split is the point. `PhysicsWorld` (`nebula/physics/Physics.hpp`)
can run in a unit test with no window. `PhysicsComponent` is plain
authored data. `ScenePhysics` (`nebula/physics/PhysicsScene.hpp`) maps
between them, casting double-precision body state to float render
transforms only at write-back. When you press Play, the editor builds a
`ScenePhysics` from the *runtime snapshot*; Stop discards it. Physics
therefore inherits the edit/play isolation guarantee: the authored scene
is never simulated.

## Bodies and settings

A body has a type (dynamic / kinematic / static), a shape (sphere, box,
infinite plane), mass, restitution, friction, gravity scale, damping,
initial linear/angular velocity, and collide/sleep switches. Scene-wide
settings (`Scene::physics`, edited under Scene Settings → Physics) hold
uniform gravity, optional pairwise N-body gravity with `G` and a
softening parameter, the integrator choice, and the fixed step.

Softening deserves honesty: N-body force uses
`(r^2 + softening^2)^(3/2)` in the denominator. It prevents singular
forces when bodies pass close, at the cost of slightly wrong physics
inside roughly `sqrt(softening)`. It is a named, serialized parameter —
never a magic constant — and the profiler's energy readout makes its
cost visible on close passes.

## Integration: why leapfrog

Each fixed step is kick-drift-kick:

1. Compute accelerations (uniform gravity + pairwise N-body + applied
   forces/torques, including the gyroscopic `omega x (I omega)` term).
2. Half-kick velocities, drift positions/orientations a full step.
3. Recompute accelerations at the new positions, half-kick again.
4. Detect contacts (sweep-and-prune broadphase) and solve impulses.

Leapfrog is *symplectic*: its energy error oscillates instead of growing
secularly. Measured on a circular orbit (dt = 0.002, 20,000 steps),
relative energy drift is ~5e-9, versus ~6e-6 for semi-implicit Euler
(also selectable, for comparison) and +12% for naive explicit Euler.
Momentum is conserved to round-off regardless, because pairwise forces
are applied equal and opposite. The figure-eight three-body solution
returns within 0.0067 of its start after one period. All of these are
regression tests with numbers cross-checked against an independent
JavaScript implementation (Perihelion).

Fixed timestep matters as much as the integrator: `advance(frameSeconds)`
accumulates real time, clamps catch-up, and runs whole steps of
`settings.fixedDt`. The same initial state and step count always produce
bit-identical results, at any frame rate — also tested.

## Collisions and rigid bodies

Sphere-sphere, sphere-plane, box-plane (one contact per corner, so
boxes rest flat), sphere-box and box-box (15-axis SAT) pairs are solved
with sequential impulses: accumulated normal impulse clamped to never
pull, Coulomb friction clamped by `mu * normal`, restitution as a
velocity bias (only for genuinely approaching contacts, so resting
bodies stay quiet), then positional correction with a small slop.
Orientation is a quaternion; inertia tensors are the solid sphere/box
formulas; torque integrates through the world inverse inertia. Bodies
that stay slow sleep and act static until woken — that is what lets
piles settle instead of jittering forever.

Known limits, stated plainly: no continuous collision detection (fast
bodies can tunnel), box-box contact points are approximate (no clipping
manifold), no joints, no soft bodies/cloth/fluids/GPU particles yet.
See ADR 0008 for the full list and measured performance
(~400 N-body bodies or ~400 awake contact bodies per 120 Hz step on the
development machine; `tools/physics_benchmark.cpp` reproduces the table).

## Diagnostics as a debugger

`world.diagnostics()` returns kinetic + potential energy, momentum,
angular momentum, body/contact/broadphase counts and simulated time.
The editor profiler shows them during Play. Watch total energy: if it
drifts, your `dt` is too large or contacts are injecting energy — you
see it in numbers before the motion looks wrong.

## Try it

```powershell
.\build\debug\bin\nebula_sandbox.exe --physics-demo orbit --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo figure-eight --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo fountain --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo pile --play
.\build\debug\bin\nebula_sandbox.exe --scene assets\scenes\physics-pile.nebula --play
```

In the editor, `examples/demo.nebula` already has physics components:
press Play and the objects fall, bounce and settle; select one to edit
its body in the inspector's Physics section; Stop restores the authored
layout exactly. `Space` pauses, `N` single-steps, `Up`/`Down` change
speed (sandbox), and the toolbar Step button advances one fixed step
while paused (editor).

## Write your own experiment

Headless, no window — `examples/physics-orbit/` is a complete program.
The shape of every physics experiment is:

```cpp
#include "nebula/physics/Physics.hpp"
using namespace nebula::physics;

PhysicsWorld world;
world.settings.gravity = {0.0, 0.0, 0.0};
world.settings.nBodyGravity = true;      // pairwise gravity, G = 1
world.settings.softeningSquared = 0.0004;

PhysicsComponent star;
star.mass = 20.0;
star.collide = false;                    // gravity only
star.allowSleep = false;
world.addBody(star, {0.0, 0.0, 0.0});

PhysicsComponent planet;
planet.mass = 0.01;
planet.collide = false;
planet.allowSleep = false;
planet.initialVelocity = {0.0, 0.0, -2.58}; // sqrt(G*M/r) for r = 3
world.addBody(planet, {3.0, 0.0, 0.0});

for (int i = 0; i < 20000; ++i) world.step(0.002);
const Diagnostics d = world.diagnostics(); // energy, momentum, ...
```

For a visual experiment, either author entities with physics components
(in code, in the editor, or in a `.nebula` scene file — see
`assets/scenes/physics-orbit.nebula`) and let Play simulate them, or
drive `ScenePhysics` yourself from `Experiment::fixedUpdate`:

```cpp
void fixedUpdate(double dt) override {
    physics_.step(scene_, dt); // steps bodies, writes transforms back
}
```

Custom forces go through `applyForce` / `applyForceAtPoint` /
`applyTorque` / `applyImpulse` on the world (drag, springs, thrust):
accumulators apply to the next step and then clear. That is the seam
where cloth (spring networks between point masses), soft bodies and
fluids will attach in later milestones, without the renderer changing
at all — it only ever sees transforms through `FrameData`.
