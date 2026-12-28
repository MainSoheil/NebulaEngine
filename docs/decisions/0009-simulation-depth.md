# ADR 0009: Simulation depth architecture (M8, part 1: physics core)

Status: draft from the M8 core work; editor/sandbox/docs integration
(part 2) may amend authoring details, not the solver decisions below.

## Decision

M8 extends the M7 physics module (`nebula/physics/Physics.hpp`,
implementation split into `Physics.cpp` + `Deformable.cpp`) with
joints/constraints, contact manifolds, CCD, cloth and soft bodies.
Still no external physics library, still Vulkan/SDL/ImGui-free,
double precision throughout.

### Rigid joints: sequential impulses, same loop as contacts

Distance, ball-socket, hinge (axis + angle limits) and prismatic
(slider + translation limits) joints are decomposed into scalar
constraint rows (`J*v = target`, inequality rows for limits with
accumulated clamping) and solved inside the existing contact velocity
loop, warm-started from last step's impulses. Spring-damper joints are
force elements evaluated with gravity in `computeAccelerations`, so
leapfrog sees a consistent force field instead of an impulse hack.

Why not XPBD for rigid joints too? Contacts already need sequential
impulses for friction/restitution/momentum bookkeeping; one solver
means joints and contacts negotiate in the same iterations (a hinged
door resting on a frame just works), and warm starting -- measured
load-bearing: the 5-box tower topples with warm starting off -- is
shared. XPBD's advantage (stiffness independent of iteration count)
matters for thousands of particle constraints, not a handful of
rigid rows.

Drift control is split-impulse positional projection (pseudo-
velocities integrated into position once, then discarded) plus a
small Baumgarte velocity bias (default 0.2, clamped). Pure Baumgarte
injects energy; pure projection leaves velocity inconsistent with
position. The hybrid measured: distance-pendulum period error 6e-5
relative (finite-amplitude theory), constraint error 1.7e-5 m;
loaded 3-rod chain max error 4.7e-4 m; hinge limit overshoot
1.1e-3 rad (limits are speculative: the row activates when the step's
motion would cross, targeting landing on the limit).

Breakable joints: `breakForce` compares against |impulse|/dt (hard
joints) or |F| (springs) each step. Iteration counts are configurable
(`solverIterations`, `jointIterations`, `positionIterations`;
defaults raised to 16/16/8 because the stack measurement demanded
it -- at 8/4 the tower jitter was 0.032 m/s, at 16/8 it is
0.009 m/s with 2 mm top drift over 6 s, sleeping disabled).

### Manifolds and capsule

Box-box is now SAT + reference/incident face clipping (Sutherland-
Hodgman against the reference face's side planes, reduced to at most
4 points: deepest, then widest spread), with a small face-axis bias
so resting stacks keep the 4-point manifold, and a closest-edge
point for edge-edge axes. Sphere-box keeps closest-point logic with
feature ids for warm starting. Friction is two-tangent Coulomb with
the accumulated vector clamped to mu*N. Contacts are speculative
within `contactMargin` (5 mm): the velocity bias only resists
approach faster than closing the gap in one step.

Capsule shape added (segment along local Y, radius +
capsuleHalfHeight) with plane/sphere/box/capsule contacts. Inertia
is the solid-cylinder approximation; the hemispherical caps are
ignored (a tumbling capsule's precession is off by a few percent).
Scene serialization gained `capsule` + `capsuleHalfHeight` appended
after the M7 keys, so older builds stop at the unknown key as
designed.

### CCD: swept sphere, honestly scoped

After the drift, a dynamic sphere/capsule-centre whose centre
segment crosses a plane, a radius-expanded box/sphere/capsule is
clamped to the bisected time of impact (signed-distance sign change,
relative translation for moving targets) and the ordinary contact
solver produces bounce/friction. Measured: 120 m/s at dt=1/120
(1 m/step) stops at a 0.1 m thin box face and at a plane, no
tunnelling. Limits: rotation sweep ignored, box projectiles not
swept, target orientation frozen post-drift, starting-overlapped
bodies get discrete contacts. Documented on
`PhysicsSettings::enableCcd`.

### Cloth and soft bodies: XPBD, one-way coupling

Cloth is a particle grid with structural/shear/bend XPBD distance
constraints, pins, normal-weighted wind drag, optional O(n^2)
self-collision, and particle collision against sphere/box/plane/
capsule bodies. The soft body is a particle lattice (axis + face +
body diagonals) plus a global volume constraint whose gradient is
the exact divergence-theorem surface gradient -- discrete gas
pressure. Both expose positions/normals/indices (cloth also uvs)
for dynamic-mesh rendering, and stats (stretch, energy, volume
ratio, centroid).

Why XPBD here: stiff distance networks at 120 Hz are exactly where
position projection with compliance is stable and sequential
impulses would need enormous iteration counts. Coupling to rigid
bodies is one-way (particles collide with bodies; bodies feel no
particle force), so the two solvers never fight. Two-way coupling
is future work if a demo needs a cloth dragging a crate.

Measured: hanging cloth (11x11, top pinned) max structural stretch
2.2e-4, pins exactly immobile, wind 5 m/s deflects 0.198 m; drape
over a sphere keeps every particle outside radius+thickness.
Soft cube (resolution 4) dropped 0.7 m: volume ratio stays within
[0.9998, 1.0] through impact, rebounds (centroid 0.52 -> 0.598 m),
settles at rest height. It is stiff jelly by default; compliance
fields are the tuning knobs.

One measured trap, documented on the definition: soft-body
compliance near zero is unstable, not just stiff. The lattice is
over-constrained and rigid Gauss-Seidel projection amplifies
round-off into a growing oscillation (1e-7 exploded in free fall;
>=1e-6 is calm at default masses/timestep). Defaults sit at
2e-6/2e-5/2e-7 with damping 0.5.

Particle contact is inelastic by construction: push-out plus normal
velocity zeroing (otherwise v=(x-xPrev)/h turns push-out into a
launch). Soft-body bounce comes from springs/pressure, not a
restitution term.

## Diagnostics

`Diagnostics` gained joint count/broken count, max/mean constraint
error, solver iterations used, CCD clamp count, and per-cloth /
per-soft-body stats vectors. `Joint` exposes angle/translation/
length/error/lastForce for inspector display.

## Deferred, by design

Joint motors, gear/pulley joints, two-way cloth/soft coupling,
cloth tearing, soft-body fracture, fluids, GPU particles (M9),
compound shapes, triggers, Barnes-Hut. Editor authoring for
joints/cloth/soft, sandbox demos, dynamic-mesh rendering wiring,
serialization of joints/deformables and tutorial text are M8 part 2;
the core API they build on is `add*Joint` world-space helpers,
`JointDefinition` (local anchors/axes, serialisable form),
`addCloth`/`addSoftBody` definitions, and the mesh-data accessors.
