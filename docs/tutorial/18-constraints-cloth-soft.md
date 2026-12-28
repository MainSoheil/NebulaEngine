# 18. Constraints, cloth & soft bodies

M8 (version 0.8) is simulation depth: joints between rigid bodies,
contact manifolds, CCD for fast bodies, a capsule shape, XPBD cloth and
a pressure soft body. Everything here builds on part 17's three layers —
authored components on entities, the `ScenePhysics` bridge, and the
renderer-free double-precision `PhysicsWorld`. Design rationale and the
measured oracles live in ADR 0009; this part is the practical guide.

Try it first:

```powershell
.\build\debug\bin\nebula_sandbox.exe --physics-demo chain --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo cloth --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo soft --play
.\build\debug\bin\nebula_sandbox.exe --physics-demo stack --play
```

Scene files `assets/scenes/physics-chain.nebula`, `physics-cloth.nebula`
and `physics-soft.nebula` hold the same setups in text form; open them
in the editor and press Play. Stop always restores the authored scene.

## Joints

A joint connects two bodies (or a body to a fixed world anchor). Five
types:

| Type | Constraint | Typical use |
|---|---|---|
| Distance | anchor distance = rest length, or within min/max limits | rod; max-limit-only = rope |
| Ball Socket | anchors coincide, rotation free | pendulum, chain, ragdoll |
| Hinge | anchors coincide, rotation about one axis, optional angle limits | door, elbow |
| Prismatic | slider along an axis, rotation locked, optional translation limits | piston, drawer |
| Spring | force `F = -k(d-rest) - c·d'` | suspension, bungee |

In code, the world-space helpers are the easy path:

```cpp
auto anchor = world.addBallSocketJoint(bob, physics::kNoBody, {0, 4, 0});
auto door = world.addHingeJoint(frame, doorBody, hingePoint, {0, 1, 0},
                                -0.5, 1.2); // angle limits, rad
auto rope = world.addDistanceJoint(a, b, pointA, pointB); // then set limits
```

`kNoBody` means the world frame: its anchor/axis are world values, so a
pendulum needs no dummy body. Hinge angle and prismatic translation are
zero at creation; limits are relative to that. Joints can break:
`breakForce` compares the force estimate (`|impulse|/dt`, spring `|F|`)
each step. There are no joint motors in M8.

In a scene, `Entity::joints` holds authored `JointComponent`s. The
owning entity is body A; `target` names body B (empty = world). Anchors
and axes are *local* to each body. The inspector's Joints section
creates and edits them (undoable); the target combo lists entities with
physics bodies. Serialization appends `joint ...` keys after the physics
keys on the entity line, targets by name like parents.

### How the solver works

Hard joints are decomposed into scalar constraint rows (`J·v = target`)
and solved in the *same* sequential-impulse velocity loop as contacts,
warm-started from last step's impulses. That is why a hinged door
resting on its frame behaves: joints and contacts negotiate in the same
iterations. Drift is controlled by split-impulse positional projection
plus a small Baumgarte velocity bias (default 0.2). Springs are force
elements evaluated with gravity, so leapfrog sees a consistent field.

Measured (regression tests): distance-pendulum period error 6e-5
relative against finite-amplitude theory; loaded 3-rod chain max
constraint error 4.7e-4 m; hinge limit overshoot 1.1e-3 rad (limits are
speculative — the row activates when the step's motion would cross).
The profiler shows joint count, broken count, max/mean constraint
error, solver iterations and CCD clamps during Play. If constraint
error grows, raise `jointIterations`/`positionIterations` in the scene
physics settings before shrinking `fixedDt`.

## Manifolds, capsule, CCD

Box-box contact is now SAT plus reference/incident face clipping, up to
4 points, with speculative contacts inside `contactMargin` (5 mm).
Warm starting is load-bearing: a 5-box tower drifts 2 mm over 6 s with
it, and topples without it (both measured). The capsule shape
(`radius` + `capsuleHalfHeight`, segment along local Y) collides with
plane/sphere/box/capsule; its inertia is the solid-cylinder
approximation, caps ignored.

CCD is swept-sphere form: after the drift, a dynamic sphere (or capsule
centre) whose centre segment crosses a plane or a radius-expanded
box/sphere/capsule is clamped to the time of impact and the ordinary
contact solver finishes the bounce. Tested at 120 m/s, dt = 1/120
(1 m/step) against a 0.1 m thin box — no tunnelling. Honest limits:
rotation sweep is ignored, box projectiles are not swept, the target
orientation is frozen post-drift, and a body that starts the step
already overlapping gets discrete contact. Toggle per body (`ccd` in
the inspector) and per scene (`enableCcd`).

## Cloth

Cloth is an XPBD particle grid: structural, shear and bend distance
constraints with compliances, pins, normal-weighted wind drag, and
particle collision against sphere/box/plane/capsule bodies. XPBD
projects positions directly, which is why thousands of stiff distance
constraints stay stable at 120 Hz where sequential impulses would need
enormous iteration counts. Coupling is **one-way**: particles collide
with bodies, bodies feel no cloth force. Self-collision is an optional
O(n²) particle separation, off by default; there is no tearing.

Authoring: the entity position is particle (0,0) — top-left by
convention — and its rotation aims the sheet (local +X = right, local
−Y = down). Keep cloth at the scene root. In the inspector, Add Cloth
(flag) pins the left column, Add Cloth (hanging) pins the top row;
wind, spacing, mass, damping and pins are editable, all undoable. The
material is forced double-sided at Play (a sheet has no back face).

Measured: hanging 11×11 cloth max structural stretch 2.2e-4, pins
exactly immobile, 5 m/s wind deflects 0.198 m, drape over a sphere
keeps every particle outside radius + thickness.

## Soft bodies

The soft body is a particle lattice (axis + face + body diagonals)
plus one global volume constraint whose gradient is the exact
divergence-theorem surface gradient — discrete gas pressure. Entity
position is the centre at Play; `resolution` is particles per axis
(4³ = 64, 5³ = 125). Compliance is the stiffness knob: larger = softer
jelly. **Do not go below ~1e-6**: the lattice is over-constrained and
rigid projection amplifies round-off into a growing oscillation
(measured: 1e-7 explodes in free fall, 1e-6 is calm). The editor
clamps there. Particle contact is inelastic by construction; bounce
comes from springs and pressure, not restitution.

Measured: resolution-4 cube dropped 0.7 m keeps volume ratio within
[0.9998, 1.0] through impact and rebounds. The profiler shows volume
ratio, max stretch and centroid per soft body.

## Dynamic meshes

At Play the bridge replaces a cloth/soft entity's preview mesh with a
dynamic mesh in the runtime snapshot: world-space particle positions
(double) are cast to float vertices each write-back, normals are
recomputed, and the mesh version is bumped — the renderer's re-upload
signal. The mesh keeps one id for its whole life (a fresh id per frame
would leak GPU cache entries, which are never evicted); the renderer
retires replaced buffers for one frame instead of `waitIdle`, so
per-frame updates never stall the pipeline. The upload is still a
synchronous staging copy — fine at cloth/soft sizes; streaming buffers
and GPU particles are M9. The authored preview mesh is a different
`MeshData` (scene clone) and is never written, which the snapshot
isolation test checks with joints + cloth + soft together.

## Measured performance

Linux, -O2 probe harness, dt = 1/120, default solver settings
(16/16/8 iterations, cloth/soft 10 substeps), after warmup. Your
machine will differ; the scaling shape is the point.

| Scene | ms/step |
|---|---|
| Chain, 8 ball-socket joints | 0.27 |
| Chain, 32 joints | 1.16 |
| Chain, 64 joints (max constraint error 0.019 m — raise iterations) | 2.58 |
| Cloth 11×11 (121 particles, 618 constraints) | 0.31 |
| Cloth 21×21 (441 particles, 2,438 constraints) | 1.40 |
| Cloth 31×31 (961 particles, 5,458 constraints) | 3.09 |
| Cloth 41×41 (1,681 particles, 9,678 constraints) | 6.00 |
| Soft body res 4 (64 particles, 468 constraints) | 0.27 |
| Soft body res 5 (125 particles, 1,036 constraints) | 0.37 |
| Soft body res 6 (216 particles, 1,940 constraints) | 0.89 |
| Soft body res 8 (512 particles, 5,068 constraints) | 1.65 |
| Stack, 20 boxes (settled/sleeping) | 0.61 |
| Mixed demo (8-joint chain + 21×13 flag + res-5 jelly) | 1.82 |

At 120 Hz the step budget is 8.33 ms, so demo-scale scenes fit with
room to render; a 41×41 cloth alone nearly fills it on CPU. That is
the M9 compute motivation, measured rather than asserted.

## Experiments to try

1. **Rope vs rod.** In the chain demo, change a rope joint's limits to
   min = max = 0.45 (a rod) and watch the profiler's constraint error.
2. **Breakable chain.** Give the bob's joint a break force and raise
   the bob's mass until it snaps; broken count appears in the profiler.
3. **CCD.** Fire a sphere at the stack demo's tower at 60 m/s with CCD
   off, then on. Then try a spinning box projectile — the documented
   hole.
4. **Cloth stiffness.** Raise structural compliance from 0 and watch
   max stretch in the profiler; add self-collision to the drape and
   measure the frame cost.
5. **Jelly tuning.** Sweep soft compliance 1e-6 → 1e-4 and watch
   volume ratio; then try 1e-7 in code to see the documented
   instability (the editor will not let you).

## What M8 deliberately does not do

Joint motors, gear/pulley joints, two-way cloth/soft coupling, cloth
tearing, soft-body fracture, fluids, GPU particles (M9), compound
shapes, triggers, exact cloth self-collision (the O(n²) option is a
small-sheet tool), and previous/current state interpolation. Each is
deferred by design in ADR 0009, not silently missing.
