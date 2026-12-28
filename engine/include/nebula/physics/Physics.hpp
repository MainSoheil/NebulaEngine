#pragma once

// Nebula physics (M7 foundation, M8 simulation depth).
//
// This module is deliberately independent of Vulkan, SDL and ImGui: it can
// run in a unit test, a headless simulation, or behind the editor's
// edit/play snapshot without a graphics context. Body state is double
// precision; float appears only when the scene bridge writes render
// transforms (see PhysicsScene.hpp). Simulation data never references
// meshes, materials or entities -- the bridge maps between the two.
//
// M8 adds, on top of the M7 bodies/gravity/contacts:
//   * joints/constraints (distance, ball-socket, hinge with angle limits,
//     prismatic/slider with translation limits, spring-damper force
//     elements), solved as sequential impulses in the same velocity loop
//     as contacts, warm-started, with breakable thresholds;
//   * contact manifolds: box-box reference/incident face clipping (up to
//     4 points), improved sphere-box, and a capsule shape;
//   * CCD: swept sphere/capsule-centre vs plane/box/sphere (see the CCD
//     notes on PhysicsSettings -- read the limits before relying on it);
//   * XPBD cloth (structural/shear/bend distance constraints, pins, wind,
//     particle collision) and an XPBD pressure soft body (spring lattice
//     plus a volume-preservation constraint), both exposing particle
//     positions/normals/indices for dynamic-mesh rendering.
//
// Solver choice (ADR 0009): rigid bodies keep the M7 sequential-impulse
// (SI) velocity solver because contacts, friction, restitution and joints
// then share one momentum-conserving loop with accumulated clamping and
// warm starting. A small Baumgarte bias plus split positional projection
// bounds constraint drift without injecting the correction into velocity.
// Cloth/soft bodies use XPBD instead: thousands of stiff distance
// constraints are exactly what position-based dynamics with compliance
// handles stably at large timesteps, and their coupling to rigid bodies
// is one-way (particles collide with bodies; bodies do not feel the
// cloth), so a second solver does not fight the first.

#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nebula::physics {

using Vec2 = glm::dvec2;
using Vec3 = glm::dvec3;
using Quat = glm::dquat;
using BodyId = std::uint32_t;
using JointId = std::uint32_t;
using ClothId = std::uint32_t;
using SoftBodyId = std::uint32_t;
inline constexpr BodyId kNoBody = 0;
inline constexpr JointId kNoJoint = 0;
inline constexpr ClothId kNoCloth = 0;
inline constexpr SoftBodyId kNoSoftBody = 0;

enum class BodyType {
    Dynamic,   // integrated, responds to forces and impulses
    Kinematic, // moves with its authored velocity, infinite mass in contacts
    Static,    // never moves, infinite mass in contacts
};

enum class ShapeType {
    Sphere,  // radius
    Box,     // halfExtents
    Plane,   // infinite half-space; normal = orientation * planeNormal
    Capsule, // radius + capsuleHalfHeight; segment along local Y
};

enum class Integrator {
    // Kick-drift-kick leapfrog. Symplectic: energy error is bounded and
    // oscillatory instead of secular, which is why orbits survive tens of
    // thousands of steps (measured in the tests against the Perihelion
    // reference numbers). The default, and the right choice for gravity.
    LeapfrogKdk,
    // Semi-implicit (symplectic) Euler: one force evaluation per step.
    // Cheaper, noticeably worse energy behaviour on orbits; kept for
    // comparison and for cheap particle work where accuracy is secondary.
    SemiImplicitEuler,
};

// Authored properties of one body. This is also the scene component type:
// Entity::physics holds one of these, the serializer writes it, and the
// editor inspector edits it. Runtime state (sleep, accumulators) lives in
// PhysicsWorld, not here, so authored data stays clean.
struct PhysicsComponent {
    BodyType type = BodyType::Dynamic;
    ShapeType shape = ShapeType::Sphere;
    double mass = 1.0;                    // kg; ignored unless Dynamic
    double radius = 0.5;                  // Sphere/Capsule, metres
    Vec3 halfExtents{0.5, 0.5, 0.5};      // Box, metres
    Vec3 planeNormal{0.0, 1.0, 0.0};      // Plane, local space
    // Capsule: half length of the central segment (local Y). Total height
    // is 2 * (capsuleHalfHeight + radius). Zero degenerates to a sphere.
    double capsuleHalfHeight = 0.5;
    double restitution = 0.4;             // bounciness, [0, 1]
    double friction = 0.6;                // Coulomb coefficient, >= 0
    double gravityScale = 1.0;            // multiplier on uniform gravity
    double linearDamping = 0.0;           // 1/s exponential damping
    double angularDamping = 0.0;          // 1/s
    Vec3 initialVelocity{0.0, 0.0, 0.0};  // m/s, world space, at Play
    Vec3 initialAngularVelocity{0.0, 0.0, 0.0}; // rad/s, world space
    bool collide = true;                  // false = gravity/particles only
    bool allowSleep = true;
    // Swept CCD for this body when it is the fast projectile (sphere or
    // capsule centre vs plane/box/sphere). See PhysicsSettings::enableCcd.
    bool ccd = true;
};

struct PhysicsSettings {
    Vec3 gravity{0.0, -9.81, 0.0}; // uniform field, m/s^2
    bool nBodyGravity = false;     // pairwise Newtonian gravity
    double gravitationalConstant = 1.0;
    // Softening length squared (m^2) in the N-body denominator
    // (r^2 + softening^2)^(3/2). A named, disclosed modelling parameter.
    double softeningSquared = 0.0004;
    Integrator integrator = Integrator::LeapfrogKdk;
    double fixedDt = 1.0 / 120.0;
    double maxFrameTime = 0.25;    // accumulator clamp (spiral guard)
    int maxStepsPerAdvance = 32;   // catch-up clamp
    int solverIterations = 16;      // contact velocity iterations
    // Joint rows share the contact velocity loop; it runs
    // max(solverIterations, jointIterations) times. Positional
    // projection (contacts + joints) then runs positionIterations passes.
    int jointIterations = 16;
    int positionIterations = 8;
    // Warm starting: last step's accumulated contact/joint impulses seed
    // this step. Large stability win for stacks and resting joints.
    bool warmStarting = true;
    // Speculative contact margin: contacts are generated this far before
    // surfaces touch; the velocity bias only resists approach faster
    // than closing the remaining gap in one step, so slow bodies are
    // unaffected and fast ones meet the surface instead of sinking in.
    double contactMargin = 0.005; // metres
    // CCD, swept-sphere form: after the drift, a dynamic sphere (or
    // capsule centre) whose centre segment for this step crosses a
    // plane, a box expanded by its radius, or another sphere expanded
    // by the radius sum is clamped to the time-of-impact point and the
    // ordinary contact solver takes over (restitution/friction
    // included). Tested at 120 m/s, dt = 1/120 (1 m/step) against a
    // 0.1 m thin box and a plane.
    // Limits, honestly: rotation sweep is ignored (a spinning box
    // projectile can still tunnel a corner through), box projectiles
    // are not swept, the target orientation is frozen at its post-drift
    // value, a moving target is handled by relative translation only,
    // and a body starting the step already overlapping gets the
    // ordinary discrete contact, not a swept one.
    bool enableCcd = true;
    double sleepSpeedThreshold = 0.05; // m/s and rad/s, sustained
    double sleepDelay = 0.5;           // seconds below threshold to sleep
};

// One simulated body: authored component plus double-precision state.
struct Body {
    BodyId id = kNoBody;
    std::string name;
    PhysicsComponent component;
    Vec3 position{0.0, 0.0, 0.0};
    Quat orientation{1.0, 0.0, 0.0, 0.0};
    Vec3 velocity{0.0, 0.0, 0.0};
    Vec3 angularVelocity{0.0, 0.0, 0.0};
    Vec3 force{0.0, 0.0, 0.0};  // accumulators, cleared by stepping
    Vec3 torque{0.0, 0.0, 0.0};
    bool sleeping = false;

    [[nodiscard]] bool isDynamic() const { return component.type == BodyType::Dynamic; }
    [[nodiscard]] double inverseMass() const {
        return isDynamic() && component.mass > 0.0 ? 1.0 / component.mass : 0.0;
    }
    // Diagonal inertia in body space (solid sphere/box; capsule as a
    // solid cylinder of segment length, caps ignored -- ADR 0009).
    [[nodiscard]] Vec3 localInertia() const;
    [[nodiscard]] glm::dmat3 worldInverseInertia() const;
    [[nodiscard]] Vec3 velocityAtPoint(const Vec3& worldPoint) const {
        return velocity + glm::cross(angularVelocity, worldPoint - position);
    }
    [[nodiscard]] Vec3 aabbHalfExtents() const; // planes: huge box
    [[nodiscard]] Vec3 localToWorld(const Vec3& local) const;
    [[nodiscard]] Vec3 worldToLocal(const Vec3& world) const;
    // Capsule segment endpoints, world space (centre pair otherwise).
    [[nodiscard]] std::pair<Vec3, Vec3> capsuleSegment() const;
};

// --- Joints ---------------------------------------------------------------

enum class JointType {
    Distance,   // |anchorB-anchorA| == restLength, or within limits (rope)
    BallSocket, // anchors coincide, rotation free (pendulum/ragdoll)
    Hinge,      // anchors coincide, rotation free about axis only;
                // angle is zero at creation, limits relative to that.
                // No motor in M8 (documented exclusion).
    Prismatic,  // slider: anchors on axis line, rotation locked,
                // translation free within optional limits, zero at creation
    Spring,     // force element F = -k(d-rest) - c*d', evaluated with
                // gravity each kick so it composes with leapfrog
};

// Authored joint. Anchors/axes are local to each body; kNoBody means the
// world frame (anchor/axis are then world values), so a pendulum can hang
// from a fixed point without a dummy body. Prefer the PhysicsWorld
// add*Joint world-space helpers for authoring; this is the serialisable
// form.
struct JointDefinition {
    JointType type = JointType::Distance;
    BodyId bodyA = kNoBody;
    BodyId bodyB = kNoBody;
    Vec3 anchorA{0.0, 0.0, 0.0};
    Vec3 anchorB{0.0, 0.0, 0.0};
    Vec3 axisA{0.0, 0.0, 1.0}; // Hinge/Prismatic, local to A
    Vec3 axisB{0.0, 0.0, 1.0}; // Hinge/Prismatic, local to B
    double restLength = -1.0;  // Distance/Spring; < 0 = current distance
    bool enableLimits = false;
    double minLimit = 0.0; // hinge rad (continuous, may exceed +-pi) /
                           // prismatic m / distance m
    double maxLimit = 0.0;
    double stiffness = 100.0; // Spring, N/m
    double damping = 1.0;     // Spring, N s/m along the spring
    // Break when the force estimate (|impulse|/dt, spring |F|) exceeds
    // this. Infinity = unbreakable.
    double breakForce = std::numeric_limits<double>::infinity();
    // Baumgarte feedback [0,1]: velocity target includes
    // -baumgarte*error/dt (clamped). Positional projection removes most
    // drift; this keeps velocity consistent with the correction.
    double baumgarte = 0.2;
    std::string name;
};

// Runtime joint state plus measured quantities for editor/diagnostics.
struct Joint {
    JointId id = kNoJoint;
    JointDefinition definition;
    bool broken = false;
    double constraintError = 0.0; // m or rad, largest row error, last step
    double lastImpulse = 0.0;     // N s summed over rows, last step
    double lastForce = 0.0;       // N (spring: |F|)
    double angle = 0.0;           // Hinge angle, rad, CONTINUOUS: unwrapped
                                  // across +-pi, so it counts revolutions
                                  // and limits beyond +-pi work (M10)
    double translation = 0.0;     // Prismatic current translation, m
    double length = 0.0;          // Distance/Spring current length, m
};

// --- Cloth and soft bodies (XPBD) ----------------------------------------
//
// Both are particle systems solved with XPBD (extended position-based
// dynamics): predict positions, project distance/volume constraints with
// a compliance alpha (m/N; 0 = rigid), then derive velocities from the
// position change. Small substeps with one projection pass each are
// stiffer and more stable than few large steps, which is why
// `substeps` defaults high. Coupling to rigid bodies is one-way:
// particles collide with sphere/box/plane/capsule bodies (positional
// push-out + friction), bodies do not feel particle forces. N-body
// gravity does not apply to particles; uniform gravity + wind do.

struct ClothDefinition {
    int columns = 11; // particles across (right direction)
    int rows = 11;    // particles down (down direction)
    double spacing = 0.1;                 // metres between neighbours
    Vec3 origin{0.0, 2.0, 0.0};           // particle (0,0) position
    Vec3 right{1.0, 0.0, 0.0};            // grid axes, normalised internally
    Vec3 down{0.0, -1.0, 0.0};
    double particleMass = 0.01;           // kg each
    // XPBD compliances. Structural ~rigid by default; shear/bend softer
    // so the sheet drapes instead of behaving like a plate.
    double structuralCompliance = 0.0;
    double shearCompliance = 1e-6;
    double bendCompliance = 1e-5;
    double damping = 0.1;        // 1/s velocity damping
    Vec3 windVelocity{0.0, 0.0, 0.0}; // m/s air velocity
    double windDrag = 0.5;       // 1/s: accel = windDrag*(windVel - vel),
                                 // weighted by |normal . windDir| per
                                 // particle (a sheet edge-on to the wind
                                 // barely feels it)
    double thickness = 0.01;     // particle collision radius, m
    double friction = 0.5;       // tangential velocity kept = 1-friction
    int substeps = 10;           // XPBD substeps per world step
    bool selfCollision = false;  // O(n^2) particle separation; off by
                                 // default, fine for small sheets
    std::vector<int> pinnedIndices; // row-major particle indices
    bool pinTopRow = false;         // convenience: pin row 0
    Vec3 initialVelocity{0.0, 0.0, 0.0};
    std::string name;
};

struct ClothStats {
    std::size_t particleCount = 0;
    std::size_t constraintCount = 0;
    std::size_t pinnedCount = 0;
    double maxStretch = 0.0;  // max (length/rest - 1) over structural
    double meanStretch = 0.0; // mean |length/rest - 1|, structural
    double kineticEnergy = 0.0;
    double maxSpeed = 0.0;
};

class Cloth {
public:
    explicit Cloth(ClothDefinition definition);

    // Standalone stepping (PhysicsWorld calls this with its bodies as
    // colliders). Colliders are read-only; sleeping/static/dynamic all
    // act as obstacles at their current transform.
    void step(double dt, const Vec3& gravity, std::span<const Body> colliders);

    [[nodiscard]] const ClothDefinition& definition() const { return definition_; }
    [[nodiscard]] int columns() const { return definition_.columns; }
    [[nodiscard]] int rows() const { return definition_.rows; }
    [[nodiscard]] std::size_t particleCount() const { return positions_.size(); }
    [[nodiscard]] const std::vector<Vec3>& positions() const { return positions_; }
    [[nodiscard]] const std::vector<Vec3>& velocities() const { return velocities_; }
    // Triangle indices into positions(), row-major grid, consistent
    // winding for right x down facing. Build a dynamic mesh from
    // positions()+normals()+indices()+uvs() each frame.
    [[nodiscard]] const std::vector<std::uint32_t>& indices() const { return indices_; }
    [[nodiscard]] const std::vector<Vec2>& uvs() const { return uvs_; }
    // Area-weighted vertex normals, recomputed per call (allocates).
    [[nodiscard]] std::vector<Vec3> normals() const;
    [[nodiscard]] bool pinned(std::size_t index) const;
    void setPinned(std::size_t index, bool pinned);
    void setWind(const Vec3& windVelocity) { definition_.windVelocity = windVelocity; }
    [[nodiscard]] ClothStats stats() const;

private:
    struct Constraint {
        std::uint32_t a = 0;
        std::uint32_t b = 0;
        double restLength = 0.0;
        double compliance = 0.0;
        bool structural = false;
    };
    ClothDefinition definition_;
    std::vector<Vec3> positions_;
    std::vector<Vec3> previous_;
    std::vector<Vec3> velocities_;
    std::vector<double> inverseMasses_;
    std::vector<char> pinned_;
    std::vector<Constraint> constraints_;
    std::vector<std::uint32_t> indices_;
    std::vector<Vec2> uvs_;
};

struct SoftBodyDefinition {
    Vec3 center{0.0, 1.5, 0.0};
    Vec3 size{1.0, 1.0, 1.0}; // full extents of the lattice cube, m
    int resolution = 4;       // particles per axis (>= 2); 4^3 = 64
    double particleMass = 0.05;
    // Lattice distance compliance (edges + face/body diagonals) and the
    // volume (pressure) constraint compliance. Lower = stiffer jelly /
    // stronger volume preservation.
    // NOTE: compliance near zero is unstable here, not just stiff --
    // the lattice is over-constrained and rigid Gauss-Seidel projection
    // amplifies round-off into a growing oscillation (measured: 1e-7
    // explodes in free fall, 1e-6 is calm). Keep >= ~1e-6 at these
    // particle masses/timesteps; lower particle mass needs less.
    double compliance = 2e-6;
    double shearCompliance = 2e-5;
    double pressureCompliance = 2e-7;
    double damping = 0.5;     // 1/s
    double thickness = 0.02;  // particle collision radius, m
    double friction = 0.6;
    int substeps = 10;
    Vec3 initialVelocity{0.0, 0.0, 0.0};
    std::string name;
};

struct SoftBodyStats {
    std::size_t particleCount = 0;
    std::size_t constraintCount = 0;
    double volume = 0.0;      // m^3, from the surface mesh (divergence thm)
    double restVolume = 0.0;
    double volumeRatio = 1.0; // volume / restVolume
    double maxStretch = 0.0;  // max (length/rest - 1) over lattice springs
    double kineticEnergy = 0.0;
    double maxSpeed = 0.0;
    Vec3 centroid{0.0, 0.0, 0.0};
};

// Pressure soft body: a particle lattice (structural + diagonal XPBD
// distance constraints) plus one global volume constraint whose gradient
// is the surface area-weighted normal field -- the discrete form of
// "gas pressure resists volume change". Surface particles form a closed
// triangle mesh (indices()/normals()) for dynamic-mesh rendering; the
// interior particles carry mass and shear stiffness but are not drawn.
class SoftBody {
public:
    explicit SoftBody(SoftBodyDefinition definition);

    void step(double dt, const Vec3& gravity, std::span<const Body> colliders);

    [[nodiscard]] const SoftBodyDefinition& definition() const { return definition_; }
    [[nodiscard]] std::size_t particleCount() const { return positions_.size(); }
    [[nodiscard]] const std::vector<Vec3>& positions() const { return positions_; }
    [[nodiscard]] const std::vector<Vec3>& velocities() const { return velocities_; }
    // Closed surface triangulation; indices address positions() directly
    // (interior particles are simply unreferenced).
    [[nodiscard]] const std::vector<std::uint32_t>& indices() const { return indices_; }
    [[nodiscard]] std::vector<Vec3> normals() const; // per particle, area-weighted
    [[nodiscard]] double volume() const;
    [[nodiscard]] Vec3 centroid() const;
    [[nodiscard]] SoftBodyStats stats() const;

private:
    struct Constraint {
        std::uint32_t a = 0;
        std::uint32_t b = 0;
        double restLength = 0.0;
        double compliance = 0.0;
    };
    SoftBodyDefinition definition_;
    std::vector<Vec3> positions_;
    std::vector<Vec3> previous_;
    std::vector<Vec3> velocities_;
    std::vector<double> inverseMasses_;
    std::vector<Constraint> constraints_;
    std::vector<std::uint32_t> indices_; // surface triangles
    double restVolume_ = 0.0;
};

// --- Authored scene components (M8 part 2) --------------------------------
// Plain data on Entity, following PhysicsComponent: the serializer writes
// them, the editor inspector edits them, and ScenePhysics turns them into
// runtime joints/cloth/soft bodies at Play. Simulation state never lives
// here, so the authored scene survives Play untouched (snapshot isolation).

// One authored joint. The owning entity is body A; `target` names body B.
// An empty target means the world frame (a pendulum anchor needs no dummy
// body). targetEntity is the editor's stable id reference; serialization
// writes the name (ids do not survive a save/load), and the bridge prefers
// a live id, then falls back to the name. Anchors/axes are local to each
// body (world values when that side is the world frame).
struct JointComponent {
    JointType type = JointType::BallSocket;
    std::string target;                  // entity name; empty = world
    std::uint64_t targetEntity = 0;      // entity id; 0 = resolve by name
    Vec3 anchor{0.0, 0.0, 0.0};          // local to the owning body
    Vec3 targetAnchor{0.0, 0.0, 0.0};    // local to target (world if none)
    Vec3 axis{0.0, 0.0, 1.0};            // Hinge/Prismatic, local to owner
    Vec3 targetAxis{0.0, 0.0, 1.0};      // Hinge/Prismatic, local to target
    double restLength = -1.0;            // Distance/Spring; < 0 = at Play
    bool enableLimits = false;
    double minLimit = 0.0;               // hinge rad / prismatic+distance m
    double maxLimit = 0.0;
    double stiffness = 100.0;            // Spring, N/m
    double damping = 1.0;                // Spring, N s/m
    double breakForce = std::numeric_limits<double>::infinity();
    double baumgarte = 0.2;
};

// Authored cloth. The entity transform places it: position is particle
// (0,0) (top-left by convention), rotation maps local +X to the grid's
// right direction and local -Y to its down direction, so an unrotated
// cloth hangs in the XY plane facing +Z. definition.origin/right/down are
// overwritten from the transform at Play; everything else is authored.
// Keep cloth entities at the scene root: at Play the bridge writes world
// particle positions into a dynamic mesh and resets the runtime entity
// transform to identity.
struct ClothComponent {
    ClothDefinition definition;
};

// Authored soft body. The entity position is the lattice centre at Play
// (definition.center is overwritten from the transform; entity scale
// multiplies definition.size). Root-level, like cloth.
struct SoftBodyComponent {
    SoftBodyDefinition definition;
};

struct Diagnostics {
    double kineticEnergy = 0.0;    // rigid bodies, translational+rotational
    double potentialEnergy = 0.0;  // uniform field + softened N-body
    double totalEnergy = 0.0;
    Vec3 momentum{0.0, 0.0, 0.0};        // kg m/s, dynamic bodies
    Vec3 angularMomentum{0.0, 0.0, 0.0}; // about the origin
    std::size_t bodyCount = 0;
    std::size_t dynamicCount = 0;
    std::size_t sleepingCount = 0;
    std::size_t contactCount = 0;   // contacts resolved in the last step
    std::size_t broadphasePairs = 0;
    // M8: joints and deformables.
    std::size_t jointCount = 0;
    std::size_t brokenJointCount = 0;
    double maxConstraintError = 0.0;  // largest joint row error, last step
    double meanConstraintError = 0.0; // mean over unbroken hard joints
    int solverIterationsUsed = 0;     // velocity loop count, last step
    std::size_t ccdClampCount = 0;    // swept hits clamped, last step
    std::vector<ClothStats> cloth;         // one per cloth, add order
    std::vector<SoftBodyStats> softBodies; // one per soft body
    double simulatedTime = 0.0;
    std::uint64_t stepCount = 0;
};

// A deterministic, fixed-timestep physics world.
//
// Determinism contract: bodies/joints/cloths are stepped in insertion
// order, broadphase pairs are sorted, warm-start cache is an ordered
// map, and no hash-container iteration order reaches the solver -- the
// same initial state and step count always produce bit-identical
// results, independent of frame rate (advance() only decides how many
// fixed steps run).
class PhysicsWorld {
public:
    PhysicsSettings settings;

    BodyId addBody(PhysicsComponent component, Vec3 position,
                   Quat orientation = Quat{1.0, 0.0, 0.0, 0.0},
                   std::string name = {});
    [[nodiscard]] Body* find(BodyId id);
    [[nodiscard]] const Body* find(BodyId id) const;
    [[nodiscard]] const std::vector<Body>& bodies() const { return bodies_; }
    [[nodiscard]] std::size_t size() const { return bodies_.size(); }
    void clear(); // bodies, joints, cloth, soft bodies, caches, clocks

    void applyForce(BodyId id, const Vec3& force);
    void applyForceAtPoint(BodyId id, const Vec3& force, const Vec3& worldPoint);
    void applyTorque(BodyId id, const Vec3& torque);
    void applyImpulse(BodyId id, const Vec3& impulse, const Vec3& worldPoint);
    void wake(BodyId id);

    // --- Joints. Generic form takes local anchors/axes; the helpers
    // take world-space anchors/axes at the current configuration and
    // convert. Either body may be kNoBody (world frame). Returns
    // kNoJoint if a named body does not exist or both are kNoBody.
    JointId addJoint(JointDefinition definition);
    JointId addDistanceJoint(BodyId a, BodyId b, const Vec3& worldAnchorA,
                             const Vec3& worldAnchorB, double restLength = -1.0);
    JointId addBallSocketJoint(BodyId a, BodyId b, const Vec3& worldAnchor);
    JointId addHingeJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                          const Vec3& worldAxis);
    JointId addHingeJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                          const Vec3& worldAxis, double minAngle, double maxAngle);
    JointId addPrismaticJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                              const Vec3& worldAxis);
    JointId addPrismaticJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                              const Vec3& worldAxis, double minTranslation,
                              double maxTranslation);
    JointId addSpringJoint(BodyId a, BodyId b, const Vec3& worldAnchorA,
                           const Vec3& worldAnchorB, double stiffness,
                           double damping, double restLength = -1.0);
    [[nodiscard]] Joint* findJoint(JointId id);
    [[nodiscard]] const Joint* findJoint(JointId id) const;
    [[nodiscard]] const std::vector<Joint>& joints() const { return joints_; }
    bool removeJoint(JointId id);
    void breakJoint(JointId id); // manual break; wakes both bodies

    // --- Deformables, stepped inside step() after rigid bodies, using
    // the bodies as one-way colliders. Ids are stable; pointers from
    // findCloth/findSoftBody may be invalidated by later adds.
    ClothId addCloth(ClothDefinition definition);
    SoftBodyId addSoftBody(SoftBodyDefinition definition);
    [[nodiscard]] Cloth* findCloth(ClothId id);
    [[nodiscard]] const Cloth* findCloth(ClothId id) const;
    [[nodiscard]] SoftBody* findSoftBody(SoftBodyId id);
    [[nodiscard]] const SoftBody* findSoftBody(SoftBodyId id) const;
    [[nodiscard]] const std::vector<Cloth>& cloths() const { return cloths_; }
    [[nodiscard]] const std::vector<SoftBody>& softBodies() const { return softBodies_; }

    void step(double dt); // exactly one fixed step (dt > 0)
    int advance(double frameSeconds); // accumulator form; honours pause
    void setPaused(bool paused) { paused_ = paused; }
    [[nodiscard]] bool paused() const { return paused_; }
    void requestSingleStep() { singleStep_ = true; }
    [[nodiscard]] double accumulatorAlpha() const; // [0,1) toward next step

    [[nodiscard]] Diagnostics diagnostics() const;

private:
    struct Contact {
        std::size_t a = 0;
        std::size_t b = 0;
        Vec3 normal{0.0, 1.0, 0.0}; // from a toward b
        Vec3 point{0.0, 0.0, 0.0};
        double penetration = 0.0;   // negative = speculative gap
        double restitution = 0.0;
        double friction = 0.0;
        std::uint32_t feature = 0;  // warm-start identity within the pair
        double normalImpulse = 0.0; // accumulated, clamped >= 0
        Vec3 tangentImpulse{0.0, 0.0, 0.0}; // accumulated friction vector
        double velocityBias = 0.0;  // target normal velocity
    };

    // One scalar constraint row: J*v = targetVelocity, impulse along
    // `direction` applied -A/+B (at the anchors for linear rows, as a
    // torque impulse for angular rows). Inequality rows (limits) clamp
    // the accumulated impulse to <= 0 by construction of their sign.
    struct JointRow {
        std::size_t joint = 0;
        int a = -1; // body index, -1 = world frame
        int b = -1;
        bool angular = false;
        bool inequality = false;
        Vec3 direction{0.0, 1.0, 0.0};
        Vec3 pointA{0.0, 0.0, 0.0};
        Vec3 pointB{0.0, 0.0, 0.0};
        double error = 0.0;          // C, current constraint error
        double targetVelocity = 0.0; // Baumgarte/speculative bias
        double accumulated = 0.0;
        int slot = 0; // warm-start slot in the joint's runtime state
    };

    struct JointRuntime {
        int a = -1;
        int b = -1;
        Vec3 referenceA{1.0, 0.0, 0.0}; // hinge zero-angle direction, local
        Vec3 referenceB{1.0, 0.0, 0.0};
        Quat relativeOrientation{1.0, 0.0, 0.0, 0.0}; // prismatic lock
        double translationOrigin = 0.0;               // prismatic s at creation
        double hingeWrappedAngle = 0.0; // last atan2 result in (-pi, pi]
        double hingeContinuousAngle = 0.0; // unwrapped hinge angle
        bool hingeAngleInitialized = false;
        std::array<double, 8> warm{};                 // per-slot impulses
    };

    void computeAccelerations(std::vector<Vec3>& linear,
                              std::vector<Vec3>& angular) const;
    void kick(double dt, const std::vector<Vec3>& linear,
              const std::vector<Vec3>& angular);
    void drift(double dt);
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> broadphase() const;
    void detectContacts(const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
                        double dt, std::vector<Contact>& contacts);
    void applyCcd(const std::vector<Vec3>& previousPositions);
    void buildJointRows(double dt, std::vector<JointRow>& rows);
    void solveVelocity(std::vector<Contact>& contacts, std::vector<JointRow>& rows,
                       double dt);
    void solvePositions(std::vector<Contact>& contacts, double dt);
    void updateJointMeasurements(double dt);
    void updateSleep(double dt);
    [[nodiscard]] double effectiveInverseMass(const Body& body) const;
    [[nodiscard]] glm::dmat3 effectiveInverseInertia(const Body& body) const;
    [[nodiscard]] int bodyIndex(BodyId id) const; // -1 world, -2 missing
    [[nodiscard]] Vec3 anchorWorld(int index, const Vec3& local) const;
    [[nodiscard]] Vec3 axisWorld(int index, const Vec3& local) const;

    std::vector<Body> bodies_;
    std::vector<Joint> joints_;
    std::vector<JointRuntime> jointRuntime_; // parallel to joints_
    std::vector<Cloth> cloths_;
    std::vector<SoftBody> softBodies_;
    BodyId nextId_ = 1;
    JointId nextJointId_ = 1;
    ClothId nextClothId_ = 1;
    SoftBodyId nextSoftBodyId_ = 1;
    std::vector<ClothId> clothIds_;       // parallel to cloths_
    std::vector<SoftBodyId> softBodyIds_; // parallel to softBodies_
    // Warm-start cache: (bodyA id, bodyB id, feature) -> impulses.
    // Ordered map: iteration order never reaches the solver anyway
    // (lookups only), but determinism is free here.
    std::map<std::tuple<BodyId, BodyId, std::uint32_t>,
             std::pair<double, Vec3>>
        contactCache_;
    double accumulator_ = 0.0;
    double simulatedTime_ = 0.0;
    std::uint64_t stepCount_ = 0;
    bool paused_ = false;
    bool singleStep_ = false;
    std::size_t lastContactCount_ = 0;
    std::size_t lastBroadphasePairs_ = 0;
    std::size_t lastCcdClamps_ = 0;
    int lastSolverIterations_ = 0;
    std::vector<double> sleepTimers_;
};

} // namespace nebula::physics
