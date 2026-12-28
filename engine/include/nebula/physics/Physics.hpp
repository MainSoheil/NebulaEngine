#pragma once

// Nebula physics foundation (M7).
//
// This module is deliberately independent of Vulkan, SDL and ImGui: it can
// run in a unit test, a headless simulation, or behind the editor's
// edit/play snapshot without a graphics context. Body state is double
// precision; float appears only when the scene bridge writes render
// transforms (see PhysicsScene.hpp). Simulation data never references
// meshes, materials or entities -- the bridge maps between the two.

#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/vec3.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nebula::physics {

using Vec3 = glm::dvec3;
using Quat = glm::dquat;
using BodyId = std::uint32_t;
inline constexpr BodyId kNoBody = 0;

enum class BodyType {
    Dynamic,   // integrated, responds to forces and impulses
    Kinematic, // moves with its authored velocity, infinite mass in contacts
    Static,    // never moves, infinite mass in contacts
};

enum class ShapeType {
    Sphere, // radius
    Box,    // halfExtents
    Plane,  // infinite half-space; normal = orientation * planeNormal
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
    double radius = 0.5;                  // Sphere, metres
    Vec3 halfExtents{0.5, 0.5, 0.5};      // Box, metres
    Vec3 planeNormal{0.0, 1.0, 0.0};      // Plane, local space
    double restitution = 0.4;             // bounciness, [0, 1]
    double friction = 0.6;                // Coulomb coefficient, >= 0
    double gravityScale = 1.0;            // multiplier on uniform gravity
    double linearDamping = 0.0;           // 1/s exponential damping
    double angularDamping = 0.0;          // 1/s
    Vec3 initialVelocity{0.0, 0.0, 0.0};  // m/s, world space, at Play
    Vec3 initialAngularVelocity{0.0, 0.0, 0.0}; // rad/s, world space
    bool collide = true;                  // false = gravity/particles only
    bool allowSleep = true;
};

struct PhysicsSettings {
    // Uniform gravity field (m/s^2). Set to zero for pure N-body scenes.
    Vec3 gravity{0.0, -9.81, 0.0};
    // Pairwise Newtonian gravity between dynamic/kinematic bodies.
    bool nBodyGravity = false;
    double gravitationalConstant = 1.0; // G; 1 in normalised orbit units
    // Softening length squared (m^2) in the N-body denominator
    // (r^2 + softening^2)^(3/2). Prevents singular forces on close
    // passes at the cost of slightly wrong physics inside ~softening.
    // A named, disclosed modelling parameter -- never a magic constant.
    double softeningSquared = 0.0004;
    Integrator integrator = Integrator::LeapfrogKdk;
    double fixedDt = 1.0 / 120.0;      // seconds per simulation step
    double maxFrameTime = 0.25;        // accumulator clamp (spiral guard)
    int maxStepsPerAdvance = 32;       // catch-up clamp
    int solverIterations = 8;          // sequential-impulse iterations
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
    // Force/torque accumulators for the next step. applyForce() adds;
    // stepping clears them. Gravity is computed internally each step and
    // is not stored here.
    Vec3 force{0.0, 0.0, 0.0};
    Vec3 torque{0.0, 0.0, 0.0};
    bool sleeping = false;

    [[nodiscard]] bool isDynamic() const { return component.type == BodyType::Dynamic; }
    [[nodiscard]] double inverseMass() const {
        return isDynamic() && component.mass > 0.0 ? 1.0 / component.mass : 0.0;
    }
    // Diagonal inertia tensor in body space (solid sphere / solid box).
    [[nodiscard]] Vec3 localInertia() const;
    [[nodiscard]] glm::dmat3 worldInverseInertia() const;
    [[nodiscard]] Vec3 velocityAtPoint(const Vec3& worldPoint) const {
        return velocity + glm::cross(angularVelocity, worldPoint - position);
    }
    // World-space AABB half extents (planes report a huge box).
    [[nodiscard]] Vec3 aabbHalfExtents() const;
};

struct Diagnostics {
    double kineticEnergy = 0.0;    // translational + rotational, joules
    double potentialEnergy = 0.0;  // uniform field + softened N-body
    double totalEnergy = 0.0;
    Vec3 momentum{0.0, 0.0, 0.0};        // kg m/s, dynamic bodies
    Vec3 angularMomentum{0.0, 0.0, 0.0}; // about the origin
    std::size_t bodyCount = 0;
    std::size_t dynamicCount = 0;
    std::size_t sleepingCount = 0;
    std::size_t contactCount = 0;   // contacts resolved in the last step
    std::size_t broadphasePairs = 0; // candidate pairs in the last step
    double simulatedTime = 0.0;
    std::uint64_t stepCount = 0;
};

// A deterministic, fixed-timestep physics world.
//
// Determinism contract: bodies are stepped in insertion order, broadphase
// pairs are sorted, and no hash-container iteration order reaches the
// solver -- the same initial state and step count always produce bit-
// identical results, independent of frame rate (advance() only decides
// how many fixed steps run).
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
    void clear();

    void applyForce(BodyId id, const Vec3& force);
    void applyForceAtPoint(BodyId id, const Vec3& force, const Vec3& worldPoint);
    void applyTorque(BodyId id, const Vec3& torque);
    void applyImpulse(BodyId id, const Vec3& impulse, const Vec3& worldPoint);
    void wake(BodyId id);

    // Advance exactly one fixed step of dt seconds (dt > 0). This is the
    // primitive everything else is built on; tests call it directly.
    void step(double dt);
    // Advance by real elapsed time: accumulate, clamp catch-up, run whole
    // fixed steps of settings.fixedDt. Returns the number of steps run.
    // Honours pause()/requestSingleStep().
    int advance(double frameSeconds);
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
        double penetration = 0.0;
        double restitution = 0.0;
        double friction = 0.0;
        double normalImpulse = 0.0;  // accumulated, for clamping
        double tangentImpulse = 0.0; // accumulated magnitude along tangent
        Vec3 tangent{0.0, 0.0, 0.0};
        double velocityBias = 0.0;   // restitution target normal velocity
    };

    void computeAccelerations(std::vector<Vec3>& linear,
                              std::vector<Vec3>& angular) const;
    void kick(double dt, const std::vector<Vec3>& linear,
              const std::vector<Vec3>& angular);
    void drift(double dt);
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> broadphase() const;
    void detectContacts(const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
                        std::vector<Contact>& contacts);
    void solveContacts(std::vector<Contact>& contacts, double dt);
    void updateSleep(double dt);
    [[nodiscard]] double effectiveInverseMass(const Body& body) const;
    [[nodiscard]] glm::dmat3 effectiveInverseInertia(const Body& body) const;

    std::vector<Body> bodies_;
    BodyId nextId_ = 1;
    double accumulator_ = 0.0;
    double simulatedTime_ = 0.0;
    std::uint64_t stepCount_ = 0;
    bool paused_ = false;
    bool singleStep_ = false;
    std::size_t lastContactCount_ = 0;
    std::size_t lastBroadphasePairs_ = 0;
    std::vector<double> sleepTimers_;
};

} // namespace nebula::physics
