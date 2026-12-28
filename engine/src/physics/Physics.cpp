#include "nebula/physics/Physics.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace nebula::physics {
namespace {

constexpr double kEpsilon = 1e-12;

Vec3 normalizedOr(const Vec3& value, const Vec3& fallback) {
    const double length = glm::length(value);
    return length > kEpsilon ? value / length : fallback;
}

glm::dmat3 rotationMatrix(const Quat& orientation) {
    return glm::dmat3{glm::mat4_cast(glm::normalize(orientation))};
}

// Any unit vector perpendicular to `axis` (assumed unit), chosen
// deterministically from the smallest component.
Vec3 anyPerpendicular(const Vec3& axis) {
    const Vec3 helper = std::abs(axis.x) < 0.9 ? Vec3{1.0, 0.0, 0.0}
                                               : Vec3{0.0, 1.0, 0.0};
    return glm::normalize(glm::cross(axis, helper));
}

void orthonormalBasis(const Vec3& axis, Vec3& tangent1, Vec3& tangent2) {
    tangent1 = anyPerpendicular(axis);
    tangent2 = glm::cross(axis, tangent1);
}

double wrapAngle(double angle) {
    while (angle > std::numbers::pi) angle -= 2.0 * std::numbers::pi;
    while (angle <= -std::numbers::pi) angle += 2.0 * std::numbers::pi;
    return angle;
}

// Closest points between segments p1-q1 and p2-q2 (Ericson, RTCD 5.1.9).
// Returns squared distance; s/t are the segment parameters.
double segmentSegmentClosest(const Vec3& p1, const Vec3& q1, const Vec3& p2,
                             const Vec3& q2, double& s, double& t) {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const double a = glm::dot(d1, d1);
    const double e = glm::dot(d2, d2);
    const double f = glm::dot(d2, r);
    if (a <= kEpsilon && e <= kEpsilon) {
        s = 0.0;
        t = 0.0;
        return glm::dot(r, r);
    }
    if (a <= kEpsilon) {
        s = 0.0;
        t = std::clamp(f / e, 0.0, 1.0);
    } else {
        const double c = glm::dot(d1, r);
        if (e <= kEpsilon) {
            t = 0.0;
            s = std::clamp(-c / a, 0.0, 1.0);
        } else {
            const double b = glm::dot(d1, d2);
            const double denom = a * e - b * b;
            s = denom > kEpsilon ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = std::clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = std::clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    const Vec3 delta = (p1 + d1 * s) - (p2 + d2 * t);
    return glm::dot(delta, delta);
}

Vec3 closestPointOnSegment(const Vec3& point, const Vec3& a, const Vec3& b,
                           double* parameter = nullptr) {
    const Vec3 ab = b - a;
    const double lengthSquared = glm::dot(ab, ab);
    const double t = lengthSquared > kEpsilon
                         ? std::clamp(glm::dot(point - a, ab) / lengthSquared, 0.0, 1.0)
                         : 0.0;
    if (parameter) *parameter = t;
    return a + ab * t;
}

} // namespace

Vec3 Body::localInertia() const {
    const double m = std::max(component.mass, 0.0);
    switch (component.shape) {
    case ShapeType::Sphere: {
        const double i = 0.4 * m * component.radius * component.radius;
        return {i, i, i};
    }
    case ShapeType::Box: {
        const Vec3 h = component.halfExtents;
        // Solid box, full extents 2h: I = m/3 * (h_j^2 + h_k^2).
        return {m / 3.0 * (h.y * h.y + h.z * h.z),
                m / 3.0 * (h.x * h.x + h.z * h.z),
                m / 3.0 * (h.x * h.x + h.y * h.y)};
    }
    case ShapeType::Capsule: {
        // Solid cylinder approximation (segment length 2h, radius r);
        // the hemispherical caps are ignored. Exact enough for a
        // character-controller-style capsule; a tumbling capsule's
        // precession rate is off by a few percent (ADR 0009).
        const double r = component.radius;
        const double h = component.capsuleHalfHeight;
        const double axial = 0.5 * m * r * r;
        const double transverse = m * (3.0 * r * r + 4.0 * h * h) / 12.0;
        return {transverse, axial, transverse};
    }
    case ShapeType::Plane:
        return {0.0, 0.0, 0.0};
    }
    return {0.0, 0.0, 0.0};
}

glm::dmat3 Body::worldInverseInertia() const {
    if (!isDynamic()) return glm::dmat3{0.0};
    const Vec3 inertia = localInertia();
    glm::dmat3 inverseLocal{0.0};
    for (int i = 0; i < 3; ++i)
        inverseLocal[i][i] = inertia[i] > kEpsilon ? 1.0 / inertia[i] : 0.0;
    const glm::dmat3 rotation = rotationMatrix(orientation);
    return rotation * inverseLocal * glm::transpose(rotation);
}

Vec3 Body::aabbHalfExtents() const {
    switch (component.shape) {
    case ShapeType::Sphere:
        return Vec3{component.radius};
    case ShapeType::Capsule: {
        const auto [a, b] = capsuleSegment();
        Vec3 extents{0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i)
            extents[i] = std::max(std::abs(a[i] - position[i]),
                                  std::abs(b[i] - position[i])) +
                         component.radius;
        return extents;
    }
    case ShapeType::Box: {
        const glm::dmat3 rotation = rotationMatrix(orientation);
        Vec3 extents{0.0, 0.0, 0.0};
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                extents[row] += std::abs(rotation[col][row]) * component.halfExtents[col];
        return extents;
    }
    case ShapeType::Plane:
        return Vec3{1e9, 1e9, 1e9};
    }
    return Vec3{0.0, 0.0, 0.0};
}

Vec3 Body::localToWorld(const Vec3& local) const {
    return position + rotationMatrix(orientation) * local;
}

Vec3 Body::worldToLocal(const Vec3& world) const {
    return glm::transpose(rotationMatrix(orientation)) * (world - position);
}

std::pair<Vec3, Vec3> Body::capsuleSegment() const {
    if (component.shape != ShapeType::Capsule) return {position, position};
    const Vec3 axis = rotationMatrix(orientation) *
                      Vec3{0.0, component.capsuleHalfHeight, 0.0};
    return {position - axis, position + axis};
}

BodyId PhysicsWorld::addBody(PhysicsComponent component, Vec3 position, Quat orientation,
                             std::string name) {
    Body body;
    body.id = nextId_++;
    body.name = std::move(name);
    body.component = component;
    body.position = position;
    body.orientation = glm::normalize(orientation);
    body.velocity = component.initialVelocity;
    body.angularVelocity = component.initialAngularVelocity;
    bodies_.push_back(std::move(body));
    sleepTimers_.push_back(0.0);
    return bodies_.back().id;
}

Body* PhysicsWorld::find(BodyId id) {
    for (Body& body : bodies_)
        if (body.id == id) return &body;
    return nullptr;
}

const Body* PhysicsWorld::find(BodyId id) const {
    for (const Body& body : bodies_)
        if (body.id == id) return &body;
    return nullptr;
}

void PhysicsWorld::clear() {
    bodies_.clear();
    joints_.clear();
    jointRuntime_.clear();
    cloths_.clear();
    softBodies_.clear();
    clothIds_.clear();
    softBodyIds_.clear();
    contactCache_.clear();
    sleepTimers_.clear();
    nextId_ = 1;
    nextJointId_ = 1;
    nextClothId_ = 1;
    nextSoftBodyId_ = 1;
    accumulator_ = 0.0;
    simulatedTime_ = 0.0;
    stepCount_ = 0;
    lastContactCount_ = 0;
    lastBroadphasePairs_ = 0;
    lastCcdClamps_ = 0;
    lastSolverIterations_ = 0;
}

void PhysicsWorld::wake(BodyId id) {
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (bodies_[i].id != id) continue;
        bodies_[i].sleeping = false;
        sleepTimers_[i] = 0.0;
        return;
    }
}

void PhysicsWorld::applyForce(BodyId id, const Vec3& force) {
    if (Body* body = find(id)) {
        wake(id);
        body->force += force;
    }
}

void PhysicsWorld::applyTorque(BodyId id, const Vec3& torque) {
    if (Body* body = find(id)) {
        wake(id);
        body->torque += torque;
    }
}

void PhysicsWorld::applyForceAtPoint(BodyId id, const Vec3& force, const Vec3& worldPoint) {
    if (Body* body = find(id)) {
        wake(id);
        body->force += force;
        body->torque += glm::cross(worldPoint - body->position, force);
    }
}

void PhysicsWorld::applyImpulse(BodyId id, const Vec3& impulse, const Vec3& worldPoint) {
    Body* body = find(id);
    if (!body || !body->isDynamic()) return;
    wake(id);
    body->velocity += impulse * body->inverseMass();
    body->angularVelocity +=
        body->worldInverseInertia() * glm::cross(worldPoint - body->position, impulse);
}

double PhysicsWorld::effectiveInverseMass(const Body& body) const {
    // Sleeping bodies act as static until woken by an approaching contact
    // or an explicit force/impulse; that is what makes piles settle.
    return body.sleeping ? 0.0 : body.inverseMass();
}

glm::dmat3 PhysicsWorld::effectiveInverseInertia(const Body& body) const {
    return body.sleeping ? glm::dmat3{0.0} : body.worldInverseInertia();
}

int PhysicsWorld::bodyIndex(BodyId id) const {
    if (id == kNoBody) return -1;
    for (std::size_t i = 0; i < bodies_.size(); ++i)
        if (bodies_[i].id == id) return static_cast<int>(i);
    return -2;
}

Vec3 PhysicsWorld::anchorWorld(int index, const Vec3& local) const {
    if (index < 0) return local; // world frame: anchor is already world
    return bodies_[static_cast<std::size_t>(index)].localToWorld(local);
}

Vec3 PhysicsWorld::axisWorld(int index, const Vec3& local) const {
    if (index < 0) return normalizedOr(local, {0.0, 0.0, 1.0});
    const Body& body = bodies_[static_cast<std::size_t>(index)];
    return normalizedOr(rotationMatrix(body.orientation) * local, {0.0, 0.0, 1.0});
}

// --- Joint authoring ------------------------------------------------------

JointId PhysicsWorld::addJoint(JointDefinition definition) {
    const int a = bodyIndex(definition.bodyA);
    const int b = bodyIndex(definition.bodyB);
    if (a == -2 || b == -2 || (a < 0 && b < 0)) return kNoJoint;
    definition.axisA = normalizedOr(definition.axisA, {0.0, 0.0, 1.0});
    definition.axisB = normalizedOr(definition.axisB, {0.0, 0.0, 1.0});
    const Vec3 anchorA = anchorWorld(a, definition.anchorA);
    const Vec3 anchorB = anchorWorld(b, definition.anchorB);
    if (definition.restLength < 0.0)
        definition.restLength = glm::length(anchorB - anchorA);

    JointRuntime runtime;
    runtime.a = a;
    runtime.b = b;
    runtime.warm.fill(0.0);
    // Hinge zero: one shared world reference direction perpendicular to
    // the axis, stored in each body's local frame.
    const Vec3 axis = normalizedOr(axisWorld(a, definition.axisA) +
                                       axisWorld(b, definition.axisB),
                                   axisWorld(b, definition.axisB));
    const Vec3 reference = anyPerpendicular(axis);
    runtime.referenceA =
        a < 0 ? reference
              : glm::transpose(rotationMatrix(
                    bodies_[static_cast<std::size_t>(a)].orientation)) *
                    reference;
    runtime.referenceB =
        b < 0 ? reference
              : glm::transpose(rotationMatrix(
                    bodies_[static_cast<std::size_t>(b)].orientation)) *
                    reference;
    // Prismatic: relative orientation and axis translation at creation.
    const Quat qa = a < 0 ? Quat{1.0, 0.0, 0.0, 0.0}
                          : bodies_[static_cast<std::size_t>(a)].orientation;
    const Quat qb = b < 0 ? Quat{1.0, 0.0, 0.0, 0.0}
                          : bodies_[static_cast<std::size_t>(b)].orientation;
    runtime.relativeOrientation = glm::normalize(qb * glm::conjugate(qa));
    runtime.translationOrigin = glm::dot(anchorB - anchorA, axis);

    Joint joint;
    joint.id = nextJointId_++;
    joint.definition = std::move(definition);
    joint.length = glm::length(anchorB - anchorA);
    joints_.push_back(std::move(joint));
    jointRuntime_.push_back(runtime);
    if (a >= 0) wake(bodies_[static_cast<std::size_t>(a)].id);
    if (b >= 0) wake(bodies_[static_cast<std::size_t>(b)].id);
    return joints_.back().id;
}

namespace {
// World anchor/axis -> local, given the body (or world frame).
Vec3 toLocalAnchor(const PhysicsWorld& world, BodyId id, const Vec3& worldPoint) {
    const Body* body = world.find(id);
    return body ? body->worldToLocal(worldPoint) : worldPoint;
}
Vec3 toLocalAxis(const PhysicsWorld& world, BodyId id, const Vec3& worldAxis) {
    const Body* body = world.find(id);
    if (!body) return worldAxis;
    return glm::transpose(rotationMatrix(body->orientation)) * worldAxis;
}
} // namespace

JointId PhysicsWorld::addDistanceJoint(BodyId a, BodyId b, const Vec3& worldAnchorA,
                                       const Vec3& worldAnchorB, double restLength) {
    JointDefinition definition;
    definition.type = JointType::Distance;
    definition.bodyA = a;
    definition.bodyB = b;
    definition.anchorA = toLocalAnchor(*this, a, worldAnchorA);
    definition.anchorB = toLocalAnchor(*this, b, worldAnchorB);
    definition.restLength = restLength;
    return addJoint(std::move(definition));
}

JointId PhysicsWorld::addBallSocketJoint(BodyId a, BodyId b, const Vec3& worldAnchor) {
    JointDefinition definition;
    definition.type = JointType::BallSocket;
    definition.bodyA = a;
    definition.bodyB = b;
    definition.anchorA = toLocalAnchor(*this, a, worldAnchor);
    definition.anchorB = toLocalAnchor(*this, b, worldAnchor);
    return addJoint(std::move(definition));
}

JointId PhysicsWorld::addHingeJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                                    const Vec3& worldAxis) {
    JointDefinition definition;
    definition.type = JointType::Hinge;
    definition.bodyA = a;
    definition.bodyB = b;
    definition.anchorA = toLocalAnchor(*this, a, worldAnchor);
    definition.anchorB = toLocalAnchor(*this, b, worldAnchor);
    definition.axisA = toLocalAxis(*this, a, worldAxis);
    definition.axisB = toLocalAxis(*this, b, worldAxis);
    return addJoint(std::move(definition));
}

JointId PhysicsWorld::addHingeJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                                    const Vec3& worldAxis, double minAngle,
                                    double maxAngle) {
    const JointId id = addHingeJoint(a, b, worldAnchor, worldAxis);
    if (Joint* joint = findJoint(id)) {
        joint->definition.enableLimits = true;
        joint->definition.minLimit = minAngle;
        joint->definition.maxLimit = maxAngle;
    }
    return id;
}

JointId PhysicsWorld::addPrismaticJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                                        const Vec3& worldAxis) {
    JointDefinition definition;
    definition.type = JointType::Prismatic;
    definition.bodyA = a;
    definition.bodyB = b;
    definition.anchorA = toLocalAnchor(*this, a, worldAnchor);
    definition.anchorB = toLocalAnchor(*this, b, worldAnchor);
    definition.axisA = toLocalAxis(*this, a, worldAxis);
    definition.axisB = toLocalAxis(*this, b, worldAxis);
    return addJoint(std::move(definition));
}

JointId PhysicsWorld::addPrismaticJoint(BodyId a, BodyId b, const Vec3& worldAnchor,
                                        const Vec3& worldAxis, double minTranslation,
                                        double maxTranslation) {
    const JointId id = addPrismaticJoint(a, b, worldAnchor, worldAxis);
    if (Joint* joint = findJoint(id)) {
        joint->definition.enableLimits = true;
        joint->definition.minLimit = minTranslation;
        joint->definition.maxLimit = maxTranslation;
    }
    return id;
}

JointId PhysicsWorld::addSpringJoint(BodyId a, BodyId b, const Vec3& worldAnchorA,
                                     const Vec3& worldAnchorB, double stiffness,
                                     double damping, double restLength) {
    JointDefinition definition;
    definition.type = JointType::Spring;
    definition.bodyA = a;
    definition.bodyB = b;
    definition.anchorA = toLocalAnchor(*this, a, worldAnchorA);
    definition.anchorB = toLocalAnchor(*this, b, worldAnchorB);
    definition.stiffness = stiffness;
    definition.damping = damping;
    definition.restLength = restLength;
    return addJoint(std::move(definition));
}

Joint* PhysicsWorld::findJoint(JointId id) {
    for (Joint& joint : joints_)
        if (joint.id == id) return &joint;
    return nullptr;
}

const Joint* PhysicsWorld::findJoint(JointId id) const {
    for (const Joint& joint : joints_)
        if (joint.id == id) return &joint;
    return nullptr;
}

bool PhysicsWorld::removeJoint(JointId id) {
    for (std::size_t i = 0; i < joints_.size(); ++i) {
        if (joints_[i].id != id) continue;
        joints_.erase(joints_.begin() + static_cast<std::ptrdiff_t>(i));
        jointRuntime_.erase(jointRuntime_.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
    }
    return false;
}

void PhysicsWorld::breakJoint(JointId id) {
    Joint* joint = findJoint(id);
    if (!joint || joint->broken) return;
    joint->broken = true;
    if (joint->definition.bodyA != kNoBody) wake(joint->definition.bodyA);
    if (joint->definition.bodyB != kNoBody) wake(joint->definition.bodyB);
}

// --- Forces / integration -------------------------------------------------

void PhysicsWorld::computeAccelerations(std::vector<Vec3>& linear,
                                        std::vector<Vec3>& angular) const {
    const std::size_t count = bodies_.size();
    linear.assign(count, Vec3{0.0, 0.0, 0.0});
    angular.assign(count, Vec3{0.0, 0.0, 0.0});
    for (std::size_t i = 0; i < count; ++i) {
        const Body& body = bodies_[i];
        if (!body.isDynamic() || body.sleeping) continue;
        linear[i] += settings.gravity * body.component.gravityScale;
        linear[i] += body.force * body.inverseMass();
        // alpha = I^-1 (tau - omega x (I omega)); the gyroscopic term is
        // what makes a tumbling box precess instead of spinning flatly.
        const glm::dmat3 inverseInertia = body.worldInverseInertia();
        const glm::dmat3 rotation = rotationMatrix(body.orientation);
        const Vec3 inertia = body.localInertia();
        glm::dmat3 localInertia{0.0};
        for (int axis = 0; axis < 3; ++axis) localInertia[axis][axis] = inertia[axis];
        const glm::dmat3 worldInertia = rotation * localInertia * glm::transpose(rotation);
        angular[i] = inverseInertia *
                     (body.torque - glm::cross(body.angularVelocity,
                                                worldInertia * body.angularVelocity));
    }
    // Spring-damper force elements, evaluated at the same configurations
    // as gravity so leapfrog sees a consistent force field. Equal and
    // opposite at the anchors (torque included), so momentum/angular
    // momentum bookkeeping stays honest.
    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const Joint& joint = joints_[j];
        if (joint.broken || joint.definition.type != JointType::Spring) continue;
        const JointRuntime& runtime = jointRuntime_[j];
        const Vec3 pointA = anchorWorld(runtime.a, joint.definition.anchorA);
        const Vec3 pointB = anchorWorld(runtime.b, joint.definition.anchorB);
        const Vec3 delta = pointB - pointA;
        const double length = glm::length(delta);
        if (length <= kEpsilon) continue;
        const Vec3 direction = delta / length;
        const Vec3 velocityA =
            runtime.a < 0 ? Vec3{0.0, 0.0, 0.0}
                          : bodies_[static_cast<std::size_t>(runtime.a)]
                                .velocityAtPoint(pointA);
        const Vec3 velocityB =
            runtime.b < 0 ? Vec3{0.0, 0.0, 0.0}
                          : bodies_[static_cast<std::size_t>(runtime.b)]
                                .velocityAtPoint(pointB);
        const double stretchRate = glm::dot(velocityB - velocityA, direction);
        const double forceMagnitude =
            joint.definition.stiffness * (length - joint.definition.restLength) +
            joint.definition.damping * stretchRate;
        const Vec3 force = direction * forceMagnitude; // pulls B toward A
        const auto apply = [&](int index, const Vec3& point, const Vec3& applied) {
            if (index < 0) return;
            const Body& body = bodies_[static_cast<std::size_t>(index)];
            if (!body.isDynamic() || body.sleeping) return;
            const std::size_t i = static_cast<std::size_t>(index);
            linear[i] += applied * body.inverseMass();
            angular[i] += body.worldInverseInertia() *
                          glm::cross(point - body.position, applied);
        };
        apply(runtime.b, pointB, -force);
        apply(runtime.a, pointA, force);
    }
    if (!settings.nBodyGravity) return;
    // Pairwise, equal and opposite: momentum is conserved to round-off
    // regardless of integrator. O(n^2) -- see ADR 0008 measurements.
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            const Body& a = bodies_[i];
            const Body& b = bodies_[j];
            if (a.component.type == BodyType::Static &&
                b.component.type == BodyType::Static)
                continue;
            const Vec3 delta = b.position - a.position;
            const double distanceSquared =
                glm::dot(delta, delta) + settings.softeningSquared;
            const double invDistance = 1.0 / std::sqrt(distanceSquared);
            const double invDistanceCubed = invDistance * invDistance * invDistance;
            const double scale = settings.gravitationalConstant * invDistanceCubed;
            if (a.isDynamic() && !a.sleeping)
                linear[i] += delta * (scale * b.component.mass * a.component.gravityScale);
            if (b.isDynamic() && !b.sleeping)
                linear[j] -= delta * (scale * a.component.mass * b.component.gravityScale);
        }
    }
}

void PhysicsWorld::kick(double dt, const std::vector<Vec3>& linear,
                        const std::vector<Vec3>& angular) {
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        Body& body = bodies_[i];
        if (!body.isDynamic() || body.sleeping) continue;
        body.velocity += linear[i] * dt;
        body.angularVelocity += angular[i] * dt;
        if (body.component.linearDamping > 0.0)
            body.velocity *= std::exp(-body.component.linearDamping * dt);
        if (body.component.angularDamping > 0.0)
            body.angularVelocity *= std::exp(-body.component.angularDamping * dt);
    }
}

void PhysicsWorld::drift(double dt) {
    for (Body& body : bodies_) {
        if (body.component.type == BodyType::Static || body.sleeping) continue;
        body.position += body.velocity * dt;
        const Quat omega{0.0, body.angularVelocity.x, body.angularVelocity.y,
                         body.angularVelocity.z};
        body.orientation =
            glm::normalize(body.orientation + (omega * body.orientation) * (0.5 * dt));
    }
}

// --- Broadphase -----------------------------------------------------------

std::vector<std::pair<std::size_t, std::size_t>> PhysicsWorld::broadphase() const {
    // Sweep and prune on X (M7), intervals expanded by the speculative
    // contact margin so near-touching pairs reach the narrowphase.
    struct Interval {
        double minX;
        double maxX;
        std::size_t index;
    };
    const double margin = settings.contactMargin;
    std::vector<Interval> intervals;
    std::vector<std::size_t> planes;
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (!bodies_[i].component.collide) continue;
        if (bodies_[i].component.shape == ShapeType::Plane) {
            planes.push_back(i);
            continue;
        }
        const double extent = bodies_[i].aabbHalfExtents().x + margin;
        intervals.push_back({bodies_[i].position.x - extent,
                             bodies_[i].position.x + extent, i});
    }
    std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
        return a.minX != b.minX ? a.minX < b.minX : a.index < b.index;
    });
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::vector<Interval> active;
    for (const Interval& interval : intervals) {
        std::erase_if(active, [&interval](const Interval& other) {
            return other.maxX < interval.minX;
        });
        for (const Interval& other : active) {
            const Body& a = bodies_[other.index];
            const Body& b = bodies_[interval.index];
            const Vec3 ea = a.aabbHalfExtents();
            const Vec3 eb = b.aabbHalfExtents();
            if (std::abs(a.position.y - b.position.y) <= ea.y + eb.y + 2.0 * margin &&
                std::abs(a.position.z - b.position.z) <= ea.z + eb.z + 2.0 * margin) {
                pairs.emplace_back(std::min(other.index, interval.index),
                                   std::max(other.index, interval.index));
            }
        }
        active.push_back(interval);
    }
    for (const std::size_t plane : planes)
        for (std::size_t i = 0; i < bodies_.size(); ++i)
            if (i != plane && bodies_[i].component.collide &&
                bodies_[i].component.shape != ShapeType::Plane)
                pairs.emplace_back(std::min(plane, i), std::max(plane, i));
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    std::erase_if(pairs, [this](const std::pair<std::size_t, std::size_t>& pair) {
        return effectiveInverseMass(bodies_[pair.first]) == 0.0 &&
               effectiveInverseMass(bodies_[pair.second]) == 0.0 &&
               bodies_[pair.first].component.type != BodyType::Kinematic &&
               bodies_[pair.second].component.type != BodyType::Kinematic;
    });
    return pairs;
}

// --- Narrowphase manifolds ------------------------------------------------
//
// Every generator emits contacts with normal from A toward B and
// penetration > 0 when overlapping, negative (down to -margin) for a
// speculative near-touch. `feature` identifies the contact within the
// pair across steps for warm starting (corner index, clipped vertex id).

namespace {

struct RawContact {
    Vec3 normal;
    Vec3 point;
    double penetration;
    std::uint32_t feature = 0;
};

void sphereSphere(const Body& a, const Body& b, double margin,
                  std::vector<RawContact>& out) {
    const Vec3 delta = b.position - a.position;
    const double radiusSum = a.component.radius + b.component.radius;
    const double distance = glm::length(delta);
    if (distance >= radiusSum + margin) return;
    const Vec3 normal = distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
    out.push_back({normal,
                   a.position + normal * (a.component.radius - (radiusSum - distance) * 0.5),
                   radiusSum - distance, 0});
}

Vec3 planeNormalWorld(const Body& plane) {
    return normalizedOr(rotationMatrix(plane.orientation) * plane.component.planeNormal,
                        {0.0, 1.0, 0.0});
}

// Plane a, sphere b.
void planeSphere(const Body& plane, const Body& sphere, double margin,
                 std::vector<RawContact>& out) {
    const Vec3 normal = planeNormalWorld(plane);
    const double distance = glm::dot(sphere.position - plane.position, normal);
    if (distance >= sphere.component.radius + margin) return;
    out.push_back({normal, sphere.position - normal * sphere.component.radius,
                   sphere.component.radius - distance, 0});
}

// Plane a, box b: one contact per corner within margin (up to 4 in
// practice), which lets a box rest flat instead of rocking on one point.
void planeBox(const Body& plane, const Body& box, double margin,
              std::vector<RawContact>& out) {
    const Vec3 normal = planeNormalWorld(plane);
    const glm::dmat3 rotation = rotationMatrix(box.orientation);
    const Vec3 h = box.component.halfExtents;
    for (int corner = 0; corner < 8; ++corner) {
        const Vec3 local{(corner & 1) ? h.x : -h.x, (corner & 2) ? h.y : -h.y,
                         (corner & 4) ? h.z : -h.z};
        const Vec3 world = box.position + rotation * local;
        const double distance = glm::dot(world - plane.position, normal);
        if (distance < margin)
            out.push_back({normal, world, -distance,
                           static_cast<std::uint32_t>(corner)});
    }
}

// Plane a, capsule b: one contact per segment endpoint within margin.
void planeCapsule(const Body& plane, const Body& capsule, double margin,
                  std::vector<RawContact>& out) {
    const Vec3 normal = planeNormalWorld(plane);
    const auto [segA, segB] = capsule.capsuleSegment();
    const Vec3 endpoints[2] = {segA, segB};
    for (int i = 0; i < 2; ++i) {
        const double distance = glm::dot(endpoints[i] - plane.position, normal);
        if (distance < capsule.component.radius + margin)
            out.push_back({normal, endpoints[i] - normal * capsule.component.radius,
                           capsule.component.radius - distance,
                           static_cast<std::uint32_t>(i)});
    }
}

// Sphere a, box b. Closest-point manifold; centre-inside pushes out the
// shallowest face. Feature encodes the box face/edge region so warm
// starting survives sliding across a face.
void sphereBox(const Body& sphere, const Body& box, double margin,
               std::vector<RawContact>& out) {
    const glm::dmat3 rotation = rotationMatrix(box.orientation);
    const Vec3 local = glm::transpose(rotation) * (sphere.position - box.position);
    const Vec3 h = box.component.halfExtents;
    const Vec3 clamped{std::clamp(local.x, -h.x, h.x), std::clamp(local.y, -h.y, h.y),
                       std::clamp(local.z, -h.z, h.z)};
    if (glm::dot(local - clamped, local - clamped) > kEpsilon) {
        const Vec3 closestWorld = box.position + rotation * clamped;
        const Vec3 delta = sphere.position - closestWorld;
        const double distance = glm::length(delta);
        if (distance >= sphere.component.radius + margin) return;
        const Vec3 normal = distance > kEpsilon ? -delta / distance : Vec3{0.0, -1.0, 0.0};
        std::uint32_t feature = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (local[axis] > h[axis]) feature |= 1u << (2 * axis);
            if (local[axis] < -h[axis]) feature |= 2u << (2 * axis);
        }
        out.push_back({normal, closestWorld, sphere.component.radius - distance, feature});
        return;
    }
    const Vec3 depths{h.x - std::abs(local.x), h.y - std::abs(local.y),
                      h.z - std::abs(local.z)};
    int axis = 0;
    if (depths.y < depths[axis]) axis = 1;
    if (depths.z < depths[axis]) axis = 2;
    Vec3 localNormal{0.0, 0.0, 0.0};
    localNormal[axis] = local[axis] >= 0.0 ? 1.0 : -1.0;
    const Vec3 outward = rotation * localNormal; // box toward sphere
    out.push_back({-outward, sphere.position, depths[axis] + sphere.component.radius,
                   64u + static_cast<std::uint32_t>(axis)});
}

// Sphere a, capsule b: closest segment point, then sphere-sphere logic.
void sphereCapsule(const Body& sphere, const Body& capsule, double margin,
                   std::vector<RawContact>& out) {
    const auto [segA, segB] = capsule.capsuleSegment();
    double parameter = 0.0;
    const Vec3 closest = closestPointOnSegment(sphere.position, segA, segB, &parameter);
    const Vec3 delta = closest - sphere.position; // a toward b
    const double radiusSum = sphere.component.radius + capsule.component.radius;
    const double distance = glm::length(delta);
    if (distance >= radiusSum + margin) return;
    const Vec3 normal = distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
    const auto feature = static_cast<std::uint32_t>(std::round(parameter * 4.0));
    out.push_back({normal, sphere.position + normal * sphere.component.radius,
                   radiusSum - distance, feature});
}

void capsuleCapsule(const Body& a, const Body& b, double margin,
                    std::vector<RawContact>& out) {
    const auto [a0, a1] = a.capsuleSegment();
    const auto [b0, b1] = b.capsuleSegment();
    double s = 0.0;
    double t = 0.0;
    const double distance = std::sqrt(segmentSegmentClosest(a0, a1, b0, b1, s, t));
    const double radiusSum = a.component.radius + b.component.radius;
    if (distance >= radiusSum + margin) return;
    const Vec3 pointA = a0 + (a1 - a0) * s;
    const Vec3 pointB = b0 + (b1 - b0) * t;
    const Vec3 delta = pointB - pointA;
    const Vec3 normal = distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
    const auto feature = static_cast<std::uint32_t>(std::round(s * 4.0) * 8.0 +
                                                    std::round(t * 4.0));
    out.push_back({normal, (pointA + pointB) * 0.5, radiusSum - distance, feature});
}

// Capsule a, box b. The segment parameter minimising distance to the box
// is found by ternary search (distance to a convex set along a line is
// convex; 48 iterations is exact to double precision and deterministic).
void capsuleBox(const Body& capsule, const Body& box, double margin,
                std::vector<RawContact>& out) {
    const glm::dmat3 rotation = rotationMatrix(box.orientation);
    const glm::dmat3 inverse = glm::transpose(rotation);
    const auto [segA, segB] = capsule.capsuleSegment();
    const Vec3 localA = inverse * (segA - box.position);
    const Vec3 localB = inverse * (segB - box.position);
    const Vec3 h = box.component.halfExtents;
    const auto distanceAt = [&](double t) {
        const Vec3 p = localA + (localB - localA) * t;
        const Vec3 clamped{std::clamp(p.x, -h.x, h.x), std::clamp(p.y, -h.y, h.y),
                           std::clamp(p.z, -h.z, h.z)};
        return glm::length(p - clamped);
    };
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 48; ++i) {
        const double m1 = lo + (hi - lo) / 3.0;
        const double m2 = hi - (hi - lo) / 3.0;
        if (distanceAt(m1) < distanceAt(m2)) hi = m2; else lo = m1;
    }
    const double t = (lo + hi) * 0.5;
    const Vec3 localPoint = localA + (localB - localA) * t;
    const Vec3 clamped{std::clamp(localPoint.x, -h.x, h.x),
                       std::clamp(localPoint.y, -h.y, h.y),
                       std::clamp(localPoint.z, -h.z, h.z)};
    const Vec3 capsulePoint = segA + (segB - segA) * t;
    const Vec3 boxPoint = box.position + rotation * clamped;
    const Vec3 delta = capsulePoint - boxPoint; // box toward capsule
    const double distance = glm::length(delta);
    if (distance > kEpsilon) {
        if (distance >= capsule.component.radius + margin) return;
        out.push_back({-delta / distance, boxPoint, capsule.component.radius - distance,
                       static_cast<std::uint32_t>(std::round(t * 4.0))});
        return;
    }
    // Segment point inside the box: shallowest face, as sphere-box.
    const Vec3 depths{h.x - std::abs(localPoint.x), h.y - std::abs(localPoint.y),
                      h.z - std::abs(localPoint.z)};
    int axis = 0;
    if (depths.y < depths[axis]) axis = 1;
    if (depths.z < depths[axis]) axis = 2;
    Vec3 localNormal{0.0, 0.0, 0.0};
    localNormal[axis] = localPoint[axis] >= 0.0 ? 1.0 : -1.0;
    out.push_back({-(rotation * localNormal), capsulePoint,
                   depths[axis] + capsule.component.radius,
                   64u + static_cast<std::uint32_t>(axis)});
}

// Box a, box b: 15-axis SAT, then a real manifold. Face axes produce a
// reference/incident face clipping manifold (up to 4 points, reduced by
// deepest + widest spread); edge-edge axes produce the single closest
// edge point. A small bias prefers face axes so resting stacks get the
// stable 4-point manifold instead of flickering to an edge contact.
void boxBox(const Body& a, const Body& b, double margin, std::vector<RawContact>& out) {
    const glm::dmat3 ra = rotationMatrix(a.orientation);
    const glm::dmat3 rb = rotationMatrix(b.orientation);
    const Vec3 ha = a.component.halfExtents;
    const Vec3 hb = b.component.halfExtents;
    const Vec3 delta = b.position - a.position;
    const auto projectedRadius = [](const glm::dmat3& rotation, const Vec3& halfExtents,
                                    const Vec3& axis) {
        return halfExtents.x * std::abs(glm::dot(rotation[0], axis)) +
               halfExtents.y * std::abs(glm::dot(rotation[1], axis)) +
               halfExtents.z * std::abs(glm::dot(rotation[2], axis));
    };
    const auto overlapOn = [&](const Vec3& axis) {
        return projectedRadius(ra, ha, axis) + projectedRadius(rb, hb, axis) -
               std::abs(glm::dot(delta, axis));
    };

    // Best face axis from each box.
    double bestFaceOverlap = std::numeric_limits<double>::max();
    int faceOwner = 0; // 0 = a, 1 = b
    int faceAxis = 0;
    Vec3 faceNormal{0.0, 1.0, 0.0}; // a toward b
    for (int owner = 0; owner < 2; ++owner) {
        const glm::dmat3& rotation = owner == 0 ? ra : rb;
        for (int axis = 0; axis < 3; ++axis) {
            const double overlap = overlapOn(rotation[axis]);
            if (overlap < -margin) return; // separated
            if (overlap < bestFaceOverlap) {
                bestFaceOverlap = overlap;
                faceOwner = owner;
                faceAxis = axis;
                faceNormal = glm::dot(delta, rotation[axis]) >= 0.0 ? rotation[axis]
                                                                     : -rotation[axis];
            }
        }
    }
    // Best edge-edge axis.
    double bestEdgeOverlap = std::numeric_limits<double>::max();
    int edgeA = 0;
    int edgeB = 0;
    Vec3 edgeNormal{0.0, 1.0, 0.0};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const Vec3 axis = glm::cross(ra[i], rb[j]);
            const double lengthSquared = glm::dot(axis, axis);
            if (lengthSquared < 1e-10) continue; // parallel edges
            const Vec3 unit = axis / std::sqrt(lengthSquared);
            const double overlap = overlapOn(unit);
            if (overlap < -margin) return;
            if (overlap < bestEdgeOverlap) {
                bestEdgeOverlap = overlap;
                edgeA = i;
                edgeB = j;
                edgeNormal = glm::dot(delta, unit) >= 0.0 ? unit : -unit;
            }
        }

    constexpr double kFaceBias = 0.005; // metres of preference for faces
    if (bestEdgeOverlap < bestFaceOverlap - kFaceBias) {
        // Edge-edge: closest points between the two facing edges.
        const auto edgeSegment = [](const Body& body, const glm::dmat3& rotation,
                                    const Vec3& halfExtents, int axis,
                                    const Vec3& toward) {
            Vec3 centre = body.position;
            for (int k = 0; k < 3; ++k) {
                if (k == axis) continue;
                centre += rotation[k] *
                          (glm::dot(toward, rotation[k]) >= 0.0 ? halfExtents[k]
                                                                : -halfExtents[k]);
            }
            const Vec3 half = rotation[axis] * halfExtents[axis];
            return std::pair{centre - half, centre + half};
        };
        const auto [a0, a1] = edgeSegment(a, ra, ha, edgeA, delta);
        const auto [b0, b1] = edgeSegment(b, rb, hb, edgeB, -delta);
        double s = 0.0;
        double t = 0.0;
        segmentSegmentClosest(a0, a1, b0, b1, s, t);
        const Vec3 point = ((a0 + (a1 - a0) * s) + (b0 + (b1 - b0) * t)) * 0.5;
        out.push_back({edgeNormal, point, bestEdgeOverlap,
                       2000u + static_cast<std::uint32_t>(edgeA * 3 + edgeB)});
        return;
    }

    // Face manifold: clip the incident face against the reference face.
    const Body& reference = faceOwner == 0 ? a : b;
    const Body& incident = faceOwner == 0 ? b : a;
    const glm::dmat3& rRef = faceOwner == 0 ? ra : rb;
    const glm::dmat3& rInc = faceOwner == 0 ? rb : ra;
    const Vec3 hRef = faceOwner == 0 ? ha : hb;
    const Vec3 hInc = faceOwner == 0 ? hb : ha;
    // Reference face outward normal (reference toward incident).
    const Vec3 refNormal = faceOwner == 0 ? faceNormal : -faceNormal;
    const Vec3 refCentre = reference.position + refNormal * hRef[faceAxis];
    const int tangentAxes[2] = {(faceAxis + 1) % 3, (faceAxis + 2) % 3};

    // Incident face: the face most anti-parallel to refNormal.
    int incAxis = 0;
    double bestAlignment = -1.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double alignment = std::abs(glm::dot(rInc[axis], refNormal));
        if (alignment > bestAlignment) {
            bestAlignment = alignment;
            incAxis = axis;
        }
    }
    const double incSign = glm::dot(rInc[incAxis], refNormal) >= 0.0 ? -1.0 : 1.0;
    const Vec3 incCentre =
        incident.position + rInc[incAxis] * (incSign * hInc[incAxis]);
    const int incTangents[2] = {(incAxis + 1) % 3, (incAxis + 2) % 3};

    struct ClipVertex {
        Vec3 point;
        std::uint32_t id;
    };
    std::vector<ClipVertex> polygon;
    const double signs[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
    for (int corner = 0; corner < 4; ++corner) {
        polygon.push_back(
            {incCentre + rInc[incTangents[0]] * (signs[corner][0] * hInc[incTangents[0]]) +
                 rInc[incTangents[1]] * (signs[corner][1] * hInc[incTangents[1]]),
             static_cast<std::uint32_t>(corner)});
    }
    // Sutherland-Hodgman against the 4 side planes of the reference face.
    for (int side = 0; side < 4 && !polygon.empty(); ++side) {
        const int axis = tangentAxes[side / 2];
        const double sign = side % 2 == 0 ? 1.0 : -1.0;
        const Vec3 planeNormal = rRef[axis] * sign;
        const double planeOffset = glm::dot(refCentre, planeNormal) + hRef[axis];
        std::vector<ClipVertex> clipped;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const ClipVertex& current = polygon[i];
            const ClipVertex& previous =
                polygon[(i + polygon.size() - 1) % polygon.size()];
            const double currentDistance =
                glm::dot(current.point, planeNormal) - planeOffset;
            const double previousDistance =
                glm::dot(previous.point, planeNormal) - planeOffset;
            const bool currentInside = currentDistance <= 0.0;
            const bool previousInside = previousDistance <= 0.0;
            if (currentInside != previousInside) {
                const double t = previousDistance / (previousDistance - currentDistance);
                clipped.push_back(
                    {previous.point + (current.point - previous.point) * t,
                     100u + static_cast<std::uint32_t>(side * 16) +
                         static_cast<std::uint32_t>(i)});
            }
            if (currentInside) clipped.push_back(current);
        }
        polygon = std::move(clipped);
    }

    struct ManifoldPoint {
        Vec3 point;
        double penetration;
        std::uint32_t feature;
    };
    std::vector<ManifoldPoint> points;
    const std::uint32_t featureBase = faceOwner == 0 ? 0u : 1000u;
    for (const ClipVertex& vertex : polygon) {
        const double separation = glm::dot(vertex.point - refCentre, refNormal);
        if (separation <= margin)
            points.push_back({vertex.point, -separation, featureBase + vertex.id});
    }
    if (points.empty()) {
        // Clipping found nothing within margin (deep or glancing
        // overlap): fall back to the support-point midpoint so the pair
        // still gets a separating impulse.
        const auto support = [](const Body& body, const glm::dmat3& rotation,
                                const Vec3& halfExtents, const Vec3& direction) {
            const Vec3 local = glm::transpose(rotation) * direction;
            const Vec3 corner{local.x >= 0.0 ? halfExtents.x : -halfExtents.x,
                              local.y >= 0.0 ? halfExtents.y : -halfExtents.y,
                              local.z >= 0.0 ? halfExtents.z : -halfExtents.z};
            return body.position + rotation * corner;
        };
        const Vec3 point =
            (support(a, ra, ha, faceNormal) + support(b, rb, hb, -faceNormal)) * 0.5;
        out.push_back({faceNormal, point, bestFaceOverlap, featureBase + 500u});
        return;
    }
    // Reduce to at most 4: deepest first, then widest spread.
    std::vector<ManifoldPoint> chosen;
    while (chosen.size() < 4 && chosen.size() < points.size()) {
        std::size_t bestIndex = points.size();
        double bestScore = -1.0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            bool already = false;
            for (const ManifoldPoint& picked : chosen)
                if (picked.feature == points[i].feature &&
                    picked.point == points[i].point)
                    already = true;
            if (already) continue;
            double score = 0.0;
            if (chosen.empty()) {
                score = points[i].penetration + 1e3; // deepest first
            } else {
                score = std::numeric_limits<double>::max();
                for (const ManifoldPoint& picked : chosen)
                    score = std::min(score, glm::length(points[i].point - picked.point));
            }
            if (score > bestScore) {
                bestScore = score;
                bestIndex = i;
            }
        }
        if (bestIndex >= points.size()) break;
        chosen.push_back(points[bestIndex]);
    }
    for (const ManifoldPoint& point : chosen)
        out.push_back({faceNormal, point.point, point.penetration, point.feature});
}

void flipContacts(std::vector<RawContact>& contacts, std::size_t from) {
    for (std::size_t i = from; i < contacts.size(); ++i)
        contacts[i].normal = -contacts[i].normal;
}

} // namespace

void PhysicsWorld::detectContacts(
    const std::vector<std::pair<std::size_t, std::size_t>>& pairs, double dt,
    std::vector<Contact>& contacts) {
    contacts.clear();
    const double margin = settings.contactMargin;
    std::vector<RawContact> raw;
    for (const auto& [ia, ib] : pairs) {
        const Body& a = bodies_[ia];
        const Body& b = bodies_[ib];
        raw.clear();
        const ShapeType sa = a.component.shape;
        const ShapeType sb = b.component.shape;
        if (sa == ShapeType::Sphere && sb == ShapeType::Sphere)
            sphereSphere(a, b, margin, raw);
        else if (sa == ShapeType::Plane && sb == ShapeType::Sphere)
            planeSphere(a, b, margin, raw);
        else if (sa == ShapeType::Sphere && sb == ShapeType::Plane) {
            planeSphere(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Plane && sb == ShapeType::Box)
            planeBox(a, b, margin, raw);
        else if (sa == ShapeType::Box && sb == ShapeType::Plane) {
            planeBox(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Plane && sb == ShapeType::Capsule)
            planeCapsule(a, b, margin, raw);
        else if (sa == ShapeType::Capsule && sb == ShapeType::Plane) {
            planeCapsule(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Sphere && sb == ShapeType::Box)
            sphereBox(a, b, margin, raw);
        else if (sa == ShapeType::Box && sb == ShapeType::Sphere) {
            sphereBox(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Sphere && sb == ShapeType::Capsule)
            sphereCapsule(a, b, margin, raw);
        else if (sa == ShapeType::Capsule && sb == ShapeType::Sphere) {
            sphereCapsule(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Box && sb == ShapeType::Box)
            boxBox(a, b, margin, raw);
        else if (sa == ShapeType::Capsule && sb == ShapeType::Box)
            capsuleBox(a, b, margin, raw);
        else if (sa == ShapeType::Box && sb == ShapeType::Capsule) {
            capsuleBox(b, a, margin, raw);
            flipContacts(raw, 0);
        } else if (sa == ShapeType::Capsule && sb == ShapeType::Capsule)
            capsuleCapsule(a, b, margin, raw);
        // Plane-plane: no contact (parallel half-spaces).

        for (const RawContact& found : raw) {
            Contact contact;
            contact.a = ia;
            contact.b = ib;
            contact.normal = found.normal;
            contact.point = found.point;
            contact.penetration = found.penetration;
            contact.feature = found.feature;
            contact.restitution =
                std::sqrt(a.component.restitution * b.component.restitution);
            contact.friction = std::sqrt(a.component.friction * b.component.friction);
            const Vec3 relative = b.velocityAtPoint(found.point) -
                                  a.velocityAtPoint(found.point);
            const double normalVelocity = glm::dot(relative, found.normal);
            // Velocity target: restitution bounce for fast impacts,
            // otherwise the speculative bound -- approach no faster
            // than closing the remaining gap this step (penetration<0),
            // or simply stop approaching once touching. Slow contacts
            // get no bounce, which keeps resting bodies quiet.
            double bias = dt > 0.0 ? std::min(found.penetration, 0.0) / dt : 0.0;
            if (normalVelocity < -1.0)
                bias = std::max(bias, -contact.restitution * normalVelocity);
            contact.velocityBias = bias;
            contacts.push_back(contact);
            if (normalVelocity < -0.25) {
                if (bodies_[ia].sleeping) wake(bodies_[ia].id);
                if (bodies_[ib].sleeping) wake(bodies_[ib].id);
            }
        }
    }
}

// --- CCD ------------------------------------------------------------------
//
// Swept sphere (or capsule centre) against plane/box/sphere/capsule:
// signed distance from the moving centre to the target surface minus
// the projectile radius is evaluated along the step's centre segment
// (relative to the target's own translation); a sign change from
// outside to inside is bisected to the time of impact and the body is
// clamped there, slightly penetrating, so the ordinary contact solver
// produces the bounce/friction. See PhysicsSettings::enableCcd for the
// documented limits.

void PhysicsWorld::applyCcd(const std::vector<Vec3>& previousPositions) {
    lastCcdClamps_ = 0;
    if (!settings.enableCcd) return;
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        Body& body = bodies_[i];
        if (!body.isDynamic() || body.sleeping || !body.component.collide ||
            !body.component.ccd)
            continue;
        if (body.component.shape != ShapeType::Sphere &&
            body.component.shape != ShapeType::Capsule)
            continue;
        const Vec3 start = previousPositions[i];
        const Vec3 displacement = body.position - start;
        if (glm::dot(displacement, displacement) <= kEpsilon) continue;
        const double radius = body.component.radius;

        double bestT = 2.0;
        for (std::size_t j = 0; j < bodies_.size(); ++j) {
            if (j == i) continue;
            const Body& target = bodies_[j];
            if (!target.component.collide) continue;
            // Centre path relative to the target's translation,
            // expressed in the target's current frame: at t=1 it is
            // the body's actual centre, at t=0 the start centre
            // shifted by the target's whole displacement.
            const Vec3 targetDisplacement = target.position - previousPositions[j];
            const Vec3 relativeStart = start + targetDisplacement;
            const Vec3 relativeDisplacement = displacement - targetDisplacement;
            const Vec3 targetPlaneNormal =
                target.component.shape == ShapeType::Plane
                    ? planeNormalWorld(target)
                    : Vec3{0.0, 1.0, 0.0};
            const auto targetSegment = target.capsuleSegment();
            const glm::dmat3 targetInverseRotation =
                glm::transpose(rotationMatrix(target.orientation));
            const auto signedDistance = [&](double t) {
                const Vec3 centre = relativeStart + relativeDisplacement * t;
                switch (target.component.shape) {
                case ShapeType::Plane:
                    return glm::dot(centre - target.position, targetPlaneNormal) -
                           radius;
                case ShapeType::Sphere:
                    return glm::length(centre - target.position) -
                           (radius + target.component.radius);
                case ShapeType::Capsule:
                    return glm::length(centre - closestPointOnSegment(
                                                     centre, targetSegment.first,
                                                     targetSegment.second)) -
                           (radius + target.component.radius);
                case ShapeType::Box: {
                    const Vec3 local =
                        targetInverseRotation * (centre - target.position);
                    const Vec3 h = target.component.halfExtents;
                    const Vec3 clamped{std::clamp(local.x, -h.x, h.x),
                                       std::clamp(local.y, -h.y, h.y),
                                       std::clamp(local.z, -h.z, h.z)};
                    const Vec3 outside = local - clamped;
                    if (glm::dot(outside, outside) > kEpsilon)
                        return glm::length(outside) - radius;
                    const Vec3 depths{h.x - std::abs(local.x), h.y - std::abs(local.y),
                                      h.z - std::abs(local.z)};
                    return -std::min({depths.x, depths.y, depths.z}) - radius;
                }
                }
                return 1e9;
            };
            if (signedDistance(0.0) < 0.0) continue; // started overlapping
            if (signedDistance(1.0) >= 0.0) continue; // never entered
            double lo = 0.0;
            double hi = 1.0;
            for (int iteration = 0; iteration < 48; ++iteration) {
                const double mid = (lo + hi) * 0.5;
                if (signedDistance(mid) >= 0.0) lo = mid; else hi = mid;
            }
            bestT = std::min(bestT, (lo + hi) * 0.5);
        }
        if (bestT <= 1.0) {
            // Clamp at impact, nudged 0.5 mm along the motion so the
            // contact solver sees a penetrating contact with the full
            // approach velocity (restitution included).
            body.position = start + displacement * bestT +
                            normalizedOr(displacement, {0.0, -1.0, 0.0}) * 0.0005;
            ++lastCcdClamps_;
        }
    }
}

// --- Joint constraint rows ------------------------------------------------

namespace {

double solverInverseMass(const Body& body) {
    return body.sleeping ? 0.0 : body.inverseMass();
}
glm::dmat3 solverInverseInertia(const Body& body) {
    return body.sleeping ? glm::dmat3{0.0} : body.worldInverseInertia();
}

} // namespace

void PhysicsWorld::buildJointRows(double dt, std::vector<JointRow>& rows) {
    rows.clear();
    const double maxBias = 10.0; // m/s or rad/s Baumgarte clamp
    for (std::size_t j = 0; j < joints_.size(); ++j) {
        Joint& joint = joints_[j];
        if (joint.broken) continue;
        JointRuntime& runtime = jointRuntime_[j]; // hinge unwrap state
        const JointDefinition& definition = joint.definition;
        const Vec3 pointA = anchorWorld(runtime.a, definition.anchorA);
        const Vec3 pointB = anchorWorld(runtime.b, definition.anchorB);
        const Vec3 delta = pointB - pointA;
        joint.length = glm::length(delta);

        // A moving partner wakes a sleeping joint body; otherwise the
        // sleeping side would act as a wall the joint cannot move.
        const auto partnerSpeed = [&](int index) {
            if (index < 0) return 0.0;
            const Body& body = bodies_[static_cast<std::size_t>(index)];
            return body.sleeping ? 0.0 : glm::length(body.velocity);
        };
        if (runtime.a >= 0 && bodies_[static_cast<std::size_t>(runtime.a)].sleeping &&
            partnerSpeed(runtime.b) > 0.25)
            wake(definition.bodyA);
        if (runtime.b >= 0 && bodies_[static_cast<std::size_t>(runtime.b)].sleeping &&
            partnerSpeed(runtime.a) > 0.25)
            wake(definition.bodyB);

        const double beta = std::clamp(definition.baumgarte, 0.0, 1.0);
        const auto biasFor = [&](double error) {
            return dt > 0.0 ? std::clamp(-beta * error / dt, -maxBias, maxBias) : 0.0;
        };
        const auto addRow = [&](bool angular, bool inequality, const Vec3& direction,
                                double error, int slot, double targetVelocity) {
            JointRow row;
            row.joint = j;
            row.a = runtime.a;
            row.b = runtime.b;
            row.angular = angular;
            row.inequality = inequality;
            row.direction = direction;
            row.pointA = pointA;
            row.pointB = pointB;
            row.error = error;
            row.targetVelocity = targetVelocity;
            row.slot = slot;
            row.accumulated =
                settings.warmStarting
                    ? runtime.warm[static_cast<std::size_t>(slot)]
                    : 0.0;
            rows.push_back(row);
        };
        const auto anchorRows = [&] {
            for (int axis = 0; axis < 3; ++axis) {
                Vec3 direction{0.0, 0.0, 0.0};
                direction[axis] = 1.0;
                addRow(false, false, direction, delta[axis], axis, biasFor(delta[axis]));
            }
        };
        const Vec3 axis = normalizedOr(axisWorld(runtime.a, definition.axisA) +
                                           axisWorld(runtime.b, definition.axisB),
                                       axisWorld(runtime.b, definition.axisB));
        const auto velocityAt = [&](int index, const Vec3& point) {
            return index < 0 ? Vec3{0.0, 0.0, 0.0}
                             : bodies_[static_cast<std::size_t>(index)]
                                   .velocityAtPoint(point);
        };
        const auto angularVelocityOf = [&](int index) {
            return index < 0 ? Vec3{0.0, 0.0, 0.0}
                             : bodies_[static_cast<std::size_t>(index)].angularVelocity;
        };

        switch (definition.type) {
        case JointType::Spring:
            break; // force element, handled in computeAccelerations
        case JointType::Distance: {
            const Vec3 direction = normalizedOr(delta, {0.0, 1.0, 0.0});
            if (!definition.enableLimits) {
                const double error = joint.length - definition.restLength;
                addRow(false, false, direction, error, 0, biasFor(error));
            } else {
                // Speculative limits: the row appears when this step's
                // motion would cross the limit, with a target velocity
                // that lands exactly on it instead of overshooting.
                const double rowVelocity =
                    glm::dot(velocityAt(runtime.b, pointB) -
                                 velocityAt(runtime.a, pointA),
                             direction);
                if (joint.length > definition.maxLimit -
                                       std::max(0.0, rowVelocity) * dt - 1e-4) {
                    const double error = joint.length - definition.maxLimit;
                    addRow(false, true, direction, error, 0, biasFor(error));
                } else if (joint.length < definition.minLimit +
                                               std::max(0.0, -rowVelocity) * dt + 1e-4) {
                    const double error = definition.minLimit - joint.length;
                    addRow(false, true, -direction, error, 0, biasFor(error));
                }
            }
            break;
        }
        case JointType::BallSocket:
            anchorRows();
            break;
        case JointType::Hinge: {
            anchorRows();
            const Vec3 axisA = axisWorld(runtime.a, definition.axisA);
            const Vec3 axisB = axisWorld(runtime.b, definition.axisB);
            const Vec3 misalignment = glm::cross(axisA, axisB);
            Vec3 tangent1;
            Vec3 tangent2;
            orthonormalBasis(axis, tangent1, tangent2);
            const Vec3 tangents[2] = {tangent1, tangent2};
            for (int i = 0; i < 2; ++i) {
                const double error = glm::dot(misalignment, tangents[i]);
                addRow(true, false, tangents[i], error, 3 + i, biasFor(error));
            }
            // Current angle from the stored zero references.
            const auto referenceWorld = [&](int index, const Vec3& local) {
                Vec3 world = index < 0
                                 ? local
                                 : rotationMatrix(
                                       bodies_[static_cast<std::size_t>(index)]
                                           .orientation) *
                                       local;
                world -= axis * glm::dot(world, axis);
                return normalizedOr(world, tangent1);
            };
            const Vec3 refA = referenceWorld(runtime.a, runtime.referenceA);
            const Vec3 refB = referenceWorld(runtime.b, runtime.referenceB);
            // Continuous angle: atan2 only knows (-pi, pi], so unwrap
            // against the previous wrapped value. Without this a hinge
            // rotating through +-pi teleports to the opposite limit
            // (angle jumps +3.13 -> -3.13) and limits beyond +-pi can
            // never engage. buildJointRows runs twice per step (velocity
            // + positional); the second call sees ~the same orientation,
            // so the delta is ~0 and unwrapping is idempotent. A hinge
            // spun more than pi in one step would alias -- at 120 Hz
            // that needs >377 rad/s, far past stable simulation anyway.
            const double wrapped =
                wrapAngle(std::atan2(glm::dot(glm::cross(refA, refB), axis),
                                     glm::dot(refA, refB)));
            if (!runtime.hingeAngleInitialized) {
                runtime.hingeWrappedAngle = wrapped;
                runtime.hingeContinuousAngle = wrapped;
                runtime.hingeAngleInitialized = true;
            } else {
                runtime.hingeContinuousAngle +=
                    wrapAngle(wrapped - runtime.hingeWrappedAngle);
                runtime.hingeWrappedAngle = wrapped;
            }
            joint.angle = runtime.hingeContinuousAngle;
            if (definition.enableLimits) {
                const double rowVelocity =
                    glm::dot(angularVelocityOf(runtime.b) -
                                 angularVelocityOf(runtime.a),
                             axis);
                if (joint.angle > definition.maxLimit -
                                      std::max(0.0, rowVelocity) * dt - 1e-4) {
                    const double error = joint.angle - definition.maxLimit;
                    addRow(true, true, axis, error, 5, biasFor(error));
                } else if (joint.angle < definition.minLimit +
                                             std::max(0.0, -rowVelocity) * dt + 1e-4) {
                    const double error = definition.minLimit - joint.angle;
                    addRow(true, true, -axis, error, 5, biasFor(error));
                }
            }
            break;
        }
        case JointType::Prismatic: {
            Vec3 tangent1;
            Vec3 tangent2;
            orthonormalBasis(axis, tangent1, tangent2);
            const Vec3 tangents[2] = {tangent1, tangent2};
            for (int i = 0; i < 2; ++i) {
                const double error = glm::dot(delta, tangents[i]);
                addRow(false, false, tangents[i], error, i, biasFor(error));
            }
            // Rotation lock: error rotation relative to creation.
            const Quat qa = runtime.a < 0
                                ? Quat{1.0, 0.0, 0.0, 0.0}
                                : bodies_[static_cast<std::size_t>(runtime.a)].orientation;
            const Quat qb = runtime.b < 0
                                ? Quat{1.0, 0.0, 0.0, 0.0}
                                : bodies_[static_cast<std::size_t>(runtime.b)].orientation;
            Quat errorQuat = glm::normalize(
                qb * glm::conjugate(qa) * glm::conjugate(runtime.relativeOrientation));
            if (errorQuat.w < 0.0) errorQuat = -errorQuat;
            const Vec3 rotationError{2.0 * errorQuat.x, 2.0 * errorQuat.y,
                                     2.0 * errorQuat.z};
            for (int i = 0; i < 3; ++i) {
                Vec3 direction{0.0, 0.0, 0.0};
                direction[i] = 1.0;
                addRow(true, false, direction, rotationError[i], 2 + i,
                       biasFor(rotationError[i]));
            }
            joint.translation =
                glm::dot(delta, axis) - runtime.translationOrigin;
            if (definition.enableLimits) {
                const double rowVelocity =
                    glm::dot(velocityAt(runtime.b, pointB) -
                                 velocityAt(runtime.a, pointA),
                             axis);
                if (joint.translation > definition.maxLimit -
                                            std::max(0.0, rowVelocity) * dt - 1e-4) {
                    const double error = joint.translation - definition.maxLimit;
                    addRow(false, true, axis, error, 5, biasFor(error));
                } else if (joint.translation < definition.minLimit +
                                                   std::max(0.0, -rowVelocity) * dt +
                                                   1e-4) {
                    const double error = definition.minLimit - joint.translation;
                    addRow(false, true, -axis, error, 5, biasFor(error));
                }
            }
            break;
        }
        }
    }
}

// --- Velocity solver: contacts + joint rows in one loop -------------------

namespace {

void applyImpulseAt(Body& body, const Vec3& impulse, const Vec3& point, double sign) {
    const double inverseMass = solverInverseMass(body);
    if (inverseMass == 0.0) return;
    body.velocity += impulse * (sign * inverseMass);
    body.angularVelocity +=
        solverInverseInertia(body) * glm::cross(point - body.position, impulse * sign);
}

double pointEffectiveMass(const Body& body, const Vec3& point, const Vec3& direction) {
    const double inverseMass = solverInverseMass(body);
    if (inverseMass == 0.0) return 0.0;
    const Vec3 r = point - body.position;
    const Vec3 angular =
        glm::cross(solverInverseInertia(body) * glm::cross(r, direction), r);
    return inverseMass + glm::dot(direction, angular);
}

} // namespace

void PhysicsWorld::solveVelocity(std::vector<Contact>& contacts,
                                 std::vector<JointRow>& rows, double /*dt*/) {
    const auto rowVelocity = [this](const JointRow& row) {
        const Vec3 velocityA =
            row.a < 0 ? Vec3{0.0, 0.0, 0.0}
                      : bodies_[static_cast<std::size_t>(row.a)].velocityAtPoint(row.pointA);
        const Vec3 velocityB =
            row.b < 0 ? Vec3{0.0, 0.0, 0.0}
                      : bodies_[static_cast<std::size_t>(row.b)].velocityAtPoint(row.pointB);
        const Vec3 angularA =
            row.a < 0 ? Vec3{0.0, 0.0, 0.0}
                      : bodies_[static_cast<std::size_t>(row.a)].angularVelocity;
        const Vec3 angularB =
            row.b < 0 ? Vec3{0.0, 0.0, 0.0}
                      : bodies_[static_cast<std::size_t>(row.b)].angularVelocity;
        return row.angular ? glm::dot(angularB - angularA, row.direction)
                           : glm::dot(velocityB - velocityA, row.direction);
    };
    const auto rowEffectiveMass = [this](const JointRow& row) {
        double mass = 0.0;
        const int indices[2] = {row.a, row.b};
        const Vec3 points[2] = {row.pointA, row.pointB};
        for (int i = 0; i < 2; ++i) {
            if (indices[i] < 0) continue;
            const Body& body = bodies_[static_cast<std::size_t>(indices[i])];
            mass += row.angular
                        ? glm::dot(row.direction,
                                   solverInverseInertia(body) * row.direction)
                        : pointEffectiveMass(body, points[i], row.direction);
        }
        return mass;
    };
    const auto applyRowImpulse = [this](const JointRow& row, double lambda) {
        const Vec3 impulse = row.direction * lambda;
        if (row.angular) {
            if (row.a >= 0) {
                Body& body = bodies_[static_cast<std::size_t>(row.a)];
                body.angularVelocity -= solverInverseInertia(body) * impulse;
            }
            if (row.b >= 0) {
                Body& body = bodies_[static_cast<std::size_t>(row.b)];
                body.angularVelocity += solverInverseInertia(body) * impulse;
            }
        } else {
            if (row.a >= 0)
                applyImpulseAt(bodies_[static_cast<std::size_t>(row.a)], impulse,
                               row.pointA, -1.0);
            if (row.b >= 0)
                applyImpulseAt(bodies_[static_cast<std::size_t>(row.b)], impulse,
                               row.pointB, 1.0);
        }
    };

    // Warm starting: seed accumulated impulses from last step and apply
    // them up front, so iteration 1 starts near the resting solution
    // instead of rediscovering gravity's impulse every step. This is
    // the single biggest stack/joint stability factor.
    if (settings.warmStarting) {
        for (Contact& contact : contacts) {
            const auto key = std::tuple{bodies_[contact.a].id, bodies_[contact.b].id,
                                        contact.feature};
            const auto found = contactCache_.find(key);
            if (found == contactCache_.end()) continue;
            contact.normalImpulse = std::max(0.0, found->second.first);
            Vec3 tangent = found->second.second;
            tangent -= contact.normal * glm::dot(tangent, contact.normal);
            const double maxFriction = contact.friction * contact.normalImpulse;
            const double tangentLength = glm::length(tangent);
            if (tangentLength > maxFriction && tangentLength > kEpsilon)
                tangent *= maxFriction / tangentLength;
            contact.tangentImpulse = tangent;
            const Vec3 impulse = contact.normal * contact.normalImpulse + tangent;
            applyImpulseAt(bodies_[contact.a], impulse, contact.point, -1.0);
            applyImpulseAt(bodies_[contact.b], impulse, contact.point, 1.0);
        }
        for (const JointRow& row : rows) applyRowImpulse(row, row.accumulated);
    } else {
        for (JointRow& row : rows) row.accumulated = 0.0;
    }

    const int iterations =
        rows.empty() ? settings.solverIterations
                     : std::max(settings.solverIterations, settings.jointIterations);
    lastSolverIterations_ = iterations;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (Contact& contact : contacts) {
            Body& a = bodies_[contact.a];
            Body& b = bodies_[contact.b];
            const double inverseMassSum =
                pointEffectiveMass(a, contact.point, contact.normal) +
                pointEffectiveMass(b, contact.point, contact.normal);
            if (inverseMassSum <= kEpsilon) continue;

            Vec3 relative = b.velocityAtPoint(contact.point) -
                            a.velocityAtPoint(contact.point);
            const double normalVelocity = glm::dot(relative, contact.normal);
            double lambda = (contact.velocityBias - normalVelocity) / inverseMassSum;
            const double previous = contact.normalImpulse;
            contact.normalImpulse = std::max(0.0, previous + lambda);
            lambda = contact.normalImpulse - previous;
            applyImpulseAt(a, contact.normal * lambda, contact.point, -1.0);
            applyImpulseAt(b, contact.normal * lambda, contact.point, 1.0);

            // Coulomb friction in the tangent plane: two orthonormal
            // tangents, accumulated vector clamped to mu * normal.
            Vec3 tangent1;
            Vec3 tangent2;
            orthonormalBasis(contact.normal, tangent1, tangent2);
            const Vec3 tangents[2] = {tangent1, tangent2};
            for (const Vec3& tangent : tangents) {
                relative = b.velocityAtPoint(contact.point) -
                           a.velocityAtPoint(contact.point);
                const double tangentVelocity = glm::dot(relative, tangent);
                const double tangentMass =
                    pointEffectiveMass(a, contact.point, tangent) +
                    pointEffectiveMass(b, contact.point, tangent);
                if (tangentMass <= kEpsilon) continue;
                const Vec3 delta = tangent * (-tangentVelocity / tangentMass);
                Vec3 updated = contact.tangentImpulse + delta;
                const double maxFriction = contact.friction * contact.normalImpulse;
                const double length = glm::length(updated);
                if (length > maxFriction && length > kEpsilon)
                    updated *= maxFriction / length;
                const Vec3 applied = updated - contact.tangentImpulse;
                contact.tangentImpulse = updated;
                applyImpulseAt(a, applied, contact.point, -1.0);
                applyImpulseAt(b, applied, contact.point, 1.0);
            }
        }
        for (JointRow& row : rows) {
            const double effectiveMass = rowEffectiveMass(row);
            if (effectiveMass <= kEpsilon) continue;
            double lambda = (row.targetVelocity - rowVelocity(row)) / effectiveMass;
            const double previous = row.accumulated;
            row.accumulated = row.inequality ? std::min(0.0, previous + lambda)
                                             : previous + lambda;
            lambda = row.accumulated - previous;
            applyRowImpulse(row, lambda);
        }
    }

    // Persist warm-start state for next step. The contact cache is
    // rebuilt from this step's contacts only, so stale pairs vanish.
    contactCache_.clear();
    if (settings.warmStarting) {
        for (const Contact& contact : contacts)
            contactCache_[std::tuple{bodies_[contact.a].id, bodies_[contact.b].id,
                                     contact.feature}] =
                {contact.normalImpulse, contact.tangentImpulse};
    }
    for (JointRuntime& runtime : jointRuntime_) runtime.warm.fill(0.0);
    for (Joint& joint : joints_) joint.lastImpulse = 0.0;
    for (const JointRow& row : rows) {
        jointRuntime_[row.joint].warm[static_cast<std::size_t>(row.slot)] =
            row.accumulated;
        joints_[row.joint].lastImpulse += std::abs(row.accumulated);
    }
}

// --- Positional projection: split impulses --------------------------------
//
// Drift is removed with pseudo-velocities that are integrated into
// position/orientation once and then discarded, so the correction never
// enters the real velocity (no energy injection, unlike a pure
// Baumgarte bias) and accumulated clamping distributes the correction
// across a manifold's points instead of each point correcting the full
// penetration -- the difference between a tower standing and a tower
// being launched by its own contact points.

void PhysicsWorld::solvePositions(std::vector<Contact>& contacts, double dt) {
    if (dt <= 0.0) return;
    constexpr double kSlop = 0.001;
    constexpr double kBeta = 0.8;       // fraction of error removed/step
    constexpr double kMaxPseudoSpeed = 20.0;
    std::vector<JointRow> rows;
    buildJointRows(dt, rows);

    std::vector<Vec3> pseudoVelocity(bodies_.size(), Vec3{0.0, 0.0, 0.0});
    std::vector<Vec3> pseudoAngular(bodies_.size(), Vec3{0.0, 0.0, 0.0});
    std::vector<double> contactAccumulated(contacts.size(), 0.0);
    std::vector<double> rowAccumulated(rows.size(), 0.0);

    const auto applyPseudo = [&](std::size_t index, const Vec3& impulse,
                                 const Vec3& point, double sign) {
        const Body& body = bodies_[index];
        const double inverseMass = solverInverseMass(body);
        if (inverseMass == 0.0) return;
        pseudoVelocity[index] += impulse * (sign * inverseMass);
        pseudoAngular[index] += solverInverseInertia(body) *
                                glm::cross(point - body.position, impulse * sign);
    };
    const auto pseudoVelocityAt = [&](std::size_t index, const Vec3& point) {
        return pseudoVelocity[index] +
               glm::cross(pseudoAngular[index], point - bodies_[index].position);
    };

    for (int iteration = 0; iteration < settings.positionIterations; ++iteration) {
        for (std::size_t i = 0; i < contacts.size(); ++i) {
            Contact& contact = contacts[i];
            const double error = contact.penetration - kSlop;
            if (error <= 0.0) continue;
            const Body& a = bodies_[contact.a];
            const Body& b = bodies_[contact.b];
            const double effectiveMass =
                pointEffectiveMass(a, contact.point, contact.normal) +
                pointEffectiveMass(b, contact.point, contact.normal);
            if (effectiveMass <= kEpsilon) continue;
            const double target =
                std::min(kBeta * error / dt, kMaxPseudoSpeed);
            const double relativeNormal = glm::dot(
                pseudoVelocityAt(contact.b, contact.point) -
                    pseudoVelocityAt(contact.a, contact.point),
                contact.normal);
            double lambda = (target - relativeNormal) / effectiveMass;
            const double previous = contactAccumulated[i];
            contactAccumulated[i] = std::max(0.0, previous + lambda);
            lambda = contactAccumulated[i] - previous;
            applyPseudo(contact.a, contact.normal * lambda, contact.point, -1.0);
            applyPseudo(contact.b, contact.normal * lambda, contact.point, 1.0);
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const JointRow& row = rows[i];
            if (row.inequality && row.error <= 0.0) continue; // speculative
            if (std::abs(row.error) <= 1e-9) continue;
            double effectiveMass = 0.0;
            const int indices[2] = {row.a, row.b};
            const Vec3 points[2] = {row.pointA, row.pointB};
            for (int k = 0; k < 2; ++k) {
                if (indices[k] < 0) continue;
                const Body& body = bodies_[static_cast<std::size_t>(indices[k])];
                effectiveMass +=
                    row.angular ? glm::dot(row.direction,
                                           solverInverseInertia(body) * row.direction)
                                : pointEffectiveMass(body, points[k], row.direction);
            }
            if (effectiveMass <= kEpsilon) continue;
            const double target = std::clamp(-kBeta * row.error / dt,
                                             -kMaxPseudoSpeed, kMaxPseudoSpeed);
            const auto pseudoRowVelocity = [&] {
                if (row.angular) {
                    const Vec3 angularA =
                        row.a < 0 ? Vec3{0.0, 0.0, 0.0}
                                  : pseudoAngular[static_cast<std::size_t>(row.a)];
                    const Vec3 angularB =
                        row.b < 0 ? Vec3{0.0, 0.0, 0.0}
                                  : pseudoAngular[static_cast<std::size_t>(row.b)];
                    return glm::dot(angularB - angularA, row.direction);
                }
                const Vec3 velocityA =
                    row.a < 0 ? Vec3{0.0, 0.0, 0.0}
                              : pseudoVelocityAt(static_cast<std::size_t>(row.a),
                                                 row.pointA);
                const Vec3 velocityB =
                    row.b < 0 ? Vec3{0.0, 0.0, 0.0}
                              : pseudoVelocityAt(static_cast<std::size_t>(row.b),
                                                 row.pointB);
                return glm::dot(velocityB - velocityA, row.direction);
            };
            double lambda = (target - pseudoRowVelocity()) / effectiveMass;
            const double previous = rowAccumulated[i];
            rowAccumulated[i] = row.inequality ? std::min(0.0, previous + lambda)
                                               : previous + lambda;
            lambda = rowAccumulated[i] - previous;
            const Vec3 impulse = row.direction * lambda;
            if (row.angular) {
                if (row.a >= 0) {
                    const std::size_t index = static_cast<std::size_t>(row.a);
                    pseudoAngular[index] -=
                        solverInverseInertia(bodies_[index]) * impulse;
                }
                if (row.b >= 0) {
                    const std::size_t index = static_cast<std::size_t>(row.b);
                    pseudoAngular[index] +=
                        solverInverseInertia(bodies_[index]) * impulse;
                }
            } else {
                if (row.a >= 0)
                    applyPseudo(static_cast<std::size_t>(row.a), impulse, row.pointA,
                                -1.0);
                if (row.b >= 0)
                    applyPseudo(static_cast<std::size_t>(row.b), impulse, row.pointB,
                                1.0);
            }
        }
    }

    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (solverInverseMass(bodies_[i]) == 0.0) continue;
        bodies_[i].position += pseudoVelocity[i] * dt;
        const Vec3 deltaTheta = pseudoAngular[i] * dt;
        if (glm::dot(deltaTheta, deltaTheta) > kEpsilon) {
            const Quat omega{0.0, deltaTheta.x, deltaTheta.y, deltaTheta.z};
            bodies_[i].orientation = glm::normalize(
                bodies_[i].orientation + (omega * bodies_[i].orientation) * 0.5);
        }
    }
}

void PhysicsWorld::updateJointMeasurements(double dt) {
    for (std::size_t j = 0; j < joints_.size(); ++j) {
        Joint& joint = joints_[j];
        const JointRuntime& runtime = jointRuntime_[j];
        const JointDefinition& definition = joint.definition;
        const Vec3 pointA = anchorWorld(runtime.a, definition.anchorA);
        const Vec3 pointB = anchorWorld(runtime.b, definition.anchorB);
        const Vec3 delta = pointB - pointA;
        joint.length = glm::length(delta);
        double error = 0.0;
        switch (definition.type) {
        case JointType::Distance:
            error = definition.enableLimits
                        ? std::max({definition.minLimit - joint.length,
                                    joint.length - definition.maxLimit, 0.0})
                        : std::abs(joint.length - definition.restLength);
            joint.lastForce = dt > 0.0 ? joint.lastImpulse / dt : 0.0;
            break;
        case JointType::BallSocket:
            error = joint.length;
            joint.lastForce = dt > 0.0 ? joint.lastImpulse / dt : 0.0;
            break;
        case JointType::Hinge: {
            const Vec3 axisA = axisWorld(runtime.a, definition.axisA);
            const Vec3 axisB = axisWorld(runtime.b, definition.axisB);
            const double misalignment =
                std::acos(std::clamp(glm::dot(axisA, axisB), -1.0, 1.0));
            error = std::max(joint.length, misalignment);
            if (definition.enableLimits)
                error = std::max(error, std::max({definition.minLimit - joint.angle,
                                                  joint.angle - definition.maxLimit,
                                                  0.0}));
            joint.lastForce = dt > 0.0 ? joint.lastImpulse / dt : 0.0;
            break;
        }
        case JointType::Prismatic: {
            const Vec3 axis = normalizedOr(axisWorld(runtime.a, definition.axisA) +
                                               axisWorld(runtime.b, definition.axisB),
                                           axisWorld(runtime.b, definition.axisB));
            const Vec3 perpendicular = delta - axis * glm::dot(delta, axis);
            error = glm::length(perpendicular);
            if (definition.enableLimits)
                error = std::max(
                    error, std::max({definition.minLimit - joint.translation,
                                     joint.translation - definition.maxLimit, 0.0}));
            joint.lastForce = dt > 0.0 ? joint.lastImpulse / dt : 0.0;
            break;
        }
        case JointType::Spring: {
            const Vec3 direction = normalizedOr(delta, {0.0, 1.0, 0.0});
            const auto velocityAt = [&](int index, const Vec3& point) {
                return index < 0 ? Vec3{0.0, 0.0, 0.0}
                                 : bodies_[static_cast<std::size_t>(index)]
                                       .velocityAtPoint(point);
            };
            const double stretchRate =
                glm::dot(velocityAt(runtime.b, pointB) - velocityAt(runtime.a, pointA),
                         direction);
            joint.lastForce = std::abs(definition.stiffness *
                                           (joint.length - definition.restLength) +
                                       definition.damping * stretchRate);
            joint.lastImpulse = joint.lastForce * dt;
            error = 0.0; // force element: stretch is the point, not error
            break;
        }
        }
        joint.constraintError = joint.broken ? 0.0 : error;
        if (!joint.broken && joint.lastForce > definition.breakForce)
            breakJoint(joint.id);
    }
}

void PhysicsWorld::updateSleep(double dt) {
    // Bodies held by a joint to an awake, moving partner (or a loaded
    // spring) must not sleep out from under the constraint.
    std::vector<char> jointHeld(bodies_.size(), 0);
    for (std::size_t j = 0; j < joints_.size(); ++j) {
        if (joints_[j].broken) continue;
        const JointRuntime& runtime = jointRuntime_[j];
        const auto awakeMoving = [&](int index) {
            if (index < 0) return false;
            const Body& body = bodies_[static_cast<std::size_t>(index)];
            return !body.sleeping &&
                   glm::length(body.velocity) > settings.sleepSpeedThreshold;
        };
        const bool springLoaded = joints_[j].definition.type == JointType::Spring &&
                                  joints_[j].lastForce > 1.0;
        if (runtime.a >= 0 && (awakeMoving(runtime.b) || springLoaded))
            jointHeld[static_cast<std::size_t>(runtime.a)] = 1;
        if (runtime.b >= 0 && (awakeMoving(runtime.a) || springLoaded))
            jointHeld[static_cast<std::size_t>(runtime.b)] = 1;
    }
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        Body& body = bodies_[i];
        if (!body.isDynamic() || !body.component.allowSleep || body.sleeping) continue;
        if (jointHeld[i]) {
            sleepTimers_[i] = 0.0;
            continue;
        }
        const double speed = glm::length(body.velocity);
        const double spin = glm::length(body.angularVelocity);
        if (speed < settings.sleepSpeedThreshold &&
            spin < settings.sleepSpeedThreshold) {
            sleepTimers_[i] += dt;
            if (sleepTimers_[i] >= settings.sleepDelay) {
                body.sleeping = true;
                body.velocity = Vec3{0.0, 0.0, 0.0};
                body.angularVelocity = Vec3{0.0, 0.0, 0.0};
            }
        } else {
            sleepTimers_[i] = 0.0;
        }
    }
}

void PhysicsWorld::step(double dt) {
    if (dt <= 0.0) return;
    std::vector<Vec3> previousPositions;
    previousPositions.reserve(bodies_.size());
    for (const Body& body : bodies_) previousPositions.push_back(body.position);

    std::vector<Vec3> linear;
    std::vector<Vec3> angular;
    if (settings.integrator == Integrator::LeapfrogKdk) {
        computeAccelerations(linear, angular);
        kick(dt * 0.5, linear, angular);
        drift(dt);
        computeAccelerations(linear, angular);
        kick(dt * 0.5, linear, angular);
    } else {
        computeAccelerations(linear, angular);
        kick(dt, linear, angular);
        drift(dt);
    }
    for (Body& body : bodies_) {
        body.force = Vec3{0.0, 0.0, 0.0};
        body.torque = Vec3{0.0, 0.0, 0.0};
    }
    applyCcd(previousPositions);
    const auto pairs = broadphase();
    std::vector<Contact> contacts;
    detectContacts(pairs, dt, contacts);
    std::vector<JointRow> rows;
    buildJointRows(dt, rows);
    solveVelocity(contacts, rows, dt);
    solvePositions(contacts, dt);
    updateJointMeasurements(dt);
    // Deformables after rigid bodies: particles collide with the final
    // body transforms of this step (one-way coupling, ADR 0009).
    for (Cloth& cloth : cloths_) cloth.step(dt, settings.gravity, bodies_);
    for (SoftBody& softBody : softBodies_)
        softBody.step(dt, settings.gravity, bodies_);
    updateSleep(dt);
    lastBroadphasePairs_ = pairs.size();
    lastContactCount_ = contacts.size();
    simulatedTime_ += dt;
    ++stepCount_;
}

int PhysicsWorld::advance(double frameSeconds) {
    if (paused_ && !singleStep_) return 0;
    if (singleStep_) {
        singleStep_ = false;
        step(settings.fixedDt);
        return 1;
    }
    accumulator_ += std::min(std::max(frameSeconds, 0.0), settings.maxFrameTime);
    int steps = 0;
    while (accumulator_ >= settings.fixedDt && steps < settings.maxStepsPerAdvance) {
        step(settings.fixedDt);
        accumulator_ -= settings.fixedDt;
        ++steps;
    }
    if (steps == settings.maxStepsPerAdvance) accumulator_ = 0.0;
    return steps;
}

double PhysicsWorld::accumulatorAlpha() const {
    return settings.fixedDt > 0.0 ? accumulator_ / settings.fixedDt : 0.0;
}

Diagnostics PhysicsWorld::diagnostics() const {
    Diagnostics result;
    result.bodyCount = bodies_.size();
    result.contactCount = lastContactCount_;
    result.broadphasePairs = lastBroadphasePairs_;
    result.ccdClampCount = lastCcdClamps_;
    result.solverIterationsUsed = lastSolverIterations_;
    result.jointCount = joints_.size();
    double errorSum = 0.0;
    std::size_t errorCount = 0;
    for (const Joint& joint : joints_) {
        if (joint.broken) {
            ++result.brokenJointCount;
            continue;
        }
        if (joint.definition.type == JointType::Spring) continue;
        result.maxConstraintError =
            std::max(result.maxConstraintError, joint.constraintError);
        errorSum += joint.constraintError;
        ++errorCount;
    }
    result.meanConstraintError =
        errorCount > 0 ? errorSum / static_cast<double>(errorCount) : 0.0;
    for (const Cloth& cloth : cloths_) result.cloth.push_back(cloth.stats());
    for (const SoftBody& softBody : softBodies_)
        result.softBodies.push_back(softBody.stats());
    result.simulatedTime = simulatedTime_;
    result.stepCount = stepCount_;
    for (const Body& body : bodies_) {
        if (!body.isDynamic()) continue;
        ++result.dynamicCount;
        if (body.sleeping) ++result.sleepingCount;
        const double mass = body.component.mass;
        result.kineticEnergy += 0.5 * mass * glm::dot(body.velocity, body.velocity);
        const glm::dmat3 rotation = rotationMatrix(body.orientation);
        const Vec3 inertia = body.localInertia();
        glm::dmat3 localInertia{0.0};
        for (int axis = 0; axis < 3; ++axis) localInertia[axis][axis] = inertia[axis];
        const glm::dmat3 worldInertia = rotation * localInertia * glm::transpose(rotation);
        const Vec3 spinMomentum = worldInertia * body.angularVelocity;
        result.kineticEnergy += 0.5 * glm::dot(body.angularVelocity, spinMomentum);
        result.potentialEnergy +=
            -mass * body.component.gravityScale * glm::dot(settings.gravity, body.position);
        result.momentum += body.velocity * mass;
        result.angularMomentum +=
            glm::cross(body.position, body.velocity * mass) + spinMomentum;
    }
    if (settings.nBodyGravity) {
        for (std::size_t i = 0; i < bodies_.size(); ++i)
            for (std::size_t j = i + 1; j < bodies_.size(); ++j) {
                const Vec3 delta = bodies_[j].position - bodies_[i].position;
                const double distance =
                    std::sqrt(glm::dot(delta, delta) + settings.softeningSquared);
                result.potentialEnergy -= settings.gravitationalConstant *
                                          bodies_[i].component.mass *
                                          bodies_[j].component.mass / distance;
            }
    }
    result.totalEnergy = result.kineticEnergy + result.potentialEnergy;
    return result;
}

} // namespace nebula::physics
