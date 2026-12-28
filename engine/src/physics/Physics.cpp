#include "nebula/physics/Physics.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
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

// Support point of a box in a world direction (for box-box contact points).
Vec3 boxSupport(const Body& body, const Vec3& direction) {
    const glm::dmat3 rotation = rotationMatrix(body.orientation);
    const Vec3 local = glm::transpose(rotation) * direction;
    const Vec3 h = body.component.halfExtents;
    const Vec3 corner{local.x >= 0.0 ? h.x : -h.x, local.y >= 0.0 ? h.y : -h.y,
                      local.z >= 0.0 ? h.z : -h.z};
    return body.position + rotation * corner;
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
    sleepTimers_.clear();
    nextId_ = 1;
    accumulator_ = 0.0;
    simulatedTime_ = 0.0;
    stepCount_ = 0;
    lastContactCount_ = 0;
    lastBroadphasePairs_ = 0;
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
    if (!settings.nBodyGravity) return;
    // Pairwise, equal and opposite: momentum is conserved to round-off
    // regardless of integrator, because every force is applied twice with
    // opposite signs. O(n^2) -- see docs for measured body counts and the
    // Barnes-Hut note for when this stops being enough.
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
        // q' = 1/2 * (0, omega) * q for world-space angular velocity.
        const Quat omega{0.0, body.angularVelocity.x, body.angularVelocity.y,
                         body.angularVelocity.z};
        body.orientation =
            glm::normalize(body.orientation + (omega * body.orientation) * (0.5 * dt));
    }
}

std::vector<std::pair<std::size_t, std::size_t>> PhysicsWorld::broadphase() const {
    // Sweep and prune on the X axis: sort interval starts, keep an active
    // list, emit pairs whose Y/Z intervals also overlap. Deterministic
    // (ties broken by body index), O(n log n + pairs), and simple enough
    // to verify by reading -- the right trade at Nebula's body counts.
    // Planes are infinite: they pair with everything collidable.
    struct Interval {
        double minX;
        double maxX;
        std::size_t index;
    };
    std::vector<Interval> intervals;
    std::vector<std::size_t> planes;
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (!bodies_[i].component.collide) continue;
        if (bodies_[i].component.shape == ShapeType::Plane) {
            planes.push_back(i);
            continue;
        }
        const double extent = bodies_[i].aabbHalfExtents().x;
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
            if (std::abs(a.position.y - b.position.y) <= ea.y + eb.y &&
                std::abs(a.position.z - b.position.z) <= ea.z + eb.z) {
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
    // Two immovable bodies never need a contact.
    std::erase_if(pairs, [this](const std::pair<std::size_t, std::size_t>& pair) {
        return effectiveInverseMass(bodies_[pair.first]) == 0.0 &&
               effectiveInverseMass(bodies_[pair.second]) == 0.0 &&
               bodies_[pair.first].component.type != BodyType::Kinematic &&
               bodies_[pair.second].component.type != BodyType::Kinematic;
    });
    return pairs;
}

namespace {

struct RawContact {
    Vec3 normal; // from a toward b
    Vec3 point;
    double penetration;
};

void sphereSphere(const Body& a, const Body& b, std::vector<RawContact>& out) {
    const Vec3 delta = b.position - a.position;
    const double radiusSum = a.component.radius + b.component.radius;
    const double distanceSquared = glm::dot(delta, delta);
    if (distanceSquared >= radiusSum * radiusSum) return;
    const double distance = std::sqrt(distanceSquared);
    const Vec3 normal = distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
    out.push_back({normal, a.position + normal * (a.component.radius - (radiusSum - distance) * 0.5),
                   radiusSum - distance});
}

// Plane a, sphere b.
void planeSphere(const Body& plane, const Body& sphere, std::vector<RawContact>& out) {
    const Vec3 normal = normalizedOr(
        rotationMatrix(plane.orientation) * plane.component.planeNormal, {0.0, 1.0, 0.0});
    const double distance = glm::dot(sphere.position - plane.position, normal);
    if (distance >= sphere.component.radius) return;
    out.push_back({normal, sphere.position - normal * sphere.component.radius,
                   sphere.component.radius - distance});
}

// Plane a, box b: one contact per corner below the plane (up to 4), which
// is what lets a box rest flat instead of rocking on a single point.
void planeBox(const Body& plane, const Body& box, std::vector<RawContact>& out) {
    const Vec3 normal = normalizedOr(
        rotationMatrix(plane.orientation) * plane.component.planeNormal, {0.0, 1.0, 0.0});
    const glm::dmat3 rotation = rotationMatrix(box.orientation);
    const Vec3 h = box.component.halfExtents;
    for (int corner = 0; corner < 8; ++corner) {
        const Vec3 local{(corner & 1) ? h.x : -h.x, (corner & 2) ? h.y : -h.y,
                         (corner & 4) ? h.z : -h.z};
        const Vec3 world = box.position + rotation * local;
        const double distance = glm::dot(world - plane.position, normal);
        if (distance < 0.0) out.push_back({normal, world, -distance});
    }
}

// Sphere a, box b.
void sphereBox(const Body& sphere, const Body& box, std::vector<RawContact>& out) {
    const glm::dmat3 rotation = rotationMatrix(box.orientation);
    const Vec3 local = glm::transpose(rotation) * (sphere.position - box.position);
    const Vec3 h = box.component.halfExtents;
    const Vec3 clamped{std::clamp(local.x, -h.x, h.x), std::clamp(local.y, -h.y, h.y),
                       std::clamp(local.z, -h.z, h.z)};
    if (glm::dot(local - clamped, local - clamped) > kEpsilon) {
        const Vec3 closestWorld = box.position + rotation * clamped;
        const Vec3 delta = sphere.position - closestWorld;
        const double distance = glm::length(delta);
        if (distance >= sphere.component.radius) return;
        // Normal points from sphere (a) toward box (b): into the box.
        const Vec3 normal =
            distance > kEpsilon ? -delta / distance : Vec3{0.0, -1.0, 0.0};
        out.push_back({normal, closestWorld, sphere.component.radius - distance});
        return;
    }
    // Centre inside the box: push out along the shallowest face.
    const Vec3 depths{h.x - std::abs(local.x), h.y - std::abs(local.y),
                      h.z - std::abs(local.z)};
    int axis = 0;
    if (depths.y < depths[axis]) axis = 1;
    if (depths.z < depths[axis]) axis = 2;
    Vec3 localNormal{0.0, 0.0, 0.0};
    localNormal[axis] = local[axis] >= 0.0 ? 1.0 : -1.0;
    const Vec3 outward = rotation * localNormal; // from box toward sphere
    out.push_back({-outward, sphere.position, depths[axis] + sphere.component.radius});
}

// Box a, box b: separating-axis test over 15 axes. The contact point is
// the midpoint of the two support points -- an approximation (a full
// clipping manifold is future work), adequate for stacking demos and
// documented as such.
void boxBox(const Body& a, const Body& b, std::vector<RawContact>& out) {
    const glm::dmat3 ra = rotationMatrix(a.orientation);
    const glm::dmat3 rb = rotationMatrix(b.orientation);
    const Vec3 delta = b.position - a.position;
    std::vector<Vec3> axes;
    for (int i = 0; i < 3; ++i) axes.push_back(ra[i]);
    for (int i = 0; i < 3; ++i) axes.push_back(rb[i]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const Vec3 axis = glm::cross(ra[i], rb[j]);
            if (glm::dot(axis, axis) > 1e-10) axes.push_back(glm::normalize(axis));
        }
    const auto projectedRadius = [](const glm::dmat3& rotation, const Vec3& halfExtents,
                                    const Vec3& axis) {
        return halfExtents.x * std::abs(glm::dot(rotation[0], axis)) +
               halfExtents.y * std::abs(glm::dot(rotation[1], axis)) +
               halfExtents.z * std::abs(glm::dot(rotation[2], axis));
    };
    double minOverlap = std::numeric_limits<double>::max();
    Vec3 bestAxis{0.0, 1.0, 0.0};
    for (const Vec3& axis : axes) {
        const double overlap = projectedRadius(ra, a.component.halfExtents, axis) +
                               projectedRadius(rb, b.component.halfExtents, axis) -
                               std::abs(glm::dot(delta, axis));
        if (overlap < 0.0) return; // separated
        if (overlap < minOverlap) {
            minOverlap = overlap;
            bestAxis = glm::dot(delta, axis) >= 0.0 ? axis : -axis;
        }
    }
    const Vec3 point = (boxSupport(a, bestAxis) + boxSupport(b, -bestAxis)) * 0.5;
    out.push_back({bestAxis, point, minOverlap});
}

void flipContacts(std::vector<RawContact>& contacts) {
    for (RawContact& contact : contacts) contact.normal = -contact.normal;
}

} // namespace

void PhysicsWorld::detectContacts(
    const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
    std::vector<Contact>& contacts) {
    contacts.clear();
    std::vector<RawContact> raw;
    for (const auto& [ia, ib] : pairs) {
        const Body& a = bodies_[ia];
        const Body& b = bodies_[ib];
        raw.clear();
        const ShapeType sa = a.component.shape;
        const ShapeType sb = b.component.shape;
        if (sa == ShapeType::Sphere && sb == ShapeType::Sphere) sphereSphere(a, b, raw);
        else if (sa == ShapeType::Plane && sb == ShapeType::Sphere) planeSphere(a, b, raw);
        else if (sa == ShapeType::Sphere && sb == ShapeType::Plane) {
            planeSphere(b, a, raw);
            flipContacts(raw);
        } else if (sa == ShapeType::Plane && sb == ShapeType::Box) planeBox(a, b, raw);
        else if (sa == ShapeType::Box && sb == ShapeType::Plane) {
            planeBox(b, a, raw);
            flipContacts(raw);
        } else if (sa == ShapeType::Sphere && sb == ShapeType::Box) sphereBox(a, b, raw);
        else if (sa == ShapeType::Box && sb == ShapeType::Sphere) {
            sphereBox(b, a, raw);
            flipContacts(raw);
        } else if (sa == ShapeType::Box && sb == ShapeType::Box) boxBox(a, b, raw);
        // Plane-plane: no contact (parallel half-spaces).

        for (const RawContact& found : raw) {
            Contact contact;
            contact.a = ia;
            contact.b = ib;
            contact.normal = found.normal;
            contact.point = found.point;
            contact.penetration = found.penetration;
            contact.restitution =
                std::sqrt(a.component.restitution * b.component.restitution);
            contact.friction = std::sqrt(a.component.friction * b.component.friction);
            // Restitution target from the pre-solve approach speed; slow
            // contacts get no bounce, which keeps resting bodies quiet.
            const Vec3 relative = b.velocityAtPoint(found.point) -
                                  a.velocityAtPoint(found.point);
            const double normalVelocity = glm::dot(relative, found.normal);
            contact.velocityBias =
                normalVelocity < -1.0 ? -contact.restitution * normalVelocity : 0.0;
            contacts.push_back(contact);

            // Wake a sleeping body if the other is actually approaching.
            if (normalVelocity < -0.25) {
                if (bodies_[ia].sleeping) wake(bodies_[ia].id);
                if (bodies_[ib].sleeping) wake(bodies_[ib].id);
            }
        }
    }
}

void PhysicsWorld::solveContacts(std::vector<Contact>& contacts, double /*dt*/) {
    if (contacts.empty()) return;
    const auto applyImpulse = [this](Body& body, const Vec3& impulse, const Vec3& point,
                                     double sign) {
        const double inverseMass = effectiveInverseMass(body);
        if (inverseMass == 0.0) return;
        body.velocity += impulse * (sign * inverseMass);
        body.angularVelocity += effectiveInverseInertia(body) *
                                glm::cross(point - body.position, impulse * sign);
    };
    const auto effectiveMass = [this](const Body& body, const Vec3& point,
                                      const Vec3& direction) {
        const double inverseMass = effectiveInverseMass(body);
        if (inverseMass == 0.0) return 0.0;
        const Vec3 r = point - body.position;
        const Vec3 angular = glm::cross(effectiveInverseInertia(body) *
                                            glm::cross(r, direction),
                                        r);
        return inverseMass + glm::dot(direction, angular);
    };

    for (int iteration = 0; iteration < settings.solverIterations; ++iteration) {
        for (Contact& contact : contacts) {
            Body& a = bodies_[contact.a];
            Body& b = bodies_[contact.b];
            const double inverseMassSum = effectiveMass(a, contact.point, contact.normal) +
                                          effectiveMass(b, contact.point, contact.normal);
            if (inverseMassSum <= kEpsilon) continue;

            // Normal impulse with accumulated clamping (never pulls).
            Vec3 relative = b.velocityAtPoint(contact.point) -
                            a.velocityAtPoint(contact.point);
            const double normalVelocity = glm::dot(relative, contact.normal);
            double lambda = (contact.velocityBias - normalVelocity) / inverseMassSum;
            const double previous = contact.normalImpulse;
            contact.normalImpulse = std::max(0.0, previous + lambda);
            lambda = contact.normalImpulse - previous;
            applyImpulse(a, contact.normal * lambda, contact.point, -1.0);
            applyImpulse(b, contact.normal * lambda, contact.point, 1.0);

            // Coulomb friction along the tangent, clamped by mu * normal.
            relative = b.velocityAtPoint(contact.point) - a.velocityAtPoint(contact.point);
            const Vec3 tangentVelocity =
                relative - contact.normal * glm::dot(relative, contact.normal);
            const double tangentSpeed = glm::length(tangentVelocity);
            if (tangentSpeed > kEpsilon) {
                contact.tangent = tangentVelocity / tangentSpeed;
                const double tangentMass =
                    effectiveMass(a, contact.point, contact.tangent) +
                    effectiveMass(b, contact.point, contact.tangent);
                if (tangentMass > kEpsilon) {
                    double frictionLambda = -tangentSpeed / tangentMass;
                    const double maxFriction = contact.friction * contact.normalImpulse;
                    const double previousTangent = contact.tangentImpulse;
                    contact.tangentImpulse =
                        std::clamp(previousTangent + frictionLambda, -maxFriction,
                                   maxFriction);
                    frictionLambda = contact.tangentImpulse - previousTangent;
                    applyImpulse(a, contact.tangent * frictionLambda, contact.point, -1.0);
                    applyImpulse(b, contact.tangent * frictionLambda, contact.point, 1.0);
                }
            }
        }
    }

    // Positional correction (split by inverse mass, small slop so resting
    // contacts do not jitter). Split impulses would be cleaner; this is
    // the documented foundation-level choice.
    constexpr double kPercent = 0.8;
    constexpr double kSlop = 0.001;
    for (const Contact& contact : contacts) {
        Body& a = bodies_[contact.a];
        Body& b = bodies_[contact.b];
        const double inverseA = effectiveInverseMass(a);
        const double inverseB = effectiveInverseMass(b);
        const double sum = inverseA + inverseB;
        if (sum <= kEpsilon) continue;
        const double magnitude =
            std::max(contact.penetration - kSlop, 0.0) / sum * kPercent;
        a.position -= contact.normal * (magnitude * inverseA);
        b.position += contact.normal * (magnitude * inverseB);
    }
}

void PhysicsWorld::updateSleep(double dt) {
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        Body& body = bodies_[i];
        if (!body.isDynamic() || !body.component.allowSleep || body.sleeping) continue;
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
    std::vector<Vec3> linear;
    std::vector<Vec3> angular;
    if (settings.integrator == Integrator::LeapfrogKdk) {
        computeAccelerations(linear, angular);
        kick(dt * 0.5, linear, angular);
        drift(dt);
        // External force/torque accumulators apply to both half-kicks of
        // this step, then clear. Gravity is recomputed at the new
        // positions -- that recomputation is the whole point of KDK.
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
    const auto pairs = broadphase();
    std::vector<Contact> contacts;
    detectContacts(pairs, contacts);
    solveContacts(contacts, dt);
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
    // Clamp both the incoming frame time and the number of catch-up steps:
    // a hitching frame slows simulation time instead of spiralling.
    accumulator_ += std::min(std::max(frameSeconds, 0.0), settings.maxFrameTime);
    int steps = 0;
    while (accumulator_ >= settings.fixedDt && steps < settings.maxStepsPerAdvance) {
        step(settings.fixedDt);
        accumulator_ -= settings.fixedDt;
        ++steps;
    }
    if (steps == settings.maxStepsPerAdvance) accumulator_ = 0.0; // drop backlog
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
