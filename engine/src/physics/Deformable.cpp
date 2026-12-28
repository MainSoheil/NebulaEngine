#include "nebula/physics/Physics.hpp"

// XPBD cloth and pressure soft body (M8). See Physics.hpp for the API
// and ADR 0009 for why deformables use XPBD while rigid bodies keep
// sequential impulses. One-way coupling: particles collide with rigid
// bodies, rigid bodies do not feel particle forces.

#include <algorithm>
#include <cmath>
#include <utility>

namespace nebula::physics {
namespace {

constexpr double kEpsilon = 1e-12;

Vec3 normalizedOr(const Vec3& value, const Vec3& fallback) {
    const double length = glm::length(value);
    return length > kEpsilon ? value / length : fallback;
}

struct ParticleContact {
    std::size_t index = 0;
    Vec3 normal{0.0, 1.0, 0.0}; // push-out direction
};

// Positional push-out of particles against rigid colliders. Records the
// contact normal so the velocity update can remove incoming normal
// velocity and apply friction (inelastic particle contact; soft-body
// bounce comes from its springs/pressure, not a restitution term).
void collideParticles(std::vector<Vec3>& positions,
                      const std::vector<double>& inverseMasses, double thickness,
                      std::span<const Body> colliders,
                      std::vector<ParticleContact>& contacts) {
    contacts.clear();
    for (const Body& body : colliders) {
        if (!body.component.collide) continue;
        // Per-collider data hoisted out of the particle loop (the plane
        // normal / capsule segment / box frame do not change per
        // particle, and recomputing them dominated Debug-build cost).
        const Vec3 preparedPlaneNormal =
            body.component.shape == ShapeType::Plane
                ? normalizedOr(
                      glm::dmat3{glm::mat4_cast(glm::normalize(body.orientation))} *
                          body.component.planeNormal,
                      {0.0, 1.0, 0.0})
                : Vec3{0.0, 1.0, 0.0};
        const auto preparedSegment = body.capsuleSegment();
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (inverseMasses[i] == 0.0) continue; // pinned
            Vec3& position = positions[i];
            switch (body.component.shape) {
            case ShapeType::Plane: {
                const Vec3 normal = preparedPlaneNormal;
                const double distance = glm::dot(position - body.position, normal);
                if (distance < thickness) {
                    position += normal * (thickness - distance);
                    contacts.push_back({i, normal});
                }
                break;
            }
            case ShapeType::Sphere: {
                const Vec3 delta = position - body.position;
                const double distance = glm::length(delta);
                const double minimum = body.component.radius + thickness;
                if (distance < minimum) {
                    const Vec3 normal =
                        distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
                    position = body.position + normal * minimum;
                    contacts.push_back({i, normal});
                }
                break;
            }
            case ShapeType::Capsule: {
                const auto [segA, segB] = preparedSegment;
                const Vec3 ab = segB - segA;
                const double lengthSquared = glm::dot(ab, ab);
                const double t =
                    lengthSquared > kEpsilon
                        ? std::clamp(glm::dot(position - segA, ab) / lengthSquared, 0.0,
                                     1.0)
                        : 0.0;
                const Vec3 closest = segA + ab * t;
                const Vec3 delta = position - closest;
                const double distance = glm::length(delta);
                const double minimum = body.component.radius + thickness;
                if (distance < minimum) {
                    const Vec3 normal =
                        distance > kEpsilon ? delta / distance : Vec3{0.0, 1.0, 0.0};
                    position = closest + normal * minimum;
                    contacts.push_back({i, normal});
                }
                break;
            }
            case ShapeType::Box: {
                const Vec3 local = body.worldToLocal(position);
                const Vec3 h = body.component.halfExtents;
                const Vec3 clamped{std::clamp(local.x, -h.x, h.x),
                                   std::clamp(local.y, -h.y, h.y),
                                   std::clamp(local.z, -h.z, h.z)};
                const Vec3 outside = local - clamped;
                const double outsideDistance = glm::length(outside);
                if (outsideDistance > kEpsilon) {
                    if (outsideDistance < thickness) {
                        const Vec3 localNormal = outside / outsideDistance;
                        position = body.localToWorld(clamped + localNormal * thickness);
                        contacts.push_back(
                            {i, normalizedOr(body.localToWorld(localNormal) -
                                                 body.position,
                                             {0.0, 1.0, 0.0})});
                    }
                } else {
                    // Inside: exit through the shallowest face.
                    const Vec3 depths{h.x - std::abs(local.x), h.y - std::abs(local.y),
                                      h.z - std::abs(local.z)};
                    int axis = 0;
                    if (depths.y < depths[axis]) axis = 1;
                    if (depths.z < depths[axis]) axis = 2;
                    Vec3 pushed = local;
                    const double sign = local[axis] >= 0.0 ? 1.0 : -1.0;
                    pushed[axis] = sign * (h[axis] + thickness);
                    position = body.localToWorld(pushed);
                    Vec3 localNormal{0.0, 0.0, 0.0};
                    localNormal[axis] = sign;
                    contacts.push_back(
                        {i, normalizedOr(body.localToWorld(localNormal) - body.position,
                                         {0.0, 1.0, 0.0})});
                }
                break;
            }
            }
        }
    }
}

// After the XPBD velocity update v = (x - xPrev)/h, remove incoming
// normal velocity at contacts and damp the tangential part by friction.
void applyContactVelocity(std::vector<Vec3>& velocities,
                          const std::vector<ParticleContact>& contacts, double friction) {
    for (const ParticleContact& contact : contacts) {
        Vec3& velocity = velocities[contact.index];
        // Zero the normal component entirely: the positional push-out
        // would otherwise reappear as outgoing velocity through
        // v = (x - xPrev)/h and launch the particle. Bounce, where
        // wanted, comes from cloth/soft internal forces.
        const double normalVelocity = glm::dot(velocity, contact.normal);
        velocity -= contact.normal * normalVelocity;
        const Vec3 tangential =
            velocity - contact.normal * glm::dot(velocity, contact.normal);
        velocity -= tangential * std::clamp(friction, 0.0, 1.0);
    }
}

// One Gauss-Seidel XPBD pass over distance constraints. Lambda is reset
// per substep by the caller (small-steps XPBD: one pass per substep,
// stiffness from compliance, not iteration count). Templated on the
// constraint struct so cloth/soft pass their stored lists directly.
template <typename Constraint>
void projectDistanceConstraints(std::vector<Vec3>& positions,
                                const std::vector<double>& inverseMasses,
                                const std::vector<Constraint>& constraints,
                                std::vector<double>& lambdas, double substepDt) {
    // Scalar math rather than glm vector ops: this is the hottest loop
    // in the deformable solver and glm's functor layers are costly in
    // unoptimised (Debug) builds.
    const double invSubstepDtSquared = 1.0 / (substepDt * substepDt);
    for (std::size_t i = 0; i < constraints.size(); ++i) {
        const Constraint& constraint = constraints[i];
        const double inverseA = inverseMasses[constraint.a];
        const double inverseB = inverseMasses[constraint.b];
        const double weightSum = inverseA + inverseB;
        if (weightSum <= kEpsilon) continue;
        Vec3& positionA = positions[constraint.a];
        Vec3& positionB = positions[constraint.b];
        const double dx = positionB.x - positionA.x;
        const double dy = positionB.y - positionA.y;
        const double dz = positionB.z - positionA.z;
        const double length = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (length <= kEpsilon) continue;
        const double error = length - constraint.restLength;
        const double alphaTilde = constraint.compliance * invSubstepDtSquared;
        const double deltaLambda =
            (-error - alphaTilde * lambdas[i]) / (weightSum + alphaTilde);
        lambdas[i] += deltaLambda;
        const double scaleA = inverseA * deltaLambda / length;
        const double scaleB = inverseB * deltaLambda / length;
        positionA.x -= dx * scaleA;
        positionA.y -= dy * scaleA;
        positionA.z -= dz * scaleA;
        positionB.x += dx * scaleB;
        positionB.y += dy * scaleB;
        positionB.z += dz * scaleB;
    }
}

std::vector<Vec3> computeNormals(const std::vector<Vec3>& positions,
                                 const std::vector<std::uint32_t>& indices) {
    std::vector<Vec3> normals(positions.size(), Vec3{0.0, 0.0, 0.0});
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const Vec3& a = positions[indices[i]];
        const Vec3& b = positions[indices[i + 1]];
        const Vec3& c = positions[indices[i + 2]];
        const Vec3 faceNormal = glm::cross(b - a, c - a); // area-weighted
        normals[indices[i]] += faceNormal;
        normals[indices[i + 1]] += faceNormal;
        normals[indices[i + 2]] += faceNormal;
    }
    for (Vec3& normal : normals) normal = normalizedOr(normal, {0.0, 1.0, 0.0});
    return normals;
}

} // namespace

// --- Cloth ----------------------------------------------------------------

Cloth::Cloth(ClothDefinition definition) : definition_(std::move(definition)) {
    definition_.columns = std::max(definition_.columns, 2);
    definition_.rows = std::max(definition_.rows, 2);
    const int columns = definition_.columns;
    const int rows = definition_.rows;
    const Vec3 right = normalizedOr(definition_.right, {1.0, 0.0, 0.0});
    const Vec3 down = normalizedOr(definition_.down, {0.0, -1.0, 0.0});
    const std::size_t count =
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
    positions_.resize(count);
    velocities_.assign(count, definition_.initialVelocity);
    inverseMasses_.assign(
        count, definition_.particleMass > 0.0 ? 1.0 / definition_.particleMass : 0.0);
    pinned_.assign(count, 0);
    uvs_.resize(count);
    const auto index = [columns](int column, int row) {
        return static_cast<std::size_t>(row * columns + column);
    };
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const std::size_t i = index(column, row);
            positions_[i] = definition_.origin +
                            right * (static_cast<double>(column) * definition_.spacing) +
                            down * (static_cast<double>(row) * definition_.spacing);
            uvs_[i] = {static_cast<double>(column) / static_cast<double>(columns - 1),
                       static_cast<double>(row) / static_cast<double>(rows - 1)};
        }
    }
    if (definition_.pinTopRow)
        for (int column = 0; column < columns; ++column)
            pinned_[index(column, 0)] = 1;
    for (const int pinnedIndex : definition_.pinnedIndices)
        if (pinnedIndex >= 0 && static_cast<std::size_t>(pinnedIndex) < count)
            pinned_[static_cast<std::size_t>(pinnedIndex)] = 1;
    for (std::size_t i = 0; i < count; ++i)
        if (pinned_[i]) {
            inverseMasses_[i] = 0.0;
            velocities_[i] = Vec3{0.0, 0.0, 0.0};
        }
    previous_ = positions_;

    const auto addConstraint = [&](std::size_t a, std::size_t b, double compliance,
                                   bool structural) {
        constraints_.push_back({static_cast<std::uint32_t>(a),
                                static_cast<std::uint32_t>(b),
                                glm::length(positions_[b] - positions_[a]), compliance,
                                structural});
    };
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const std::size_t i = index(column, row);
            if (column + 1 < columns)
                addConstraint(i, index(column + 1, row),
                              definition_.structuralCompliance, true);
            if (row + 1 < rows)
                addConstraint(i, index(column, row + 1),
                              definition_.structuralCompliance, true);
            if (column + 1 < columns && row + 1 < rows) {
                addConstraint(i, index(column + 1, row + 1),
                              definition_.shearCompliance, false);
                addConstraint(index(column + 1, row), index(column, row + 1),
                              definition_.shearCompliance, false);
            }
            if (column + 2 < columns)
                addConstraint(i, index(column + 2, row), definition_.bendCompliance,
                              false);
            if (row + 2 < rows)
                addConstraint(i, index(column, row + 2), definition_.bendCompliance,
                              false);
        }
    }
    for (int row = 0; row + 1 < rows; ++row) {
        for (int column = 0; column + 1 < columns; ++column) {
            const auto a = static_cast<std::uint32_t>(index(column, row));
            const auto b = static_cast<std::uint32_t>(index(column + 1, row));
            const auto c = static_cast<std::uint32_t>(index(column, row + 1));
            const auto d = static_cast<std::uint32_t>(index(column + 1, row + 1));
            indices_.insert(indices_.end(), {a, b, c, b, d, c});
        }
    }
}

void Cloth::step(double dt, const Vec3& gravity, std::span<const Body> colliders) {
    if (dt <= 0.0) return;
    const int substeps = std::max(definition_.substeps, 1);
    const double h = dt / static_cast<double>(substeps);
    // Wind weighting from the sheet normal at the start of the step.
    const double windSpeed = glm::length(definition_.windVelocity);
    std::vector<Vec3> windNormals;
    if (windSpeed > kEpsilon) windNormals = normals();
    const Vec3 windDirection =
        windSpeed > kEpsilon ? definition_.windVelocity / windSpeed : Vec3{0.0, 0.0, 0.0};

    std::vector<double> lambdas(constraints_.size(), 0.0);
    std::vector<ParticleContact> contacts;
    const double dampingFactor = std::exp(-std::max(definition_.damping, 0.0) * h);

    for (int substep = 0; substep < substeps; ++substep) {
        for (std::size_t i = 0; i < positions_.size(); ++i) {
            if (inverseMasses_[i] == 0.0) {
                previous_[i] = positions_[i];
                velocities_[i] = Vec3{0.0, 0.0, 0.0};
                continue;
            }
            Vec3 acceleration = gravity;
            if (windSpeed > kEpsilon) {
                const double facing =
                    std::abs(glm::dot(windNormals[i], windDirection));
                acceleration += definition_.windDrag * facing *
                                (definition_.windVelocity - velocities_[i]);
            }
            velocities_[i] = (velocities_[i] + acceleration * h) * dampingFactor;
            previous_[i] = positions_[i];
            positions_[i] += velocities_[i] * h;
        }
        std::fill(lambdas.begin(), lambdas.end(), 0.0);
        projectDistanceConstraints(positions_, inverseMasses_, constraints_, lambdas, h);
        if (definition_.selfCollision) {
            // O(n^2) separation of non-neighbour particles. Documented
            // cost; intended for small sheets only.
            const double minimum = 2.0 * definition_.thickness;
            const int columns = definition_.columns;
            for (std::size_t i = 0; i < positions_.size(); ++i) {
                for (std::size_t j = i + 1; j < positions_.size(); ++j) {
                    const int columnI = static_cast<int>(i) % columns;
                    const int rowI = static_cast<int>(i) / columns;
                    const int columnJ = static_cast<int>(j) % columns;
                    const int rowJ = static_cast<int>(j) / columns;
                    if (std::abs(columnI - columnJ) <= 1 &&
                        std::abs(rowI - rowJ) <= 1)
                        continue;
                    const Vec3 delta = positions_[j] - positions_[i];
                    const double distance = glm::length(delta);
                    if (distance >= minimum || distance <= kEpsilon) continue;
                    const double weightSum = inverseMasses_[i] + inverseMasses_[j];
                    if (weightSum <= kEpsilon) continue;
                    const Vec3 push = delta / distance * (minimum - distance) / weightSum;
                    positions_[i] -= push * inverseMasses_[i];
                    positions_[j] += push * inverseMasses_[j];
                }
            }
        }
        collideParticles(positions_, inverseMasses_, definition_.thickness, colliders,
                         contacts);
        for (std::size_t i = 0; i < positions_.size(); ++i) {
            if (inverseMasses_[i] == 0.0) continue;
            velocities_[i] = (positions_[i] - previous_[i]) / h;
        }
        applyContactVelocity(velocities_, contacts, definition_.friction);
    }
}

std::vector<Vec3> Cloth::normals() const { return computeNormals(positions_, indices_); }

bool Cloth::pinned(std::size_t index) const {
    return index < pinned_.size() && pinned_[index] != 0;
}

void Cloth::setPinned(std::size_t index, bool pinned) {
    if (index >= pinned_.size()) return;
    pinned_[index] = pinned ? 1 : 0;
    inverseMasses_[index] =
        pinned ? 0.0
               : (definition_.particleMass > 0.0 ? 1.0 / definition_.particleMass : 0.0);
    if (pinned) velocities_[index] = Vec3{0.0, 0.0, 0.0};
}

ClothStats Cloth::stats() const {
    ClothStats result;
    result.particleCount = positions_.size();
    result.constraintCount = constraints_.size();
    for (const char pinned : pinned_)
        if (pinned) ++result.pinnedCount;
    double stretchSum = 0.0;
    std::size_t structuralCount = 0;
    for (const Constraint& constraint : constraints_) {
        if (!constraint.structural || constraint.restLength <= kEpsilon) continue;
        const double stretch =
            glm::length(positions_[constraint.b] - positions_[constraint.a]) /
                constraint.restLength -
            1.0;
        result.maxStretch = std::max(result.maxStretch, stretch);
        stretchSum += std::abs(stretch);
        ++structuralCount;
    }
    result.meanStretch =
        structuralCount > 0 ? stretchSum / static_cast<double>(structuralCount) : 0.0;
    for (std::size_t i = 0; i < positions_.size(); ++i) {
        if (inverseMasses_[i] == 0.0) continue;
        const double mass = 1.0 / inverseMasses_[i];
        const double speed = glm::length(velocities_[i]);
        result.kineticEnergy += 0.5 * mass * speed * speed;
        result.maxSpeed = std::max(result.maxSpeed, speed);
    }
    return result;
}

// --- Soft body --------------------------------------------------------------

SoftBody::SoftBody(SoftBodyDefinition definition) : definition_(std::move(definition)) {
    const int n = std::max(definition_.resolution, 2);
    definition_.resolution = n;
    const std::size_t count = static_cast<std::size_t>(n * n * n);
    positions_.resize(count);
    velocities_.assign(count, definition_.initialVelocity);
    inverseMasses_.assign(
        count, definition_.particleMass > 0.0 ? 1.0 / definition_.particleMass : 0.0);
    const auto index = [n](int x, int y, int z) {
        return static_cast<std::size_t>((z * n + y) * n + x);
    };
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const Vec3 fraction{
                    static_cast<double>(x) / static_cast<double>(n - 1) - 0.5,
                    static_cast<double>(y) / static_cast<double>(n - 1) - 0.5,
                    static_cast<double>(z) / static_cast<double>(n - 1) - 0.5};
                positions_[index(x, y, z)] =
                    definition_.center + fraction * definition_.size;
            }
    previous_ = positions_;

    // Lattice springs: 13 canonical neighbour directions (3 axis, 6 face
    // diagonal, 4 body diagonal). Diagonals carry shear; without them a
    // cube lattice collapses sideways like a house of cards.
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                // Keep one of each opposite pair.
                if (dz < 0 || (dz == 0 && dy < 0) || (dz == 0 && dy == 0 && dx < 0))
                    continue;
                const int diagonal = std::abs(dx) + std::abs(dy) + std::abs(dz);
                const double compliance = diagonal == 1 ? definition_.compliance
                                                        : definition_.shearCompliance;
                for (int z = 0; z < n; ++z)
                    for (int y = 0; y < n; ++y)
                        for (int x = 0; x < n; ++x) {
                            const int x2 = x + dx;
                            const int y2 = y + dy;
                            const int z2 = z + dz;
                            if (x2 < 0 || x2 >= n || y2 < 0 || y2 >= n || z2 < 0 ||
                                z2 >= n)
                                continue;
                            const std::size_t a = index(x, y, z);
                            const std::size_t b = index(x2, y2, z2);
                            constraints_.push_back(
                                {static_cast<std::uint32_t>(a),
                                 static_cast<std::uint32_t>(b),
                                 glm::length(positions_[b] - positions_[a]), compliance});
                        }
            }

    // Closed surface triangulation, outward winding per face.
    const auto quad = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d,
                          bool flip) {
        const auto ia = static_cast<std::uint32_t>(a);
        const auto ib = static_cast<std::uint32_t>(b);
        const auto ic = static_cast<std::uint32_t>(c);
        const auto id = static_cast<std::uint32_t>(d);
        if (flip)
            indices_.insert(indices_.end(), {ia, ic, ib, ib, ic, id});
        else
            indices_.insert(indices_.end(), {ia, ib, ic, ib, id, ic});
    };
    for (int i = 0; i + 1 < n; ++i) {
        for (int j = 0; j + 1 < n; ++j) {
            // z faces (a=(i,j), b=(i+1,j), c=(i,j+1), d=(i+1,j+1))
            quad(index(i, j, 0), index(i + 1, j, 0), index(i, j + 1, 0),
                 index(i + 1, j + 1, 0), true); // -z
            quad(index(i, j, n - 1), index(i + 1, j, n - 1), index(i, j + 1, n - 1),
                 index(i + 1, j + 1, n - 1), false); // +z
            // y faces (x,z)
            quad(index(i, 0, j), index(i + 1, 0, j), index(i, 0, j + 1),
                 index(i + 1, 0, j + 1), false); // -y
            quad(index(i, n - 1, j), index(i + 1, n - 1, j), index(i, n - 1, j + 1),
                 index(i + 1, n - 1, j + 1), true); // +y
            // x faces (y,z)
            quad(index(0, i, j), index(0, i + 1, j), index(0, i, j + 1),
                 index(0, i + 1, j + 1), true); // -x
            quad(index(n - 1, i, j), index(n - 1, i + 1, j), index(n - 1, i, j + 1),
                 index(n - 1, i + 1, j + 1), false); // +x
        }
    }
    restVolume_ = volume();
}

double SoftBody::volume() const {
    // Divergence theorem over the closed surface mesh.
    double sum = 0.0;
    for (std::size_t i = 0; i + 2 < indices_.size(); i += 3) {
        const Vec3& a = positions_[indices_[i]];
        const Vec3& b = positions_[indices_[i + 1]];
        const Vec3& c = positions_[indices_[i + 2]];
        sum += glm::dot(a, glm::cross(b, c));
    }
    return sum / 6.0;
}

Vec3 SoftBody::centroid() const {
    Vec3 sum{0.0, 0.0, 0.0};
    for (const Vec3& position : positions_) sum += position;
    return positions_.empty() ? sum
                              : sum / static_cast<double>(positions_.size());
}

std::vector<Vec3> SoftBody::normals() const {
    return computeNormals(positions_, indices_);
}

void SoftBody::step(double dt, const Vec3& gravity, std::span<const Body> colliders) {
    if (dt <= 0.0) return;
    const int substeps = std::max(definition_.substeps, 1);
    const double h = dt / static_cast<double>(substeps);
    std::vector<double> lambdas(constraints_.size(), 0.0);
    std::vector<ParticleContact> contacts;
    std::vector<Vec3> gradients(positions_.size());
    const double dampingFactor = std::exp(-std::max(definition_.damping, 0.0) * h);

    for (int substep = 0; substep < substeps; ++substep) {
        for (std::size_t i = 0; i < positions_.size(); ++i) {
            velocities_[i] = (velocities_[i] + gravity * h) * dampingFactor;
            previous_[i] = positions_[i];
            positions_[i] += velocities_[i] * h;
        }
        std::fill(lambdas.begin(), lambdas.end(), 0.0);
        projectDistanceConstraints(positions_, inverseMasses_, constraints_, lambdas, h);

        // Volume (pressure) constraint: C = V - V0. The exact gradient
        // of the divergence-theorem volume per surface particle is
        // (1/6) * cross of the other two triangle vertices, summed.
        double volumeLambda = 0.0;
        for (int iteration = 0; iteration < 2; ++iteration) {
            const double error = volume() - restVolume_;
            if (std::abs(error) <= 1e-12) break;
            std::fill(gradients.begin(), gradients.end(), Vec3{0.0, 0.0, 0.0});
            for (std::size_t i = 0; i + 2 < indices_.size(); i += 3) {
                const std::uint32_t ia = indices_[i];
                const std::uint32_t ib = indices_[i + 1];
                const std::uint32_t ic = indices_[i + 2];
                gradients[ia] += glm::cross(positions_[ib], positions_[ic]) / 6.0;
                gradients[ib] += glm::cross(positions_[ic], positions_[ia]) / 6.0;
                gradients[ic] += glm::cross(positions_[ia], positions_[ib]) / 6.0;
            }
            double denominator = 0.0;
            for (std::size_t i = 0; i < positions_.size(); ++i)
                denominator +=
                    inverseMasses_[i] * glm::dot(gradients[i], gradients[i]);
            const double alphaTilde = definition_.pressureCompliance / (h * h);
            denominator += alphaTilde;
            if (denominator <= kEpsilon) break;
            const double deltaLambda =
                (-error - alphaTilde * volumeLambda) / denominator;
            volumeLambda += deltaLambda;
            for (std::size_t i = 0; i < positions_.size(); ++i)
                positions_[i] += gradients[i] * (inverseMasses_[i] * deltaLambda);
        }

        collideParticles(positions_, inverseMasses_, definition_.thickness, colliders,
                         contacts);
        for (std::size_t i = 0; i < positions_.size(); ++i)
            velocities_[i] = (positions_[i] - previous_[i]) / h;
        applyContactVelocity(velocities_, contacts, definition_.friction);
    }
}

SoftBodyStats SoftBody::stats() const {
    SoftBodyStats result;
    result.particleCount = positions_.size();
    result.constraintCount = constraints_.size();
    result.volume = volume();
    result.restVolume = restVolume_;
    result.volumeRatio = restVolume_ > kEpsilon ? result.volume / restVolume_ : 1.0;
    result.centroid = centroid();
    for (const Constraint& constraint : constraints_) {
        if (constraint.restLength <= kEpsilon) continue;
        const double stretch =
            glm::length(positions_[constraint.b] - positions_[constraint.a]) /
                constraint.restLength -
            1.0;
        result.maxStretch = std::max(result.maxStretch, stretch);
    }
    for (std::size_t i = 0; i < positions_.size(); ++i) {
        if (inverseMasses_[i] == 0.0) continue;
        const double mass = 1.0 / inverseMasses_[i];
        const double speed = glm::length(velocities_[i]);
        result.kineticEnergy += 0.5 * mass * speed * speed;
        result.maxSpeed = std::max(result.maxSpeed, speed);
    }
    return result;
}

// --- World ownership --------------------------------------------------------

ClothId PhysicsWorld::addCloth(ClothDefinition definition) {
    cloths_.emplace_back(std::move(definition));
    clothIds_.push_back(nextClothId_++);
    return clothIds_.back();
}

SoftBodyId PhysicsWorld::addSoftBody(SoftBodyDefinition definition) {
    softBodies_.emplace_back(std::move(definition));
    softBodyIds_.push_back(nextSoftBodyId_++);
    return softBodyIds_.back();
}

Cloth* PhysicsWorld::findCloth(ClothId id) {
    for (std::size_t i = 0; i < clothIds_.size(); ++i)
        if (clothIds_[i] == id) return &cloths_[i];
    return nullptr;
}

const Cloth* PhysicsWorld::findCloth(ClothId id) const {
    for (std::size_t i = 0; i < clothIds_.size(); ++i)
        if (clothIds_[i] == id) return &cloths_[i];
    return nullptr;
}

SoftBody* PhysicsWorld::findSoftBody(SoftBodyId id) {
    for (std::size_t i = 0; i < softBodyIds_.size(); ++i)
        if (softBodyIds_[i] == id) return &softBodies_[i];
    return nullptr;
}

const SoftBody* PhysicsWorld::findSoftBody(SoftBodyId id) const {
    for (std::size_t i = 0; i < softBodyIds_.size(); ++i)
        if (softBodyIds_[i] == id) return &softBodies_[i];
    return nullptr;
}

} // namespace nebula::physics
