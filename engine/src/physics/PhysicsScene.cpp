#include "nebula/physics/PhysicsScene.hpp"

#include <glm/gtc/matrix_transform.hpp>
// glm::decompose lives in an experimental extension; enable it for this
// translation unit only (same pattern as the model importer).
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/matrix_decompose.hpp>

namespace nebula::physics {
namespace {

Vec3 toDouble(const glm::vec3& value) { return {value.x, value.y, value.z}; }
glm::vec3 toFloat(const Vec3& value) {
    return {static_cast<float>(value.x), static_cast<float>(value.y),
            static_cast<float>(value.z)};
}

} // namespace

void ScenePhysics::rebuild(Scene& scene) {
    world_.clear();
    world_.settings = scene.physics;
    bodiesByEntity_.clear();
    for (const Entity& entity : scene.entities()) {
        if (!entity.physics) continue;
        const glm::mat4 world = scene.worldMatrix(entity.id);
        glm::vec3 scale{1.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 translation{0.0f};
        glm::vec3 skew{0.0f};
        glm::vec4 perspective{0.0f};
        glm::decompose(world, scale, rotation, translation, skew, perspective);
        PhysicsComponent component = *entity.physics;
        // Shape sizes are authored in local units; fold the entity scale
        // in so a scaled sphere/cube collides at its visual size. The
        // authored component itself is not modified.
        if (component.shape == ShapeType::Sphere)
            component.radius *= std::max({std::abs(scale.x), std::abs(scale.y),
                                          std::abs(scale.z)});
        if (component.shape == ShapeType::Capsule) {
            component.radius *= std::max(std::abs(scale.x), std::abs(scale.z));
            component.capsuleHalfHeight *= std::abs(scale.y);
        }
        if (component.shape == ShapeType::Box)
            component.halfExtents *= Vec3{std::abs(scale.x), std::abs(scale.y),
                                          std::abs(scale.z)};
        const BodyId id = world_.addBody(
            component, toDouble(translation),
            Quat{rotation.w, rotation.x, rotation.y, rotation.z}, entity.name);
        bodiesByEntity_.emplace(entity.id, id);
    }
}

void ScenePhysics::writeBack(Scene& scene) const {
    for (const auto& [entityId, bodyId] : bodiesByEntity_) {
        Entity* entity = scene.find(entityId);
        const Body* body = world_.find(bodyId);
        if (!entity || !body) continue;
        if (entity->parent == kNoEntity) {
            entity->transform.position = toFloat(body->position);
            entity->transform.rotation = glm::normalize(glm::quat{
                static_cast<float>(body->orientation.w),
                static_cast<float>(body->orientation.x),
                static_cast<float>(body->orientation.y),
                static_cast<float>(body->orientation.z)});
            continue;
        }
        // Convert the world result back into parent space.
        const glm::mat4 parentWorld = scene.worldMatrix(entity->parent);
        const glm::mat4 world =
            glm::translate(glm::mat4{1.0f}, toFloat(body->position)) *
            glm::mat4_cast(glm::normalize(glm::quat{
                static_cast<float>(body->orientation.w),
                static_cast<float>(body->orientation.x),
                static_cast<float>(body->orientation.y),
                static_cast<float>(body->orientation.z)})) *
            glm::scale(glm::mat4{1.0f}, entity->transform.scale);
        const glm::mat4 local = glm::inverse(parentWorld) * world;
        glm::vec3 scale{1.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 translation{0.0f};
        glm::vec3 skew{0.0f};
        glm::vec4 perspective{0.0f};
        glm::decompose(local, scale, rotation, translation, skew, perspective);
        entity->transform.position = translation;
        entity->transform.rotation = glm::normalize(rotation);
    }
}

void ScenePhysics::step(Scene& scene, double dt) {
    world_.step(dt);
    writeBack(scene);
}

int ScenePhysics::advance(Scene& scene, double frameSeconds) {
    const int steps = world_.advance(frameSeconds);
    if (steps > 0) writeBack(scene);
    return steps;
}

BodyId ScenePhysics::bodyFor(EntityId entity) const {
    const auto it = bodiesByEntity_.find(entity);
    return it != bodiesByEntity_.end() ? it->second : kNoBody;
}

} // namespace nebula::physics
