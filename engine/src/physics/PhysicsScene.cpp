#include "nebula/physics/PhysicsScene.hpp"

#include "nebula/core/Log.hpp"

#include <algorithm>
#include <memory>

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

// Decompose an entity world matrix the same way rebuild() does for
// bodies. Returns false only if glm cannot decompose (should not happen
// for authored transforms).
bool decomposeWorld(const Scene& scene, EntityId id, glm::vec3& scale,
                    glm::quat& rotation, glm::vec3& translation) {
    const glm::mat4 world = scene.worldMatrix(id);
    glm::vec3 skew{0.0f};
    glm::vec4 perspective{0.0f};
    return glm::decompose(world, scale, rotation, translation, skew, perspective);
}

// Fill a dynamic mesh from particle state. Positions/normals are world
// space doubles cast to float here -- the one place precision is dropped,
// exactly like body transforms. Indices/uvs are set once at rebuild; only
// positions and normals change per frame.
void fillDynamicMesh(MeshData& mesh, const std::vector<Vec3>& positions,
                     const std::vector<Vec3>& normals,
                     const std::vector<Vec2>* uvs) {
    mesh.vertices.resize(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        Vertex& vertex = mesh.vertices[i];
        vertex.position = toFloat(positions[i]);
        const Vec3 normal = i < normals.size() ? normals[i] : Vec3{0.0, 1.0, 0.0};
        const double length = glm::length(normal);
        vertex.normal = length > 1e-12 ? toFloat(normal / length)
                                       : glm::vec3{0.0f, 1.0f, 0.0f};
        vertex.color = glm::vec4{1.0f};
        vertex.uv = uvs && i < uvs->size()
                        ? glm::vec2{static_cast<float>((*uvs)[i].x),
                                    static_cast<float>((*uvs)[i].y)}
                        : glm::vec2{0.0f};
    }
    mesh.touch(); // version bump = renderer re-upload (buffers retired)
}

} // namespace

MeshPtr makeClothPreviewMesh(const ClothComponent& component) {
    const ClothDefinition& def = component.definition;
    auto mesh = std::make_shared<MeshData>("Cloth");
    const int columns = std::max(def.columns, 2);
    const int rows = std::max(def.rows, 2);
    const float spacing = static_cast<float>(def.spacing);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            Vertex vertex;
            vertex.position = {static_cast<float>(column) * spacing,
                               -static_cast<float>(row) * spacing, 0.0f};
            vertex.normal = {0.0f, 0.0f, 1.0f};
            vertex.uv = {static_cast<float>(column) / static_cast<float>(columns - 1),
                         1.0f - static_cast<float>(row) / static_cast<float>(rows - 1)};
            mesh->vertices.push_back(vertex);
        }
    }
    for (int row = 0; row + 1 < rows; ++row) {
        for (int column = 0; column + 1 < columns; ++column) {
            const auto a = static_cast<std::uint32_t>(row * columns + column);
            const auto b = a + 1;
            const auto c = a + static_cast<std::uint32_t>(columns);
            const auto d = c + 1;
            mesh->indices.insert(mesh->indices.end(), {a, b, c, b, d, c});
        }
    }
    return mesh;
}

MeshPtr makeSoftBodyPreviewMesh(const SoftBodyComponent& component) {
    MeshPtr mesh = makeCube(1.0f);
    mesh->name = "SoftBody";
    const Vec3& size = component.definition.size;
    for (Vertex& vertex : mesh->vertices)
        vertex.position *= glm::vec3{static_cast<float>(size.x),
                                     static_cast<float>(size.y),
                                     static_cast<float>(size.z)};
    return mesh;
}

void ScenePhysics::rebuild(Scene& scene) {
    world_.clear();
    world_.settings = scene.physics;
    bodiesByEntity_.clear();
    clothByEntity_.clear();
    softByEntity_.clear();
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

    // Joints (M8), after every body exists. A joint whose owner or target
    // has no physics body is skipped with a warning, never a crash: the
    // authored scene may be mid-edit.
    for (const Entity& entity : scene.entities()) {
        for (const JointComponent& authored : entity.joints) {
            const BodyId bodyA = bodyFor(entity.id);
            if (bodyA == kNoBody) {
                log::warn("ScenePhysics: joint on '{}' skipped: the entity has no "
                          "physics body",
                          entity.name);
                continue;
            }
            BodyId bodyB = kNoBody; // empty target = world frame
            if (!authored.target.empty() || authored.targetEntity != 0) {
                const Entity* target = nullptr;
                if (authored.targetEntity != 0)
                    target = scene.find(authored.targetEntity);
                if (!target && !authored.target.empty()) {
                    for (const Entity& candidate : scene.entities())
                        if (candidate.name == authored.target) {
                            target = &candidate;
                            break;
                        }
                }
                if (!target) {
                    log::warn("ScenePhysics: joint on '{}' skipped: target '{}' not "
                              "found",
                              entity.name, authored.target);
                    continue;
                }
                bodyB = bodyFor(target->id);
                if (bodyB == kNoBody) {
                    log::warn("ScenePhysics: joint on '{}' skipped: target '{}' has "
                              "no physics body",
                              entity.name, target->name);
                    continue;
                }
            }
            JointDefinition definition;
            definition.type = authored.type;
            definition.bodyA = bodyA;
            definition.bodyB = bodyB;
            definition.anchorA = authored.anchor;
            definition.anchorB = authored.targetAnchor;
            definition.axisA = authored.axis;
            definition.axisB = authored.targetAxis;
            definition.restLength = authored.restLength;
            definition.enableLimits = authored.enableLimits;
            definition.minLimit = authored.minLimit;
            definition.maxLimit = authored.maxLimit;
            definition.stiffness = authored.stiffness;
            definition.damping = authored.damping;
            definition.breakForce = authored.breakForce;
            definition.baumgarte = authored.baumgarte;
            definition.name = entity.name;
            if (world_.addJoint(definition) == kNoJoint)
                log::warn("ScenePhysics: joint on '{}' was rejected by the world",
                          entity.name);
        }
    }

    // Cloth and soft bodies (M8). The entity transform authors placement;
    // the runtime entity gets a fresh dynamic mesh (world-space vertices,
    // identity transform in writeBack). This mutates only the runtime
    // snapshot the bridge was handed.
    for (Entity& entity : scene.entities()) {
        if (entity.cloth) {
            glm::vec3 scale{1.0f};
            glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3 translation{0.0f};
            (void)decomposeWorld(scene, entity.id, scale, rotation, translation);
            ClothDefinition definition = entity.cloth->definition;
            definition.origin = toDouble(translation);
            definition.right = toDouble(rotation * glm::vec3{1.0f, 0.0f, 0.0f});
            definition.down = toDouble(rotation * glm::vec3{0.0f, -1.0f, 0.0f});
            definition.spacing *= std::abs(scale.x);
            if (definition.name.empty()) definition.name = entity.name;
            const ClothId id = world_.addCloth(definition);
            clothByEntity_.emplace(entity.id, id);
            const Cloth* cloth = world_.findCloth(id);
            auto mesh = std::make_shared<MeshData>("Cloth");
            if (cloth) mesh->indices = cloth->indices();
            entity.mesh = mesh;
            // A sheet has no back face of its own; render both sides
            // unless the author already chose a material treatment.
            entity.material.doubleSided = true;
        }
        if (entity.softBody) {
            glm::vec3 scale{1.0f};
            glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3 translation{0.0f};
            (void)decomposeWorld(scene, entity.id, scale, rotation, translation);
            SoftBodyDefinition definition = entity.softBody->definition;
            definition.center = toDouble(translation);
            definition.size *= Vec3{std::abs(scale.x), std::abs(scale.y),
                                    std::abs(scale.z)};
            if (definition.name.empty()) definition.name = entity.name;
            const SoftBodyId id = world_.addSoftBody(definition);
            softByEntity_.emplace(entity.id, id);
            const SoftBody* soft = world_.findSoftBody(id);
            auto mesh = std::make_shared<MeshData>("SoftBody");
            if (soft) mesh->indices = soft->indices();
            entity.mesh = mesh;
        }
    }
    // One write-back so cloth/soft meshes (and identity transforms) are
    // correct on the first rendered frame, even if Play starts paused.
    writeBack(scene);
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

    // Dynamic cloth/soft meshes (M8): world-space particle positions into
    // the runtime entity's mesh, transform reset to identity. Only the
    // runtime snapshot is touched; the authored preview mesh is a
    // different MeshData (scene clone) and is never written here.
    for (const auto& [entityId, clothId] : clothByEntity_) {
        Entity* entity = scene.find(entityId);
        const Cloth* cloth = world_.findCloth(clothId);
        if (!entity || !cloth || !entity->mesh) continue;
        entity->transform.position = glm::vec3{0.0f};
        entity->transform.rotation = glm::quat{1.0f, 0.0f, 0.0f, 0.0f};
        entity->transform.scale = glm::vec3{1.0f};
        fillDynamicMesh(*entity->mesh, cloth->positions(), cloth->normals(),
                        &cloth->uvs());
    }
    for (const auto& [entityId, softId] : softByEntity_) {
        Entity* entity = scene.find(entityId);
        const SoftBody* soft = world_.findSoftBody(softId);
        if (!entity || !soft || !entity->mesh) continue;
        entity->transform.position = glm::vec3{0.0f};
        entity->transform.rotation = glm::quat{1.0f, 0.0f, 0.0f, 0.0f};
        entity->transform.scale = glm::vec3{1.0f};
        fillDynamicMesh(*entity->mesh, soft->positions(), soft->normals(), nullptr);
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

ClothId ScenePhysics::clothFor(EntityId entity) const {
    const auto it = clothByEntity_.find(entity);
    return it != clothByEntity_.end() ? it->second : kNoCloth;
}

SoftBodyId ScenePhysics::softBodyFor(EntityId entity) const {
    const auto it = softByEntity_.find(entity);
    return it != softByEntity_.end() ? it->second : kNoSoftBody;
}

} // namespace nebula::physics
