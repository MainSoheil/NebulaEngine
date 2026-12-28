#pragma once

#include "nebula/physics/Physics.hpp"
#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/FrameData.hpp"
#include "nebula/renderer/Instancing.hpp"
#include "nebula/renderer/NBody.hpp"
#include "nebula/renderer/Particles.hpp"
#include "nebula/renderer/Light.hpp"
#include "nebula/renderer/Material.hpp"
#include "nebula/renderer/Mesh.hpp"
#include "nebula/scene/Camera.hpp"
#include "nebula/scene/Transform.hpp"

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace nebula {

using EntityId = std::uint64_t;
inline constexpr EntityId kNoEntity = 0;

// One object in a scene. Deliberately a plain struct with optional parts
// instead of a full ECS: at Nebula's scale this is easier to read, debug and
// serialize, and a component system can grow out of it when a real need appears.
struct Entity {
    EntityId id = kNoEntity;
    std::string name = "Entity";
    EntityId parent = kNoEntity;
    Transform transform;
    MeshPtr mesh;                        // null = draws nothing (group, light, ...)
    Material material;
    std::optional<Light> light;
    // Authored physics properties (M7). Presence makes the entity a body
    // when Play builds the runtime physics world; the simulation state
    // itself lives in physics::PhysicsWorld, never here.
    std::optional<physics::PhysicsComponent> physics;
    // Authored joints (M8): each connects this entity's body to a target
    // entity's body (or the world). Several per entity are allowed (a
    // ragdoll torso). Built into runtime joints at Play by ScenePhysics.
    std::vector<physics::JointComponent> joints;
    // Authored cloth / soft body (M8). At Play the bridge replaces the
    // entity mesh with a dynamic mesh driven by particle positions; in
    // edit mode the mesh is a static preview of the authored shape.
    std::optional<physics::ClothComponent> cloth;
    std::optional<physics::SoftBodyComponent> softBody;
    // Authored GPU particle emitter (M9). The entity transform is the
    // emitter; simulation state lives in the renderer's GPU buffer,
    // keyed by this entity's id. An entity may also carry a mesh (drawn
    // normally, e.g. a visible emitter nozzle).
    std::optional<ParticleComponent> particles;
    // Authored instanced field (M9): the entity mesh + material drawn
    // once per generated instance instead of once. Replaces the single
    // draw for this entity.
    std::optional<InstancingComponent> instancing;
    // Authored GPU N-body system (M9 stretch): a disc of bodies
    // orbiting the entity origin, simulated in a compute shader.
    std::optional<NBodyComponent> nbody;
    bool visible = true;
    bool editorOnly = false; // grid/axes helpers: hidden in play mode
    // glTF import reference, for scene serialization: instead of writing
    // imported geometry into the scene file, the serializer records the
    // model path plus which node/primitive this entity came from and
    // re-imports the model on load. Empty modelSource = not imported.
    // modelNode is the glTF node index (-1 = the import root wrapper);
    // modelPrimitive is the primitive index within that node's mesh
    // (-1 = the node entity itself, not a primitive child).
    std::string modelSource;
    int modelNode = -1;
    int modelPrimitive = -1;
};

// Owns every entity and turns them into renderer FrameData. Scene code never
// sees Vulkan or SDL; the renderer never sees entities.
class Scene {
public:
    std::string name = "Scene";
    Camera camera;
    glm::vec4 clearColor{0.015f, 0.02f, 0.035f, 1.0f};
    glm::vec3 ambientLight{0.12f, 0.13f, 0.16f};
    glm::vec3 fogColor{0.015f, 0.02f, 0.035f};
    float fogDensity = 0.0f; // 0 = fog off
    EnvironmentSettings environment; // analytic sky + sky-derived ambient
    PostSettings post;               // tone mapping + exposure
    physics::PhysicsSettings physics; // gravity/integrator for Play mode

    Entity& create(std::string entityName, EntityId parent = kNoEntity);
    Entity& createPrimitive(const std::string& primitive, glm::vec3 position = {0.0f, 0.0f, 0.0f});
    Entity& createLight(std::string entityName, Light light, glm::vec3 position);
    bool destroy(EntityId id); // destroys children too
    Entity* find(EntityId id);
    Entity* findByName(const std::string& name);
    [[nodiscard]] const Entity* find(EntityId id) const;
    [[nodiscard]] std::vector<Entity*> childrenOf(EntityId parent);
    [[nodiscard]] bool setParent(EntityId id, EntityId newParent); // false if it would cycle
    [[nodiscard]] glm::mat4 worldMatrix(EntityId id) const;
    [[nodiscard]] glm::vec3 worldPosition(EntityId id) const;
    // A deque, so Entity references stay valid when new entities are created.
    [[nodiscard]] const std::deque<Entity>& entities() const { return entities_; }
    [[nodiscard]] std::deque<Entity>& entities() { return entities_; }
    [[nodiscard]] std::size_t size() const { return entities_.size(); }
    void clear();
    // Deep copy for edit/play isolation: entities, camera and settings are
    // copied, and every distinct mesh is cloned too, so simulating (or even
    // editing vertices) in the copy can never mutate the authored scene.
    // Entity ids are preserved, so selection survives the switch.
    [[nodiscard]] Scene clone() const;

    // Fill frame with everything visible. aspect = viewport width / height.
    // deltaTime/time drive GPU particles (see FrameData); the defaults
    // (0) leave particles frozen, which is what a still preview wants.
    void buildFrame(FrameData& frame, float aspect, bool editorMode,
                    EntityId selected = kNoEntity, float deltaTime = 0.0f,
                    float time = 0.0f) const;

private:
    std::deque<Entity> entities_;
    EntityId nextId_ = 1;
};

} // namespace nebula
