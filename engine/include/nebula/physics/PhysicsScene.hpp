#pragma once

#include "nebula/physics/Physics.hpp"
#include "nebula/scene/Scene.hpp"

#include <cstddef>
#include <unordered_map>

namespace nebula::physics {

// Bridge between scene entities and the physics world.
//
// Build it from a scene (typically the editor's runtime snapshot at Play),
// step it, and it writes body transforms back into that scene -- double
// precision state cast to float only at this boundary. The authored scene
// is never touched because the bridge only ever sees the runtime copy.
//
// Bodies are simulated in world space. Entities under transformed parents
// are supported by converting world <-> local through the parent chain,
// but a scaled or rotating parent under a dynamic body will fight the
// simulation; keep physics entities at the root where possible.
class ScenePhysics {
public:
    ScenePhysics() = default;
    explicit ScenePhysics(Scene& scene) { rebuild(scene); }

    // (Re)create the world from every entity with a physics component,
    // using authored world transforms and initial velocities.
    void rebuild(Scene& scene);
    // Step once and write transforms back into the scene.
    void step(Scene& scene, double dt);
    // Accumulator form: advance by frame time, write back once.
    int advance(Scene& scene, double frameSeconds);
    void writeBack(Scene& scene) const;

    [[nodiscard]] PhysicsWorld& world() { return world_; }
    [[nodiscard]] const PhysicsWorld& world() const { return world_; }
    [[nodiscard]] std::size_t bodyCount() const { return world_.size(); }
    [[nodiscard]] BodyId bodyFor(EntityId entity) const;

private:
    PhysicsWorld world_;
    std::unordered_map<EntityId, BodyId> bodiesByEntity_;
};

} // namespace nebula::physics
