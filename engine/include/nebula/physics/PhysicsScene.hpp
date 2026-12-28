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
//
// M8: rebuild() also builds authored joints, cloth and soft bodies (after
// the bodies, because PhysicsWorld::clear() wipes all of them and joints
// need body ids). Cloth/soft entities get a dynamic mesh in the runtime
// scene: particle positions (world space, double) are cast to float
// vertices each writeBack() and the mesh version is bumped, which is the
// renderer's re-upload signal. The mesh keeps one id for its whole life
// (a fresh id per frame would leak GPU cache entries, which are never
// evicted); the renderer retires replaced buffers for one frame instead
// of waitIdle, so per-frame updates do not stall the pipeline. The upload
// itself is still a synchronous staging copy -- fine at cloth/soft sizes,
// a streaming buffer is M9 compute territory. Cloth/soft entities should
// sit at the scene root: their runtime transform is reset to identity
// because the vertices already carry world positions.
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
    [[nodiscard]] ClothId clothFor(EntityId entity) const;
    [[nodiscard]] SoftBodyId softBodyFor(EntityId entity) const;
    [[nodiscard]] std::size_t jointCount() const { return world_.joints().size(); }

private:
    PhysicsWorld world_;
    std::unordered_map<EntityId, BodyId> bodiesByEntity_;
    std::unordered_map<EntityId, ClothId> clothByEntity_;
    std::unordered_map<EntityId, SoftBodyId> softByEntity_;
};

// Static edit-mode preview meshes for authored cloth/soft components, in
// entity-local space (cloth: grid from the origin extending +X and -Y;
// soft: a box of definition.size). The editor and the scene loader assign
// these so the authored shape is visible before Play replaces them with
// the dynamic simulation mesh.
[[nodiscard]] MeshPtr makeClothPreviewMesh(const ClothComponent& component);
[[nodiscard]] MeshPtr makeSoftBodyPreviewMesh(const SoftBodyComponent& component);

} // namespace nebula::physics
