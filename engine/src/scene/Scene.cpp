#include "nebula/scene/Scene.hpp"

#include "nebula/core/Log.hpp"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <utility>

namespace nebula {

Entity& Scene::create(std::string entityName, EntityId parent) {
    Entity entity;
    entity.id = nextId_++;
    entity.name = std::move(entityName);
    entity.parent = parent;
    entities_.push_back(std::move(entity));
    return entities_.back();
}

Entity& Scene::createPrimitive(const std::string& primitive, glm::vec3 position) {
    Entity& entity = create(primitive);
    entity.mesh = makePrimitive(primitive);
    if (!entity.mesh) log::warn("Scene: unknown primitive '{}'", primitive);
    entity.transform.position = position;
    return entity;
}

Entity& Scene::createLight(std::string entityName, Light light, glm::vec3 position) {
    Entity& entity = create(std::move(entityName));
    entity.light = light;
    entity.transform.position = position;
    return entity;
}

Entity* Scene::find(EntityId id) {
    for (Entity& entity : entities_)
        if (entity.id == id) return &entity;
    return nullptr;
}

Entity* Scene::findByName(const std::string& entityName) {
    for (Entity& entity : entities_)
        if (entity.name == entityName) return &entity;
    return nullptr;
}

const Entity* Scene::find(EntityId id) const {
    for (const Entity& entity : entities_)
        if (entity.id == id) return &entity;
    return nullptr;
}

std::vector<Entity*> Scene::childrenOf(EntityId parent) {
    std::vector<Entity*> result;
    for (Entity& entity : entities_)
        if (entity.parent == parent) result.push_back(&entity);
    return result;
}

bool Scene::destroy(EntityId id) {
    if (!find(id)) return false;
    // Collect the whole subtree first; erasing while walking would invalidate it.
    std::vector<EntityId> doomed{id};
    for (std::size_t i = 0; i < doomed.size(); ++i)
        for (const Entity& entity : entities_)
            if (entity.parent == doomed[i]) doomed.push_back(entity.id);
    std::erase_if(entities_, [&doomed](const Entity& entity) {
        return std::ranges::find(doomed, entity.id) != doomed.end();
    });
    return true;
}

bool Scene::setParent(EntityId id, EntityId newParent) {
    Entity* entity = find(id);
    if (!entity || id == newParent) return false;
    // Walking up from the new parent must never reach the entity itself.
    for (EntityId cursor = newParent; cursor != kNoEntity;) {
        if (cursor == id) return false;
        const Entity* parent = find(cursor);
        if (!parent) return false;
        cursor = parent->parent;
    }
    entity->parent = newParent;
    return true;
}

glm::mat4 Scene::worldMatrix(EntityId id) const {
    const Entity* entity = find(id);
    if (!entity) return glm::mat4{1.0f};
    glm::mat4 result = entity->transform.matrix();
    // Parents are few and scenes are small; walking up each time keeps the code
    // obviously correct. Cache later if profiling ever asks for it.
    for (EntityId cursor = entity->parent; cursor != kNoEntity;) {
        const Entity* parent = find(cursor);
        if (!parent) break;
        result = parent->transform.matrix() * result;
        cursor = parent->parent;
    }
    return result;
}

glm::vec3 Scene::worldPosition(EntityId id) const {
    return glm::vec3{worldMatrix(id)[3]};
}

void Scene::clear() {
    entities_.clear();
    nextId_ = 1;
}

void Scene::buildFrame(FrameData& frame, float aspect, bool editorMode, EntityId selected,
                       float deltaTime, float time) const {
    frame.clear();
    frame.deltaTime = deltaTime;
    frame.time = time;
    frame.clearColor = clearColor;
    frame.view = camera.viewMatrix();
    frame.projection = camera.projectionMatrix(aspect);
    frame.cameraPosition = camera.transform.position;
    frame.ambientLight = ambientLight;
    frame.fogColor = fogColor;
    frame.fogDensity = fogDensity;
    frame.environment = environment;
    frame.post = post;

    // World matrices in one pass. Entities are stored in creation order and a
    // parent is always created before its children, so parents resolve first;
    // the fallback keeps reparented entities correct regardless.
    std::unordered_map<EntityId, glm::mat4> world;
    world.reserve(entities_.size());
    for (const Entity& entity : entities_) {
        glm::mat4 matrix = entity.transform.matrix();
        if (entity.parent != kNoEntity) {
            const auto it = world.find(entity.parent);
            matrix = (it != world.end() ? it->second : worldMatrix(entity.parent)) * matrix;
        }
        world.emplace(entity.id, matrix);
    }

    for (const Entity& entity : entities_) {
        if (!entity.visible || (entity.editorOnly && !editorMode)) continue;
        const glm::mat4& entityWorld = world[entity.id];
        if (entity.instancing && entity.mesh) {
            // Instancing replaces the single draw: same mesh/material,
            // one draw call for the whole generated field.
            InstancedDrawItem item;
            item.mesh = entity.mesh;
            item.material = entity.material;
            item.instances = generateInstances(*entity.instancing, entityWorld);
            item.boundsCenter = glm::vec3{entityWorld[3]};
            const float worldScale = std::max({glm::length(glm::vec3{entityWorld[0]}),
                                               glm::length(glm::vec3{entityWorld[1]}),
                                               glm::length(glm::vec3{entityWorld[2]})});
            item.boundsRadius =
                entity.instancing->boundsRadius(entity.mesh->bounds().radius()) * worldScale;
            item.castShadow = entity.instancing->castShadow;
            item.selected = entity.id == selected;
            frame.instancedItems.push_back(std::move(item));
        } else if (entity.mesh) {
            frame.items.push_back({entity.mesh, entityWorld, entity.material, entity.id == selected});
        }
        if (entity.particles) {
            ParticleDrawItem item;
            item.id = entity.id;
            item.config = *entity.particles;
            item.emitterWorld = entityWorld;
            item.boundsCenter = glm::vec3{entityWorld[3]};
            item.boundsRadius = entity.particles->autoCullingRadius();
            item.selected = entity.id == selected;
            frame.particleSystems.push_back(item);
        }
        if (entity.nbody) {
            NBodyDrawItem item;
            item.id = entity.id;
            item.config = *entity.nbody;
            item.emitterWorld = entityWorld;
            item.boundsCenter = glm::vec3{entityWorld[3]};
            item.boundsRadius = entity.nbody->discRadius * 1.6f + 1.0f;
            item.selected = entity.id == selected;
            frame.nbodySystems.push_back(item);
        }
        if (entity.light && frame.lights.size() < FrameData::kMaxLights) {
            Light light = *entity.light;
            light.position = glm::vec3{world[entity.id][3]};
            // Light direction follows the entity rotation, so rotating a light
            // entity in the editor aims it. Directional lights start pointing
            // down their local -Z unless the author set a direction explicitly.
            const glm::mat3 rotation{world[entity.id]};
            light.direction = glm::normalize(rotation * light.direction);
            frame.lights.push_back(light);
        }
    }
}

Scene Scene::clone() const {
    Scene copy;
    copy.name = name;
    copy.camera = camera;
    copy.clearColor = clearColor;
    copy.ambientLight = ambientLight;
    copy.fogColor = fogColor;
    copy.fogDensity = fogDensity;
    copy.environment = environment;
    copy.post = post;
    copy.physics = physics;
    copy.nextId_ = nextId_;
    std::unordered_map<std::uint64_t, MeshPtr> clonedMeshes;
    std::unordered_map<std::uint64_t, TexturePtr> clonedTextures;
    const auto cloneTexture = [&clonedTextures](TexturePtr& slot) {
        if (!slot) return;
        const auto [it, inserted] = clonedTextures.try_emplace(slot->id());
        if (inserted) it->second = slot->clone();
        slot = it->second;
    };
    for (const Entity& entity : entities_) {
        Entity duplicate = entity;
        if (entity.mesh) {
            const auto [it, inserted] = clonedMeshes.try_emplace(entity.mesh->id());
            if (inserted) it->second = entity.mesh->clone();
            duplicate.mesh = it->second;
        }
        cloneTexture(duplicate.material.baseColorMap);
        cloneTexture(duplicate.material.normalMap);
        cloneTexture(duplicate.material.roughnessMap);
        cloneTexture(duplicate.material.metallicMap);
        cloneTexture(duplicate.material.aoMap);
        cloneTexture(duplicate.material.emissiveMap);
        copy.entities_.push_back(std::move(duplicate));
    }
    return copy;
}

} // namespace nebula
