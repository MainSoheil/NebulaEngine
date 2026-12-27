#include "nebula/editor/Editor.hpp"

#include "nebula/core/Log.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace nebula {
namespace {

glm::vec3 axisVector(GizmoAxis axis) {
    switch (axis) {
    case GizmoAxis::X: return {1.0f, 0.0f, 0.0f};
    case GizmoAxis::Y: return {0.0f, 1.0f, 0.0f};
    case GizmoAxis::Z: return {0.0f, 0.0f, 1.0f};
    case GizmoAxis::None: return {0.0f, 0.0f, 0.0f};
    }
    return {0.0f, 0.0f, 0.0f};
}

void appendHierarchy(const Scene& scene, EntityId parent, int depth,
                     std::vector<std::string>& lines) {
    for (const Entity& entity : scene.entities()) {
        if (entity.parent != parent) continue;
        lines.push_back(std::string(static_cast<std::size_t>(depth) * 2, ' ') + entity.name +
                        (entity.mesh ? " [" + entity.mesh->name + "]" : "") +
                        (entity.light ? " [light]" : ""));
        appendHierarchy(scene, entity.id, depth + 1, lines);
    }
}

} // namespace

Entity* Editor::selectedEntity() {
    return scene ? scene->find(selected) : nullptr;
}

Entity* Editor::createPrimitive(const std::string& primitive) {
    if (!scene) return nullptr;
    // Spawn in front of the camera so new objects are immediately visible.
    const glm::vec3 at = scene->camera.transform.position +
                         scene->camera.transform.forward() * 6.0f;
    Entity& entity = scene->createPrimitive(primitive, at);
    selected = entity.id;
    log::info("Editor: created {} '{}'", primitive, entity.name);
    return &entity;
}

Entity* Editor::createLight(LightType type) {
    if (!scene) return nullptr;
    Light light;
    light.type = type;
    const char* name = type == LightType::Directional ? "Directional Light"
                       : type == LightType::Point     ? "Point Light"
                                                      : "Spot Light";
    const glm::vec3 at = scene->camera.transform.position +
                         scene->camera.transform.forward() * 5.0f + glm::vec3{0.0f, 2.0f, 0.0f};
    Entity& entity = scene->createLight(name, light, at);
    selected = entity.id;
    return &entity;
}

Entity* Editor::duplicateSelected() {
    Entity* source = selectedEntity();
    if (!source) return nullptr;
    Entity copy = *source;
    copy.id = kNoEntity; // Scene::create assigns a fresh id
    Entity& entity = scene->create(source->name + " Copy", source->parent);
    const EntityId newId = entity.id;
    const std::string newName = entity.name;
    entity = copy;
    entity.id = newId;
    entity.name = newName;
    entity.transform.position += glm::vec3{0.5f, 0.0f, 0.0f};
    selected = newId;
    return &entity;
}

bool Editor::deleteSelected() {
    if (!scene || selected == kNoEntity) return false;
    const bool removed = scene->destroy(selected);
    if (removed) selected = kNoEntity;
    return removed;
}

bool Editor::renameSelected(const std::string& name) {
    Entity* entity = selectedEntity();
    if (!entity || name.empty()) return false;
    entity->name = name;
    return true;
}

std::vector<std::string> Editor::hierarchyLines() const {
    std::vector<std::string> lines;
    if (scene) appendHierarchy(*scene, kNoEntity, 0, lines);
    return lines;
}

float Editor::snap(float value) const {
    if (snapStep <= 0.0f) return value;
    return std::round(value / snapStep) * snapStep;
}

void Editor::setSelectedPosition(glm::vec3 position) {
    if (Entity* entity = selectedEntity())
        entity->transform.position = {snap(position.x), snap(position.y), snap(position.z)};
}

void Editor::setSelectedEulerDegrees(glm::vec3 degrees) {
    if (Entity* entity = selectedEntity()) entity->transform.setEulerDegrees(degrees);
}

void Editor::setSelectedScale(glm::vec3 scale) {
    if (Entity* entity = selectedEntity())
        entity->transform.scale = glm::max(scale, glm::vec3{0.001f});
}

void Editor::nudgeSelected(glm::vec3 delta) {
    Entity* entity = selectedEntity();
    if (!entity) return;
    if (gizmoAxis != GizmoAxis::None) {
        const glm::vec3 axis = axisVector(gizmoAxis);
        delta = axis * glm::dot(delta, axis);
    }
    setSelectedPosition(entity->transform.position + delta);
}

std::optional<EntityId> Editor::pick(glm::vec2 ndc, float aspect) const {
    if (!scene) return std::nullopt;
    const Camera& camera = scene->camera;
    // Unproject the mouse point to a world ray through the inverse VP matrix.
    const glm::mat4 inverse = glm::inverse(camera.projectionMatrix(aspect) * camera.viewMatrix());
    glm::vec4 nearPoint = inverse * glm::vec4{ndc.x, ndc.y, 0.0f, 1.0f};
    glm::vec4 farPoint = inverse * glm::vec4{ndc.x, ndc.y, 1.0f, 1.0f};
    nearPoint /= nearPoint.w;
    farPoint /= farPoint.w;
    const glm::vec3 origin{nearPoint};
    const glm::vec3 direction = glm::normalize(glm::vec3{farPoint} - origin);

    std::optional<EntityId> best;
    float bestDistance = std::numeric_limits<float>::max();
    for (const Entity& entity : scene->entities()) {
        if (!entity.visible || entity.editorOnly || !entity.mesh) continue;
        const glm::mat4 world = scene->worldMatrix(entity.id);
        const Bounds bounds = entity.mesh->bounds();
        const glm::vec3 center = glm::vec3{world * glm::vec4{bounds.center(), 1.0f}};
        const float scale = std::max({glm::length(glm::vec3{world[0]}),
                                      glm::length(glm::vec3{world[1]}),
                                      glm::length(glm::vec3{world[2]})});
        const float radius = bounds.radius() * scale;
        // Ray-sphere: distance from centre to ray must be within the radius.
        const glm::vec3 toCenter = center - origin;
        const float along = glm::dot(toCenter, direction);
        if (along < 0.0f) continue;
        const float distanceSquared = glm::dot(toCenter, toCenter) - along * along;
        if (distanceSquared > radius * radius) continue;
        if (along < bestDistance) {
            bestDistance = along;
            best = entity.id;
        }
    }
    return best;
}

bool Editor::pickAndSelect(glm::vec2 ndc, float aspect) {
    const auto hit = pick(ndc, aspect);
    if (hit) selected = *hit;
    return hit.has_value();
}

void Editor::gizmoDrag(glm::vec2 mouseDeltaPixels, glm::vec3 cameraRight, glm::vec3 cameraUp,
                       float worldPerPixel) {
    Entity* entity = selectedEntity();
    if (!entity) return;
    const float dx = mouseDeltaPixels.x;
    const float dy = mouseDeltaPixels.y;

    switch (gizmoMode) {
    case GizmoMode::Translate: {
        glm::vec3 delta;
        if (gizmoAxis == GizmoAxis::None) {
            delta = (cameraRight * dx - cameraUp * dy) * worldPerPixel;
        } else {
            // Project the mouse movement onto the axis as seen on screen.
            const glm::vec3 axis = axisVector(gizmoAxis);
            const glm::vec2 axisOnScreen{glm::dot(axis, cameraRight), -glm::dot(axis, cameraUp)};
            const float length = glm::length(axisOnScreen);
            if (length < 1e-4f) return; // axis points at the camera; dragging is meaningless
            const float amount = glm::dot(glm::vec2{dx, dy}, axisOnScreen / length) * worldPerPixel;
            delta = axis * amount;
        }
        setSelectedPosition(entity->transform.position + delta);
        break;
    }
    case GizmoMode::Rotate: {
        const GizmoAxis axis = gizmoAxis == GizmoAxis::None ? GizmoAxis::Y : gizmoAxis;
        const float degrees = snap(dx * 0.5f);
        const glm::quat turn = glm::angleAxis(glm::radians(degrees), axisVector(axis));
        entity->transform.rotation = glm::normalize(turn * entity->transform.rotation);
        break;
    }
    case GizmoMode::Scale: {
        const float factor = std::max(0.01f, 1.0f + dx * 0.005f);
        if (gizmoAxis == GizmoAxis::None) {
            setSelectedScale(entity->transform.scale * factor);
        } else {
            glm::vec3 scale = entity->transform.scale;
            scale[static_cast<int>(gizmoAxis) - 1] *= factor;
            setSelectedScale(scale);
        }
        break;
    }
    }
}

void Editor::focusCameraOnSelected(float distance) {
    Entity* entity = selectedEntity();
    if (!scene || !entity) return;
    const glm::vec3 target = scene->worldPosition(entity->id);
    Camera& camera = scene->camera;
    camera.transform.position = target - camera.transform.forward() * distance;
    camera.lookAt(target);
}

} // namespace nebula
