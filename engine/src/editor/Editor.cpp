#include "nebula/editor/Editor.hpp"

#include "nebula/core/Log.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <utility>

namespace nebula {
namespace {

glm::vec3 axisVector(GizmoAxis axis) {
    return gizmo::axisDirection(axis, glm::quat{1.0f, 0.0f, 0.0f, 0.0f}, GizmoSpace::World);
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


bool Editor::refuseMutation(const char* operation) const {
    if (runtime == RuntimeState::Editing) return false;
    log::warn("Editor: {} refused while {}; stop play mode to edit the authored scene",
              operation, runtime == RuntimeState::Playing ? "playing" : "paused");
    return true;
}

namespace {
constexpr std::size_t kMaxHistory = 100;
} // namespace

void Editor::pushHistory(std::vector<HistoryEntry>& stack, HistoryEntry entry) {
    stack.push_back(std::move(entry));
    if (stack.size() > kMaxHistory) stack.erase(stack.begin());
}

void Editor::recordHistory(const std::string& label) {
    if (!scene) return;
    if (transaction_) {
        transactionDirty_ = true;
        return;
    }
    pushHistory(undoStack_, HistoryEntry{*scene, selected, label});
    redoStack_.clear();
}

void Editor::beginTransaction(std::string label) {
    if (!scene || transaction_ || refuseMutation("edit")) return;
    transaction_ = HistoryEntry{*scene, selected, std::move(label)};
    transactionDirty_ = false;
}

void Editor::endTransaction() {
    if (!transaction_) return;
    if (transactionDirty_) {
        pushHistory(undoStack_, std::move(*transaction_));
        redoStack_.clear();
    }
    transaction_.reset();
    transactionDirty_ = false;
}

void Editor::noteMutation() {
    if (transaction_) transactionDirty_ = true;
}

bool Editor::undo() {
    if (!scene || undoStack_.empty() || refuseMutation("undo")) return false;
    endTransaction();
    HistoryEntry entry = std::move(undoStack_.back());
    undoStack_.pop_back();
    pushHistory(redoStack_, HistoryEntry{*scene, selected, entry.label});
    *scene = std::move(entry.scene);
    selected = entry.selected;
    if (selected != kNoEntity && !scene->find(selected)) selected = kNoEntity;
    log::info("Editor: undo '{}'", entry.label);
    return true;
}

bool Editor::redo() {
    if (!scene || redoStack_.empty() || refuseMutation("redo")) return false;
    endTransaction();
    HistoryEntry entry = std::move(redoStack_.back());
    redoStack_.pop_back();
    pushHistory(undoStack_, HistoryEntry{*scene, selected, entry.label});
    *scene = std::move(entry.scene);
    selected = entry.selected;
    if (selected != kNoEntity && !scene->find(selected)) selected = kNoEntity;
    log::info("Editor: redo '{}'", entry.label);
    return true;
}

std::string Editor::undoLabel() const {
    return undoStack_.empty() ? std::string{} : undoStack_.back().label;
}

std::string Editor::redoLabel() const {
    return redoStack_.empty() ? std::string{} : redoStack_.back().label;
}

void Editor::clearHistory() {
    undoStack_.clear();
    redoStack_.clear();
    transaction_.reset();
    transactionDirty_ = false;
}

bool Editor::play() {
    if (!scene || runtime != RuntimeState::Editing) return false;
    runtimeScene_ = scene->clone();
    runtimePhysics_.emplace(*runtimeScene_);
    runtime = RuntimeState::Playing;
    stepRequested_ = false;
    log::info("Editor: play (runtime snapshot of {} entities, {} physics bodies, "
              "{} joints, {} cloth, {} soft bodies; authored scene preserved)",
              runtimeScene_->size(), runtimePhysics_->bodyCount(),
              runtimePhysics_->jointCount(),
              runtimePhysics_->world().cloths().size(),
              runtimePhysics_->world().softBodies().size());
    return true;
}

bool Editor::pause() {
    if (runtime != RuntimeState::Playing) return false;
    runtime = RuntimeState::Paused;
    return true;
}

bool Editor::resume() {
    if (runtime != RuntimeState::Paused) return false;
    runtime = RuntimeState::Playing;
    stepRequested_ = false;
    return true;
}

bool Editor::stop() {
    if (runtime == RuntimeState::Editing) return false;
    runtimePhysics_.reset();
    runtimeScene_.reset(); // simulation changes die with the snapshot
    runtime = RuntimeState::Editing;
    stepRequested_ = false;
    if (scene && selected != kNoEntity && !scene->find(selected)) selected = kNoEntity;
    log::info("Editor: stop (authored scene restored)");
    return true;
}

Scene* Editor::activeScene() {
    return runtimeScene_ ? &*runtimeScene_ : scene;
}

const Scene* Editor::activeScene() const {
    return runtimeScene_ ? &*runtimeScene_ : scene;
}

void Editor::stepPhysics(double dt) {
    if (!runtimeScene_ || !runtimePhysics_) return;
    runtimePhysics_->step(*runtimeScene_, dt);
}

std::optional<physics::Diagnostics> Editor::physicsDiagnostics() const {
    if (!runtimePhysics_) return std::nullopt;
    return runtimePhysics_->world().diagnostics();
}

void Editor::setPhysics(EntityId id,
                        std::optional<physics::PhysicsComponent> component) {
    if (!scene || refuseMutation("physics edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit physics" : "Remove physics");
    entity->physics = component;
}

void Editor::setJoints(EntityId id, std::vector<physics::JointComponent> joints) {
    if (!scene || refuseMutation("joint edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(joints.empty() ? "Remove joints" : "Edit joints");
    entity->joints = std::move(joints);
}

void Editor::setCloth(EntityId id, std::optional<physics::ClothComponent> component) {
    if (!scene || refuseMutation("cloth edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit cloth" : "Remove cloth");
    entity->cloth = component;
    if (component) {
        entity->mesh = physics::makeClothPreviewMesh(*component);
        entity->material.doubleSided = true; // a sheet seen from behind
    }
}

void Editor::setSoftBody(EntityId id,
                         std::optional<physics::SoftBodyComponent> component) {
    if (!scene || refuseMutation("soft body edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit soft body" : "Remove soft body");
    entity->softBody = component;
    if (component) entity->mesh = physics::makeSoftBodyPreviewMesh(*component);
}

void Editor::setParticles(EntityId id, std::optional<ParticleComponent> component) {
    if (!scene || refuseMutation("particle edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit particles" : "Remove particles");
    entity->particles = component;
}

void Editor::setInstancing(EntityId id, std::optional<InstancingComponent> component) {
    if (!scene || refuseMutation("instancing edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit instancing" : "Remove instancing");
    entity->instancing = component;
}

void Editor::setNBody(EntityId id, std::optional<NBodyComponent> component) {
    if (!scene || refuseMutation("n-body edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(component ? "Edit N-body" : "Remove N-body");
    entity->nbody = component;
}

void Editor::setPhysicsSettings(const physics::PhysicsSettings& settings) {
    if (!scene || refuseMutation("physics settings edit")) return;
    recordHistory("Edit physics settings");
    scene->physics = settings;
}

Entity* Editor::selectedEntity() {
    return scene ? scene->find(selected) : nullptr;
}

const Entity* Editor::selectedEntity() const {
    return scene ? scene->find(selected) : nullptr;
}

Entity* Editor::createEntity(const std::string& name, EntityId parent) {
    if (!scene || refuseMutation("create")) return nullptr;
    recordHistory("Create " + name);
    Entity& entity = scene->create(name, parent);
    selected = entity.id;
    return &entity;
}

Entity* Editor::createPrimitive(const std::string& primitive) {
    if (!scene || refuseMutation("create")) return nullptr;
    recordHistory("Create " + primitive);
    // Spawn in front of the camera so new objects are immediately visible.
    const glm::vec3 at = scene->camera.transform.position +
                         scene->camera.transform.forward() * 6.0f;
    Entity& entity = scene->createPrimitive(primitive, at);
    selected = entity.id;
    log::info("Editor: created {} '{}'", primitive, entity.name);
    return &entity;
}

Entity* Editor::createLight(LightType type) {
    if (!scene || refuseMutation("create light")) return nullptr;
    recordHistory("Create light");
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

std::optional<ImportReport> Editor::importModel(const std::string& path, EntityId parent) {
    if (!scene || refuseMutation("import model")) return std::nullopt;
    if (parent != kNoEntity && !scene->find(parent)) {
        log::error("Editor: import model '{}' refused: parent entity {} does not exist", path,
                   parent);
        return std::nullopt;
    }
    // Snapshot first: the importer is atomic-ish, but the editor does not
    // rely on that -- any failure rolls the authored scene and selection
    // back to exactly this state, and on success this same snapshot becomes
    // the undo entry (recordHistory() would snapshot the post-import scene,
    // which is why the entry is pushed directly here). Inside a transaction
    // the import just marks the transaction dirty, like every other edit.
    Scene before = *scene;
    const EntityId beforeSelected = selected;
    ImportReport report;
    try {
        report = nebula::importModel(*scene, path, parent);
    } catch (const std::exception& e) {
        *scene = std::move(before);
        selected = beforeSelected;
        log::error("Editor: import model '{}' failed: {}", path, e.what());
        return std::nullopt;
    }
    if (transaction_) {
        transactionDirty_ = true;
    } else {
        pushHistory(undoStack_, HistoryEntry{std::move(before), beforeSelected, "Import model"});
        redoStack_.clear();
    }
    selected = report.root;
    log::info("Editor: imported model '{}': {} entities, {} meshes, {} materials, "
              "{} textures, {} warning(s)",
              path, report.entitiesCreated, report.meshes, report.materials, report.textures,
              report.warnings.size());
    return report;
}

Entity* Editor::duplicateEntity(EntityId id) {
    if (!scene || refuseMutation("duplicate")) return nullptr;
    Entity* source = scene->find(id);
    if (!source) return nullptr;
    recordHistory("Duplicate " + source->name);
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

Entity* Editor::duplicateSelected() { return duplicateEntity(selected); }

bool Editor::deleteEntity(EntityId id) {
    if (!scene || id == kNoEntity || refuseMutation("delete")) return false;
    const Entity* entity = scene->find(id);
    if (!entity) return false;
    recordHistory("Delete " + entity->name);
    const bool removed = scene->destroy(id);
    if (removed && selected != kNoEntity && !scene->find(selected)) selected = kNoEntity;
    return removed;
}

bool Editor::deleteSelected() { return deleteEntity(selected); }

bool Editor::renameEntity(EntityId id, const std::string& name) {
    if (!scene || refuseMutation("rename") || name.empty()) return false;
    Entity* entity = scene->find(id);
    if (!entity || entity->name == name) return false;
    recordHistory("Rename " + entity->name);
    entity->name = name;
    return true;
}

bool Editor::renameSelected(const std::string& name) { return renameEntity(selected, name); }

bool Editor::reparent(EntityId id, EntityId newParent) {
    if (!scene || refuseMutation("reparent")) return false;
    const Entity* entity = scene->find(id);
    if (!entity || entity->parent == newParent) return false;
    // Validate before recording: a refused reparent must not create an
    // undo entry for a change that never happened.
    Scene probe = *scene;
    if (!probe.setParent(id, newParent)) {
        log::warn("Editor: reparent refused (would create a cycle)");
        return false;
    }
    recordHistory("Reparent " + entity->name);
    return scene->setParent(id, newParent);
}

std::vector<std::string> Editor::hierarchyLines() const {
    std::vector<std::string> lines;
    if (scene) appendHierarchy(*scene, kNoEntity, 0, lines);
    return lines;
}

float Editor::snap(float value) const {
    return snapEnabled ? gizmo::snapValue(value, snapStep) : value;
}

void Editor::setTransform(EntityId id, const Transform& transform) {
    if (!scene || refuseMutation("inspector edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory("Edit transform");
    entity->transform = transform;
    entity->transform.scale = glm::max(entity->transform.scale, glm::vec3{0.001f});
}

void Editor::setMaterial(EntityId id, const Material& material) {
    if (!scene || refuseMutation("material edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory("Edit material");
    entity->material = material;
}

void Editor::setLight(EntityId id, std::optional<Light> light) {
    if (!scene || refuseMutation("light edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory(light ? "Edit light" : "Remove light");
    entity->light = light;
}

void Editor::setMesh(EntityId id, MeshPtr mesh) {
    if (!scene || refuseMutation("mesh edit")) return;
    Entity* entity = scene->find(id);
    if (!entity) return;
    recordHistory("Change mesh");
    entity->mesh = std::move(mesh);
}

void Editor::setVisible(EntityId id, bool visible) {
    if (!scene || refuseMutation("visibility edit")) return;
    Entity* entity = scene->find(id);
    if (!entity || entity->visible == visible) return;
    recordHistory(visible ? "Show entity" : "Hide entity");
    entity->visible = visible;
}

void Editor::setSelectedPosition(glm::vec3 position) {
    if (refuseMutation("inspector edit")) return;
    if (Entity* entity = selectedEntity()) {
        recordHistory("Move " + entity->name);
        entity->transform.position = {snap(position.x), snap(position.y), snap(position.z)};
    }
}

void Editor::setSelectedEulerDegrees(glm::vec3 degrees) {
    if (refuseMutation("inspector edit")) return;
    if (Entity* entity = selectedEntity()) {
        recordHistory("Rotate " + entity->name);
        entity->transform.setEulerDegrees(degrees);
    }
}

void Editor::setSelectedScale(glm::vec3 scale) {
    if (refuseMutation("inspector edit")) return;
    if (Entity* entity = selectedEntity()) {
        recordHistory("Scale " + entity->name);
        entity->transform.scale = glm::max(scale, glm::vec3{0.001f});
    }
}

void Editor::nudgeSelected(glm::vec3 delta) {
    if (refuseMutation("inspector edit")) return;
    Entity* entity = selectedEntity();
    if (!entity) return;
    if (gizmoAxis != GizmoAxis::None) {
        const glm::vec3 axis = axisVector(gizmoAxis);
        delta = axis * glm::dot(delta, axis);
    }
    const glm::vec3 target = entity->transform.position + delta;
    setSelectedPosition(target);
}

std::optional<EntityId> Editor::pick(glm::vec2 ndc, float aspect) const {
    // Raycast what is on screen: the runtime snapshot while playing, the
    // authored scene while editing. Entity ids match in both.
    const Scene* target = activeScene();
    if (!target) return std::nullopt;
    const Camera& camera = target->camera;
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
    for (const Entity& entity : target->entities()) {
        if (!entity.visible || entity.editorOnly || !entity.mesh) continue;
        const glm::mat4 world = target->worldMatrix(entity.id);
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
    if (refuseMutation("gizmo drag")) return;
    Entity* entity = selectedEntity();
    if (!entity) return;
    recordHistory("Gizmo drag");
    const float dx = mouseDeltaPixels.x;
    const float dy = mouseDeltaPixels.y;

    switch (gizmoMode) {
    case GizmoMode::Translate: {
        glm::vec3 delta;
        if (gizmoAxis == GizmoAxis::None) {
                delta = (cameraRight * dx - cameraUp * dy) * worldPerPixel;
        } else {
            const glm::vec3 axis =
                gizmo::axisDirection(gizmoAxis, entity->transform.rotation, gizmoSpace);
            const auto amount = gizmo::dragAmount(
                mouseDeltaPixels, gizmo::screenDirection(axis, cameraRight, cameraUp),
                worldPerPixel);
            if (!amount) return; // axis points at the camera; dragging is meaningless
            delta = axis * *amount;
        }
        // Direct write: history was recorded once at drag entry above.
        entity->transform.position = {snap(entity->transform.position.x + delta.x),
                                      snap(entity->transform.position.y + delta.y),
                                      snap(entity->transform.position.z + delta.z)};
        break;
    }
    case GizmoMode::Rotate: {
        const GizmoAxis axis = gizmoAxis == GizmoAxis::None ? GizmoAxis::Y : gizmoAxis;
        entity->transform.rotation = gizmo::applyRotation(
            entity->transform.rotation, axis, dx * 0.5f, gizmoSpace,
            snapEnabled ? rotationSnapDegrees : 0.0f);
        break;
    }
    case GizmoMode::Scale: {
        const float factor = std::max(0.01f, 1.0f + dx * 0.005f);
        entity->transform.scale = gizmo::applyScale(
            entity->transform.scale, gizmoAxis, factor, snapEnabled ? scaleSnapStep : 0.0f);
        break;
    }
    }
}

bool Editor::beginGizmoDrag(GizmoAxis axis) {
    if (refuseMutation("gizmo drag")) return false;
    Entity* entity = selectedEntity();
    if (!entity) return false;
    gizmoAxis = axis;
    gizmoDrag_ = GizmoDrag{true, axis, entity->transform};
    beginTransaction(gizmoMode == GizmoMode::Translate ? "Move " + entity->name
                       : gizmoMode == GizmoMode::Rotate ? "Rotate " + entity->name
                                                        : "Scale " + entity->name);
    return true;
}

void Editor::applyGizmoDrag(glm::vec2 totalMouseDeltaPixels, glm::vec3 cameraRight,
                            glm::vec3 cameraUp, float worldPerPixel) {
    if (!gizmoDrag_.active || refuseMutation("gizmo drag")) return;
    Entity* entity = selectedEntity();
    if (!entity) return;
    const Transform& start = gizmoDrag_.start;
    const GizmoAxis axis = gizmoDrag_.axis;
    switch (gizmoMode) {
    case GizmoMode::Translate: {
        if (axis == GizmoAxis::None) {
            const glm::vec3 delta =
                (cameraRight * totalMouseDeltaPixels.x - cameraUp * totalMouseDeltaPixels.y) *
                worldPerPixel;
            entity->transform.position = {snap(start.position.x + delta.x),
                                          snap(start.position.y + delta.y),
                                          snap(start.position.z + delta.z)};
        } else {
            const glm::vec3 direction =
                gizmo::axisDirection(axis, start.rotation, gizmoSpace);
            const auto amount = gizmo::dragAmount(
                totalMouseDeltaPixels, gizmo::screenDirection(direction, cameraRight, cameraUp),
                worldPerPixel);
            if (amount) {
                entity->transform.position = gizmo::applyTranslation(
                    start.position, axis, *amount, start.rotation, gizmoSpace,
                    snapEnabled ? snapStep : 0.0f);
            }
        }
        break;
    }
    case GizmoMode::Rotate: {
        const GizmoAxis rotateAxis = axis == GizmoAxis::None ? GizmoAxis::Y : axis;
        entity->transform.rotation = gizmo::applyRotation(
            start.rotation, rotateAxis, totalMouseDeltaPixels.x * 0.5f, gizmoSpace,
            snapEnabled ? rotationSnapDegrees : 0.0f);
        break;
    }
    case GizmoMode::Scale: {
        const float factor = std::max(0.01f, 1.0f + totalMouseDeltaPixels.x * 0.005f);
        entity->transform.scale = gizmo::applyScale(start.scale, axis, factor,
                                                    snapEnabled ? scaleSnapStep : 0.0f);
        break;
    }
    }
    noteMutation();
}

void Editor::endGizmoDrag() {
    gizmoDrag_.active = false;
    endTransaction();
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
