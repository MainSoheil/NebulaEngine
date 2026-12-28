#pragma once

#include "nebula/assets/ModelImporter.hpp"
#include "nebula/editor/Gizmo.hpp"
#include "nebula/physics/PhysicsScene.hpp"
#include "nebula/scene/Scene.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <optional>
#include <string>
#include <vector>

namespace nebula {

enum class RuntimeState { Editing, Playing, Paused };

// Editor logic with no rendering of its own: selection, hierarchy operations,
// picking and gizmo maths. The sandbox drives it with keyboard/mouse today;
// the Dear ImGui panels (next milestone) will drive exactly this API, so the
// behaviour is tested once and shared by both front-ends.
class Editor {
public:
    // The authored scene. While playing, simulation runs on a deep-copied
    // runtime scene (see play()); this pointer always stays the authored one,
    // so saving or inspecting during play can never capture runtime state.
    Scene* scene = nullptr;
    EntityId selected = kNoEntity;
    GizmoMode gizmoMode = GizmoMode::Translate;
    GizmoAxis gizmoAxis = GizmoAxis::None;
    RuntimeState runtime = RuntimeState::Editing;
    bool wireframe = false;
    bool showGrid = true;
    GizmoSpace gizmoSpace = GizmoSpace::World;
    bool snapEnabled = false;
    float snapStep = 0.25f;          // translation grid, metres
    float rotationSnapDegrees = 15.0f;
    float scaleSnapStep = 0.1f;

    // --- edit/play isolation -------------------------------------------------
    // play() snapshots the authored scene; fixedUpdate/simulation must mutate
    // activeScene(), never `scene`. stop() discards the snapshot, restoring
    // the authored scene exactly as it was. Editor mutation operations
    // (create/delete/duplicate/rename/nudge/gizmo/inspector setters/model
    // import) are refused while playing or paused, so authored data cannot change
    // mid-simulation by accident.
    bool play();
    bool pause();
    bool resume();
    bool stop();
    [[nodiscard]] bool isPlaying() const { return runtime == RuntimeState::Playing; }
    [[nodiscard]] bool isPaused() const { return runtime == RuntimeState::Paused; }
    [[nodiscard]] bool inRuntime() const { return runtimeScene_.has_value(); }
    // The scene to simulate and draw: runtime copy while playing/paused,
    // the authored scene while editing. Null only if no scene is attached.
    [[nodiscard]] Scene* activeScene();
    [[nodiscard]] const Scene* activeScene() const;
    // Single-step while paused: the front-end asks the fixed timestep for
    // exactly one step; this flag records the request for UI state.
    void requestStep() { if (isPaused()) stepRequested_ = true; }
    [[nodiscard]] bool consumeStepRequest() {
        const bool requested = stepRequested_;
        stepRequested_ = false;
        return requested;
    }

    [[nodiscard]] Entity* selectedEntity();
    [[nodiscard]] const Entity* selectedEntity() const;
    void select(EntityId id) { selected = id; }

    // Hierarchy operations (the hierarchy panel's buttons, in code form).
    // Every mutation records an undo entry (see below) and is refused
    // while playing/paused.
    Entity* createEntity(const std::string& name, EntityId parent = kNoEntity);
    Entity* createPrimitive(const std::string& primitive);
    Entity* createLight(LightType type);
    // Import a glTF/GLB model into the authored scene under `parent`
    // (kNoEntity = scene root, at the origin) and select its root wrapper.
    // One undo entry ("Import model"). On failure the scene and selection
    // are rolled back to exactly what they were, the error is logged, and
    // std::nullopt is returned; refused while playing/paused like every
    // other mutation.
    std::optional<ImportReport> importModel(const std::string& path,
                                            EntityId parent = kNoEntity);
    Entity* duplicateEntity(EntityId id);
    Entity* duplicateSelected();
    bool deleteEntity(EntityId id); // deletes the subtree
    bool deleteSelected();
    bool renameEntity(EntityId id, const std::string& name);
    bool renameSelected(const std::string& name);
    bool reparent(EntityId id, EntityId newParent); // false if it would cycle
    // Indented "name (id)" lines for a hierarchy view or console dump.
    [[nodiscard]] std::vector<std::string> hierarchyLines() const;

    // Inspector edits. The *Selected forms are convenience wrappers.
    void setTransform(EntityId id, const Transform& transform);
    void setMaterial(EntityId id, const Material& material);
    void setLight(EntityId id, std::optional<Light> light);
    // Physics component / scene physics settings (M7). Undoable like the
    // other inspector setters; refused while playing.
    void setPhysics(EntityId id, std::optional<physics::PhysicsComponent> component);
    void setPhysicsSettings(const physics::PhysicsSettings& settings);
    // Joints / cloth / soft body (M8). Undoable like setPhysics; refused
    // while playing. setCloth/setSoftBody also refresh the edit-mode
    // preview mesh so the authored shape tracks the component.
    void setJoints(EntityId id, std::vector<physics::JointComponent> joints);
    void setCloth(EntityId id, std::optional<physics::ClothComponent> component);
    void setSoftBody(EntityId id,
                     std::optional<physics::SoftBodyComponent> component);
    // GPU particles / instancing (M9). Undoable like setPhysics; refused
    // while playing. The GPU simulation state is keyed by entity id in
    // the renderer, so editing parameters live-updates the running
    // system; changing the seed or growing maxParticles resets it.
    void setParticles(EntityId id, std::optional<ParticleComponent> component);
    void setInstancing(EntityId id, std::optional<InstancingComponent> component);
    void setNBody(EntityId id, std::optional<NBodyComponent> component);
    // Step the runtime physics world by one fixed dt and write transforms
    // into the runtime scene. Front-ends call this from fixedUpdate while
    // playing (and once per single-step while paused). No-op in edit mode.
    void stepPhysics(double dt);
    [[nodiscard]] std::optional<physics::Diagnostics> physicsDiagnostics() const;
    [[nodiscard]] std::size_t physicsBodyCount() const {
        return runtimePhysics_ ? runtimePhysics_->bodyCount() : 0;
    }
    void setMesh(EntityId id, MeshPtr mesh);
    void setVisible(EntityId id, bool visible);
    void setSelectedPosition(glm::vec3 position);
    void setSelectedEulerDegrees(glm::vec3 degrees);
    void setSelectedScale(glm::vec3 scale);
    void nudgeSelected(glm::vec3 delta); // respects gizmo axis + snapping

    // --- undo/redo -----------------------------------------------------------
    // Snapshot history: each entry is a copy of the authored scene (mesh and
    // texture data are shared pointers, so a snapshot is cheap) plus the
    // selection. Restoring one therefore undoes any editor operation —
    // create, delete (subtree included), duplicate, rename, reparent,
    // transform, material and light edits — with one mechanism instead of
    // an inverse operation per edit kind. Cap: 100 entries.
    //
    // Continuous edits (inspector drags, gizmo drags) wrap themselves in a
    // transaction so a whole drag is one undo step:
    //   editor.beginTransaction("Move Cube"); ...edits...; editor.endTransaction();
    // Mutations outside a transaction record their own entry. Direct field
    // writes inside a transaction must call noteMutation() so the entry is
    // kept; the setter methods above do it for you.
    void beginTransaction(std::string label);
    void endTransaction();
    void noteMutation();
    bool undo();
    bool redo();
    [[nodiscard]] bool canUndo() const { return !undoStack_.empty(); }
    [[nodiscard]] bool canRedo() const { return !redoStack_.empty(); }
    [[nodiscard]] std::string undoLabel() const;
    [[nodiscard]] std::string redoLabel() const;
    void clearHistory(); // e.g. after loading a scene

    // Picking: ndc is mouse position in [-1, 1] with +Y up. Returns the
    // nearest entity whose world bounding sphere the ray passes through.
    [[nodiscard]] std::optional<EntityId> pick(glm::vec2 ndc, float aspect) const;
    bool pickAndSelect(glm::vec2 ndc, float aspect);

    // Gizmo drag: feed mouse movement in pixels; the selected entity moves /
    // rotates / scales along the active axis (or freely in the camera plane
    // for translate with no axis). cameraRight/Up come from the editor camera.
    void gizmoDrag(glm::vec2 mouseDeltaPixels, glm::vec3 cameraRight, glm::vec3 cameraUp,
                   float worldPerPixel);
    // Session form used by the visual gizmo: capture the start transform,
    // then feed the *total* mouse delta since drag start. Snapping applies
    // to the result, so handles land on exact grid values. One undo entry
    // for the whole drag. Returns false when there is nothing to drag.
    bool beginGizmoDrag(GizmoAxis axis);
    void applyGizmoDrag(glm::vec2 totalMouseDeltaPixels, glm::vec3 cameraRight,
                        glm::vec3 cameraUp, float worldPerPixel);
    void endGizmoDrag();
    [[nodiscard]] bool gizmoDragging() const { return gizmoDrag_.active; }

    void focusCameraOnSelected(float distance = 6.0f);

private:
    struct HistoryEntry {
        Scene scene;
        EntityId selected = kNoEntity;
        std::string label;
    };
    struct GizmoDrag {
        bool active = false;
        GizmoAxis axis = GizmoAxis::None;
        Transform start;
    };
    [[nodiscard]] float snap(float value) const;
    [[nodiscard]] bool refuseMutation(const char* operation) const;
    // Record the pre-mutation state. Inside a transaction this only flags
    // that the transaction changed something.
    void recordHistory(const std::string& label);
    void pushHistory(std::vector<HistoryEntry>& stack, HistoryEntry entry);
    std::optional<Scene> runtimeScene_;
    // Built from the runtime snapshot at play(), discarded at stop().
    std::optional<physics::ScenePhysics> runtimePhysics_;
    bool stepRequested_ = false;
    std::vector<HistoryEntry> undoStack_;
    std::vector<HistoryEntry> redoStack_;
    std::optional<HistoryEntry> transaction_;
    bool transactionDirty_ = false;
    GizmoDrag gizmoDrag_;
};

} // namespace nebula
