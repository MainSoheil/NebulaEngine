#pragma once

#include "nebula/scene/Scene.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <optional>
#include <string>
#include <vector>

namespace nebula {

enum class GizmoMode { Translate, Rotate, Scale };
enum class GizmoAxis { None, X, Y, Z };
enum class RuntimeState { Editing, Playing, Paused };

// Editor logic with no rendering of its own: selection, hierarchy operations,
// picking and gizmo maths. The sandbox drives it with keyboard/mouse today;
// the Dear ImGui panels (next milestone) will drive exactly this API, so the
// behaviour is tested once and shared by both front-ends.
class Editor {
public:
    Scene* scene = nullptr;
    EntityId selected = kNoEntity;
    GizmoMode gizmoMode = GizmoMode::Translate;
    GizmoAxis gizmoAxis = GizmoAxis::None;
    RuntimeState runtime = RuntimeState::Editing;
    bool wireframe = false;
    bool showGrid = true;
    float snapStep = 0.0f; // metres / degrees; 0 = snapping off

    [[nodiscard]] Entity* selectedEntity();
    void select(EntityId id) { selected = id; }

    // Hierarchy operations (the hierarchy panel's buttons, in code form).
    Entity* createPrimitive(const std::string& primitive);
    Entity* createLight(LightType type);
    Entity* duplicateSelected();
    bool deleteSelected();
    bool renameSelected(const std::string& name);
    // Indented "name (id)" lines for a hierarchy view or console dump.
    [[nodiscard]] std::vector<std::string> hierarchyLines() const;

    // Inspector edits, applied to the selection.
    void setSelectedPosition(glm::vec3 position);
    void setSelectedEulerDegrees(glm::vec3 degrees);
    void setSelectedScale(glm::vec3 scale);
    void nudgeSelected(glm::vec3 delta); // respects gizmo axis + snapping

    // Picking: ndc is mouse position in [-1, 1] with +Y up. Returns the
    // nearest entity whose world bounding sphere the ray passes through.
    [[nodiscard]] std::optional<EntityId> pick(glm::vec2 ndc, float aspect) const;
    bool pickAndSelect(glm::vec2 ndc, float aspect);

    // Gizmo drag: feed mouse movement in pixels; the selected entity moves /
    // rotates / scales along the active axis (or freely in the camera plane
    // for translate with no axis). cameraRight/Up come from the editor camera.
    void gizmoDrag(glm::vec2 mouseDeltaPixels, glm::vec3 cameraRight, glm::vec3 cameraUp,
                   float worldPerPixel);

    void focusCameraOnSelected(float distance = 6.0f);

private:
    [[nodiscard]] float snap(float value) const;
};

} // namespace nebula
