#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <optional>

namespace nebula {

enum class GizmoMode { Translate, Rotate, Scale };
enum class GizmoAxis { None, X, Y, Z };
// World: handles always align with the world axes. Local: handles align with
// the selected entity's own rotation, so dragging X moves along its local X.
enum class GizmoSpace { World, Local };

// Pure gizmo mathematics: no scene, no UI, no graphics API. The ImGui
// viewport draws handles and feeds mouse deltas in; everything that decides
// *what the drag means* lives here and is unit-tested without a window.
namespace gizmo {

// Unit direction of an axis in world space (zero vector for GizmoAxis::None).
[[nodiscard]] glm::vec3 axisDirection(GizmoAxis axis, glm::quat entityRotation,
                                      GizmoSpace space);
// Round to the nearest multiple of step; step <= 0 disables snapping.
[[nodiscard]] float snapValue(float value, float step);
// Axis direction as seen on screen: x = right, y = DOWN (screen convention).
[[nodiscard]] glm::vec2 screenDirection(glm::vec3 axisWorld, glm::vec3 cameraRight,
                                        glm::vec3 cameraUp);
// World-space distance to move along an axis for a mouse drag. Nullopt when
// the axis points at the camera and screen movement cannot express it.
[[nodiscard]] std::optional<float> dragAmount(glm::vec2 mouseDeltaPixels,
                                              glm::vec2 axisScreenDirection,
                                              float worldPerPixel);
// Distance from a point to a segment, for handle hit-testing in pixels.
[[nodiscard]] float distancePointToSegment(glm::vec2 point, glm::vec2 a, glm::vec2 b);
// Which handle (segment origin->end per axis X/Y/Z) is under the mouse?
// Nearest within thresholdPixels wins; GizmoAxis::None when nothing is close.
[[nodiscard]] GizmoAxis hitTestAxis(glm::vec2 mouse, glm::vec2 origin,
                                    const std::array<glm::vec2, 3>& axisEnds,
                                    float thresholdPixels);

// Apply a completed drag amount to the transform captured at drag start.
// Working from the start value (not incrementally) is what makes snapping
// land on exact grid values instead of accumulating rounding.
[[nodiscard]] glm::vec3 applyTranslation(glm::vec3 startPosition, GizmoAxis axis, float amount,
                                         glm::quat entityRotation, GizmoSpace space,
                                         float snapStep);
[[nodiscard]] glm::quat applyRotation(glm::quat startRotation, GizmoAxis axis, float degrees,
                                      GizmoSpace space, float snapStepDegrees);
[[nodiscard]] glm::vec3 applyScale(glm::vec3 startScale, GizmoAxis axis, float factor,
                                   float snapStep);

} // namespace gizmo
} // namespace nebula
