#include "nebula/editor/Gizmo.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace nebula::gizmo {
namespace {

glm::vec3 unitAxis(GizmoAxis axis) {
    switch (axis) {
    case GizmoAxis::X: return {1.0f, 0.0f, 0.0f};
    case GizmoAxis::Y: return {0.0f, 1.0f, 0.0f};
    case GizmoAxis::Z: return {0.0f, 0.0f, 1.0f};
    case GizmoAxis::None: return {0.0f, 0.0f, 0.0f};
    }
    return {0.0f, 0.0f, 0.0f};
}

} // namespace

glm::vec3 axisDirection(GizmoAxis axis, glm::quat entityRotation, GizmoSpace space) {
    const glm::vec3 unit = unitAxis(axis);
    if (axis == GizmoAxis::None || space == GizmoSpace::World) return unit;
    return glm::normalize(entityRotation * unit);
}

float snapValue(float value, float step) {
    if (step <= 0.0f) return value;
    return std::round(value / step) * step;
}

glm::vec2 screenDirection(glm::vec3 axisWorld, glm::vec3 cameraRight, glm::vec3 cameraUp) {
    // Screen y grows downward, camera up is world-up-ish: negate the up part.
    return {glm::dot(axisWorld, cameraRight), -glm::dot(axisWorld, cameraUp)};
}

std::optional<float> dragAmount(glm::vec2 mouseDeltaPixels, glm::vec2 axisScreen,
                                float worldPerPixel) {
    const float length = glm::length(axisScreen);
    if (length < 1e-4f) return std::nullopt; // axis points at the camera
    // Project the mouse movement onto the axis as seen on screen, then
    // convert pixels to world units at the object's depth.
    return glm::dot(mouseDeltaPixels, axisScreen / length) * worldPerPixel;
}

float distancePointToSegment(glm::vec2 point, glm::vec2 a, glm::vec2 b) {
    const glm::vec2 ab = b - a;
    const float lengthSquared = glm::dot(ab, ab);
    if (lengthSquared < 1e-8f) return glm::length(point - a);
    const float t = std::clamp(glm::dot(point - a, ab) / lengthSquared, 0.0f, 1.0f);
    return glm::length(point - (a + ab * t));
}

GizmoAxis hitTestAxis(glm::vec2 mouse, glm::vec2 origin,
                      const std::array<glm::vec2, 3>& axisEnds, float thresholdPixels) {
    GizmoAxis best = GizmoAxis::None;
    float bestDistance = thresholdPixels;
    constexpr std::array axes{GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z};
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const float distance = distancePointToSegment(mouse, origin, axisEnds[i]);
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = axes[i];
        }
    }
    return best;
}

glm::vec3 applyTranslation(glm::vec3 startPosition, GizmoAxis axis, float amount,
                           glm::quat entityRotation, GizmoSpace space, float snapStep) {
    if (axis == GizmoAxis::None) return startPosition;
    const glm::vec3 direction = axisDirection(axis, entityRotation, space);
    glm::vec3 result = startPosition + direction * amount;
    if (snapStep > 0.0f) {
        if (space == GizmoSpace::World) {
            // Snap the moved coordinate itself so objects land on the grid
            // no matter where the drag started.
            const int index = static_cast<int>(axis) - 1;
            result[index] = snapValue(result[index], snapStep);
        } else {
            // Local axes are not grid-aligned; snap the travelled distance.
            result = startPosition + direction * snapValue(amount, snapStep);
        }
    }
    return result;
}

glm::quat applyRotation(glm::quat startRotation, GizmoAxis axis, float degrees,
                        GizmoSpace space, float snapStepDegrees) {
    if (axis == GizmoAxis::None) return startRotation;
    const float snapped = snapValue(degrees, snapStepDegrees);
    const glm::quat turn = glm::angleAxis(glm::radians(snapped), unitAxis(axis));
    // World rotation premultiplies (rotate about a fixed world axis);
    // local rotation postmultiplies (rotate about the entity's own axis).
    return glm::normalize(space == GizmoSpace::World ? turn * startRotation
                                                     : startRotation * turn);
}

glm::vec3 applyScale(glm::vec3 startScale, GizmoAxis axis, float factor, float snapStep) {
    glm::vec3 result = startScale * std::max(factor, 0.001f);
    if (axis != GizmoAxis::None) {
        result = startScale;
        const int index = static_cast<int>(axis) - 1;
        result[index] = startScale[index] * std::max(factor, 0.001f);
    }
    if (snapStep > 0.0f) {
        if (axis == GizmoAxis::None) {
            result = {snapValue(result.x, snapStep), snapValue(result.y, snapStep),
                      snapValue(result.z, snapStep)};
        } else {
            const int index = static_cast<int>(axis) - 1;
            result[index] = snapValue(result[index], snapStep);
        }
    }
    return glm::max(result, glm::vec3{0.001f});
}

} // namespace nebula::gizmo
