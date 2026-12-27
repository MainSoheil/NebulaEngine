#pragma once

#include "nebula/scene/Transform.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

namespace nebula {

enum class Projection { Perspective, Orthographic };

// A camera is just a transform plus a projection description. Movement helpers
// live here so the editor, sandbox and games all move cameras the same way.
class Camera {
public:
    Transform transform;
    Projection projection = Projection::Perspective;
    float fovYDegrees = 60.0f;
    float nearPlane = 0.1f;
    float farPlane = 500.0f;
    float orthoHeight = 10.0f; // world units visible vertically, orthographic only

    [[nodiscard]] glm::mat4 viewMatrix() const;
    // Aspect = width / height of the viewport. The Vulkan Y-flip is done once by
    // the renderer (negative viewport height), never in this matrix.
    [[nodiscard]] glm::mat4 projectionMatrix(float aspect) const;

    void lookAt(glm::vec3 target, glm::vec3 worldUp = {0.0f, 1.0f, 0.0f});
    // Fly-style rotation: yaw around world Y, pitch around local X (clamped).
    void rotate(float yawDegrees, float pitchDegrees);
    // Move in camera space: x = right, y = up, z = backward (so -z is forward).
    void moveLocal(glm::vec3 amount);
    [[nodiscard]] float pitchDegrees() const { return pitch_; }
    [[nodiscard]] float yawDegrees() const { return yaw_; }

private:
    void applyRotation();
    float yaw_ = 0.0f;
    float pitch_ = 0.0f;
};

} // namespace nebula
