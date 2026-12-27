#pragma once

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/gtc/quaternion.hpp>

namespace nebula {

// Position, rotation and scale of one object relative to its parent.
// World convention: right-handed, +X right, +Y up, -Z forward, 1 unit = 1 metre.
// Rotation is a quaternion so interpolation and composition never hit gimbal lock;
// euler angles exist only as an editor convenience.
struct Transform {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f}; // identity (w, x, y, z)
    glm::vec3 scale{1.0f};

    [[nodiscard]] glm::mat4 matrix() const;
    [[nodiscard]] glm::vec3 forward() const { return rotation * glm::vec3{0.0f, 0.0f, -1.0f}; }
    [[nodiscard]] glm::vec3 right() const { return rotation * glm::vec3{1.0f, 0.0f, 0.0f}; }
    [[nodiscard]] glm::vec3 up() const { return rotation * glm::vec3{0.0f, 1.0f, 0.0f}; }

    // Euler angles in degrees, applied as yaw (Y), then pitch (X), then roll (Z).
    void setEulerDegrees(glm::vec3 degrees);
    [[nodiscard]] glm::vec3 eulerDegrees() const;
};

} // namespace nebula
