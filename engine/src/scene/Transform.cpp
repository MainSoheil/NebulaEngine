#include "nebula/scene/Transform.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

namespace nebula {

glm::mat4 Transform::matrix() const {
    // T * R * S: scale first, then rotate, then translate. A point is transformed
    // right-to-left, so this order means scale happens in local space.
    glm::mat4 result = glm::translate(glm::mat4{1.0f}, position);
    result *= glm::mat4_cast(glm::normalize(rotation));
    result = glm::scale(result, scale);
    return result;
}

void Transform::setEulerDegrees(glm::vec3 degrees) {
    const glm::vec3 radians = glm::radians(degrees);
    const glm::quat yaw = glm::angleAxis(radians.y, glm::vec3{0.0f, 1.0f, 0.0f});
    const glm::quat pitch = glm::angleAxis(radians.x, glm::vec3{1.0f, 0.0f, 0.0f});
    const glm::quat roll = glm::angleAxis(radians.z, glm::vec3{0.0f, 0.0f, 1.0f});
    rotation = glm::normalize(yaw * pitch * roll);
}

glm::vec3 Transform::eulerDegrees() const {
    // Inverse of setEulerDegrees for display in an inspector. Near pitch = +/-90
    // degrees yaw and roll become degenerate; the quaternion stays authoritative.
    const glm::mat3 r = glm::mat3_cast(glm::normalize(rotation));
    const float pitch = std::asin(glm::clamp(-r[2][1], -1.0f, 1.0f));
    float yaw = 0.0f;
    float roll = 0.0f;
    if (std::abs(std::cos(pitch)) > 1e-4f) {
        yaw = std::atan2(r[2][0], r[2][2]);
        roll = std::atan2(r[0][1], r[1][1]);
    } else {
        yaw = std::atan2(-r[0][2], r[0][0]);
    }
    return glm::degrees(glm::vec3{pitch, yaw, roll});
}

} // namespace nebula
