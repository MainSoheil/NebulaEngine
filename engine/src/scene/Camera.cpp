#include "nebula/scene/Camera.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace nebula {

glm::mat4 Camera::viewMatrix() const {
    // The view matrix is the inverse of the camera's world transform: it moves
    // the world so the camera sits at the origin looking down -Z.
    return glm::inverse(transform.matrix());
}

glm::mat4 Camera::projectionMatrix(float aspect) const {
    aspect = std::max(aspect, 1e-4f);
    if (projection == Projection::Orthographic) {
        const float halfHeight = orthoHeight * 0.5f;
        const float halfWidth = halfHeight * aspect;
        return glm::ortho(-halfWidth, halfWidth, -halfHeight, halfHeight, nearPlane, farPlane);
    }
    // GLM_FORCE_DEPTH_ZERO_TO_ONE (set in CMake) makes this produce Vulkan clip
    // depth in [0, 1] instead of OpenGL's [-1, 1].
    return glm::perspective(glm::radians(fovYDegrees), aspect, nearPlane, farPlane);
}

void Camera::lookAt(glm::vec3 target, glm::vec3 worldUp) {
    const glm::vec3 direction = glm::normalize(target - transform.position);
    yaw_ = glm::degrees(std::atan2(-direction.x, -direction.z));
    pitch_ = glm::degrees(std::asin(glm::clamp(direction.y, -1.0f, 1.0f)));
    (void)worldUp; // yaw/pitch cameras keep world up by construction
    applyRotation();
}

void Camera::rotate(float yawDegrees, float pitchDegrees) {
    yaw_ += yawDegrees;
    pitch_ = std::clamp(pitch_ + pitchDegrees, -89.0f, 89.0f);
    applyRotation();
}

void Camera::moveLocal(glm::vec3 amount) {
    transform.position += transform.right() * amount.x + transform.up() * amount.y -
                          transform.forward() * amount.z;
}

void Camera::applyRotation() {
    transform.setEulerDegrees({pitch_, yaw_, 0.0f});
}

} // namespace nebula
