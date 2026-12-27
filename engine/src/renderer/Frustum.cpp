#include "nebula/renderer/Frustum.hpp"

namespace nebula {

Frustum::Frustum(const glm::mat4& viewProjection) {
    // Gribb-Hartmann: each frustum plane is a sum/difference of matrix rows.
    // GLM matrices are column-major, so row i is (m[0][i], m[1][i], m[2][i], m[3][i]).
    const auto row = [&viewProjection](int i) {
        return glm::vec4{viewProjection[0][i], viewProjection[1][i], viewProjection[2][i],
                         viewProjection[3][i]};
    };
    planes_[0] = row(3) + row(0); // left
    planes_[1] = row(3) - row(0); // right
    planes_[2] = row(3) + row(1); // bottom
    planes_[3] = row(3) - row(1); // top
    planes_[4] = row(2);          // near (Vulkan depth starts at 0, not -w)
    planes_[5] = row(3) - row(2); // far
    for (glm::vec4& plane : planes_) {
        const float length = glm::length(glm::vec3{plane});
        if (length > 1e-8f) plane /= length;
    }
}

bool Frustum::intersectsSphere(glm::vec3 center, float radius) const {
    for (const glm::vec4& plane : planes_) {
        if (glm::dot(glm::vec3{plane}, center) + plane.w < -radius) return false;
    }
    return true;
}

} // namespace nebula
