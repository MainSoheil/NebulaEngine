#pragma once

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>

namespace nebula {

// The six planes of the camera's view volume, extracted from a view-projection
// matrix. Used for frustum culling: if an object's bounding sphere is fully
// behind any plane, it cannot be visible and is not drawn.
class Frustum {
public:
    explicit Frustum(const glm::mat4& viewProjection);
    [[nodiscard]] bool intersectsSphere(glm::vec3 center, float radius) const;

private:
    std::array<glm::vec4, 6> planes_; // xyz = normal, w = distance from origin
};

} // namespace nebula
