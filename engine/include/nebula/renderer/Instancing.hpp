#pragma once

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nebula {

// GPU instancing (M9): one mesh drawn many times in a single draw call,
// each instance with its own model matrix and colour tint read from a
// storage buffer in the vertex shader. FrameData::InstancedDrawItem is
// the general renderer contract (any code can fill the instance list);
// InstancingComponent is the authored convenience on top of it: a
// jittered grid field generated deterministically from a seed, which is
// what scene files and the editor inspector edit. Storing thousands of
// authored matrices in a scene file would be neither readable nor
// editable, so the component stores the recipe, not the result.

// One instance, exactly as the vertex shader reads it (std430: a mat4
// then a vec4, no padding surprises).
struct InstanceData {
    glm::mat4 model{1.0f};
    glm::vec4 color{1.0f}; // linear RGBA tint, multiplies the material
};
static_assert(sizeof(InstanceData) == 80);

struct InstancingComponent {
    // Grid dimensions: columns along local X, rows along local Z,
    // layers along local Y. The field is centred on the entity origin
    // and transformed by the entity's world matrix.
    int columns = 32;
    int rows = 32;
    int layers = 1;
    float spacing = 1.2f;  // metres between grid points
    float jitter = 0.25f;  // metres of deterministic position jitter
    float scaleMin = 0.7f; // per-instance uniform scale range
    float scaleMax = 1.15f;
    float rotationJitterDegrees = 180.0f; // yaw jitter, +/- this many degrees
    glm::vec4 colorA{0.85f, 0.35f, 0.25f, 1.0f}; // tint at one end of the field
    glm::vec4 colorB{0.25f, 0.45f, 0.90f, 1.0f}; // tint at the other end
    std::uint32_t seed = 7;
    bool castShadow = true; // instanced casters join the shadow pass

    [[nodiscard]] std::optional<std::string> validationError() const;
    [[nodiscard]] InstancingComponent sanitized() const;
    [[nodiscard]] std::uint32_t instanceCount() const;
    // Radius of a sphere around the entity origin covering the field,
    // for frustum culling. Culling is per-field, not per-instance: one
    // draw call is the point, and splitting it for finer culling would
    // need a compute compaction pass (documented future work). A field
    // is culled only when the whole sphere leaves the frustum.
    [[nodiscard]] float boundsRadius(float meshRadius) const;
};

// Expand the recipe into instance data. Deterministic for a given
// component + base matrix: the same scene always produces the same
// field, so screenshots and tests are stable.
[[nodiscard]] std::vector<InstanceData> generateInstances(const InstancingComponent& component,
                                                          const glm::mat4& baseWorld);

} // namespace nebula
