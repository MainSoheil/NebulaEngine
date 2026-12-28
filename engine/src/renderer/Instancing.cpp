#include "nebula/renderer/Instancing.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace nebula {
namespace {

// splitmix32: a tiny deterministic hash RNG. The field must be identical
// on every run and platform for a given seed, so no <random> engines
// (their distributions are not portable) and no time-based seeding.
std::uint32_t hash32(std::uint32_t value) {
    value += 0x9e3779b9u;
    value = (value ^ (value >> 16)) * 0x21f0aaadu;
    value = (value ^ (value >> 15)) * 0x735a2d97u;
    return value ^ (value >> 15);
}

float unitFloat(std::uint32_t bits) {
    // Top 24 bits -> [0, 1), exactly representable steps.
    return static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
}

bool finite(float value) { return std::isfinite(value); }
bool finite(const glm::vec4& value) {
    return finite(value.x) && finite(value.y) && finite(value.z) && finite(value.w);
}

} // namespace

std::optional<std::string> InstancingComponent::validationError() const {
    if (columns < 1 || rows < 1 || layers < 1)
        return "columns/rows/layers must each be at least 1";
    if (!finite(spacing) || spacing <= 0.0f) return "spacing must be finite and > 0";
    if (!finite(jitter) || jitter < 0.0f) return "jitter must be finite and >= 0";
    if (!finite(scaleMin) || scaleMin <= 0.0f || !finite(scaleMax) || scaleMax < scaleMin)
        return "scale range must be finite with 0 < scaleMin <= scaleMax";
    if (!finite(rotationJitterDegrees) || rotationJitterDegrees < 0.0f)
        return "rotationJitterDegrees must be finite and >= 0";
    if (!finite(colorA) || !finite(colorB)) return "colours must be finite";
    return std::nullopt;
}

InstancingComponent InstancingComponent::sanitized() const {
    InstancingComponent result = *this;
    // Each dimension clamps to 512 and the total to 262144 instances
    // (20 MiB of instance buffer): generous for a demo field, bounded
    // against a typo turning into a multi-gigabyte allocation.
    result.columns = std::clamp(columns, 1, 512);
    result.rows = std::clamp(rows, 1, 512);
    result.layers = std::clamp(layers, 1, 512);
    while (static_cast<std::int64_t>(result.columns) * result.rows * result.layers > 262144) {
        if (result.layers > 1) --result.layers;
        else if (result.rows > 1) --result.rows;
        else --result.columns;
    }
    result.spacing = finite(spacing) ? std::clamp(spacing, 0.001f, 1.0e4f) : 1.2f;
    result.jitter = finite(jitter) ? std::clamp(jitter, 0.0f, 1.0e4f) : 0.0f;
    result.scaleMin = finite(scaleMin) ? std::clamp(scaleMin, 0.001f, 1.0e3f) : 0.7f;
    result.scaleMax = finite(scaleMax) ? std::clamp(scaleMax, result.scaleMin, 1.0e3f)
                                       : result.scaleMin;
    result.rotationJitterDegrees =
        finite(rotationJitterDegrees) ? std::clamp(rotationJitterDegrees, 0.0f, 3600.0f) : 0.0f;
    if (!finite(result.colorA)) result.colorA = glm::vec4{1.0f};
    if (!finite(result.colorB)) result.colorB = glm::vec4{1.0f};
    return result;
}

std::uint32_t InstancingComponent::instanceCount() const {
    const InstancingComponent clean = sanitized();
    return static_cast<std::uint32_t>(clean.columns) * static_cast<std::uint32_t>(clean.rows) *
           static_cast<std::uint32_t>(clean.layers);
}

float InstancingComponent::boundsRadius(float meshRadius) const {
    const InstancingComponent clean = sanitized();
    const glm::vec3 halfExtent{
        static_cast<float>(clean.columns - 1) * 0.5f * clean.spacing,
        static_cast<float>(clean.layers - 1) * 0.5f * clean.spacing,
        static_cast<float>(clean.rows - 1) * 0.5f * clean.spacing};
    return glm::length(halfExtent) + clean.jitter + meshRadius * clean.scaleMax;
}

std::vector<InstanceData> generateInstances(const InstancingComponent& component,
                                            const glm::mat4& baseWorld) {
    const InstancingComponent clean = component.sanitized();
    std::vector<InstanceData> instances;
    instances.reserve(clean.instanceCount());
    std::uint32_t index = 0;
    for (int layer = 0; layer < clean.layers; ++layer) {
        for (int row = 0; row < clean.rows; ++row) {
            for (int column = 0; column < clean.columns; ++column, ++index) {
                // One hash stream per instance; successive draws re-hash.
                std::uint32_t stream = hash32(clean.seed ^ (index * 0x85ebca6bu));
                const auto draw = [&stream] {
                    stream = hash32(stream);
                    return unitFloat(stream);
                };
                glm::vec3 position{
                    (static_cast<float>(column) - static_cast<float>(clean.columns - 1) * 0.5f) *
                        clean.spacing,
                    static_cast<float>(layer) * clean.spacing,
                    (static_cast<float>(row) - static_cast<float>(clean.rows - 1) * 0.5f) *
                        clean.spacing};
                position.x += (draw() * 2.0f - 1.0f) * clean.jitter;
                position.z += (draw() * 2.0f - 1.0f) * clean.jitter;
                const float yaw = glm::radians((draw() * 2.0f - 1.0f) *
                                               clean.rotationJitterDegrees);
                const float scale = clean.scaleMin + draw() * (clean.scaleMax - clean.scaleMin);
                // Colour: gradient across the field's X axis, broken up
                // by a per-instance variation so it does not band.
                const float gradient = clean.columns > 1
                                           ? static_cast<float>(column) /
                                                 static_cast<float>(clean.columns - 1)
                                           : 0.5f;
                const float mixAmount = std::clamp(gradient + (draw() - 0.5f) * 0.35f, 0.0f, 1.0f);
                InstanceData instance;
                instance.model = baseWorld * glm::translate(glm::mat4{1.0f}, position) *
                                 glm::rotate(glm::mat4{1.0f}, yaw, glm::vec3{0.0f, 1.0f, 0.0f}) *
                                 glm::scale(glm::mat4{1.0f}, glm::vec3{scale});
                instance.color = glm::mix(clean.colorA, clean.colorB, mixAmount);
                instances.push_back(instance);
            }
        }
    }
    return instances;
}

} // namespace nebula
