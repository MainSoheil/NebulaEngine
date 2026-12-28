#include "nebula/renderer/NBody.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace nebula {
namespace {

std::uint32_t hash32(std::uint32_t value) {
    value += 0x9e3779b9u;
    value = (value ^ (value >> 16)) * 0x21f0aaadu;
    value = (value ^ (value >> 15)) * 0x735a2d97u;
    return value ^ (value >> 15);
}

float unitFloat(std::uint32_t bits) {
    return static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
}

bool finite(float value) { return std::isfinite(value); }
bool finite(const glm::vec4& value) {
    return finite(value.x) && finite(value.y) && finite(value.z) && finite(value.w);
}

float clampFinite(float value, float low, float high, float fallback) {
    return finite(value) ? std::clamp(value, low, high) : fallback;
}

} // namespace

std::optional<std::string> NBodyComponent::validationError() const {
    if (bodyCount == 0) return "bodyCount must be at least 1";
    if (!finite(gravitationalConstant) || gravitationalConstant < 0.0f)
        return "gravitationalConstant must be finite and >= 0";
    if (!finite(softening) || softening < 0.0f)
        return "softening must be finite and >= 0";
    if (!finite(discRadius) || discRadius <= 0.0f)
        return "discRadius must be finite and > 0";
    if (!finite(discThickness) || discThickness < 0.0f)
        return "discThickness must be finite and >= 0";
    if (!finite(centralMass) || centralMass < 0.0f)
        return "centralMass must be finite and >= 0";
    if (!finite(bodyMass) || bodyMass < 0.0f) return "bodyMass must be finite and >= 0";
    if (!finite(timeScale) || timeScale < 0.0f)
        return "timeScale must be finite and >= 0";
    if (substeps < 1) return "substeps must be at least 1";
    if (!finite(particleSize) || particleSize <= 0.0f)
        return "particleSize must be finite and > 0";
    if (!finite(innerColor) || !finite(outerColor)) return "colours must be finite";
    return std::nullopt;
}

NBodyComponent NBodyComponent::sanitized() const {
    NBodyComponent result = *this;
    // 262144 bodies is 8 MiB per state buffer and 6.9e10 pairwise
    // interactions per step -- already far past interactive on most
    // GPUs. The renderer clamps further to device limits.
    result.bodyCount = std::clamp(bodyCount, 1u, 262144u);
    result.gravitationalConstant = clampFinite(gravitationalConstant, 0.0f, 1.0e6f, 1.0f);
    result.softening = clampFinite(softening, 0.0f, 100.0f, 0.08f);
    result.discRadius = clampFinite(discRadius, 0.01f, 1.0e4f, 7.0f);
    result.discThickness = clampFinite(discThickness, 0.0f, 1.0e4f, 0.18f);
    result.centralMass = clampFinite(centralMass, 0.0f, 1.0e9f, 0.0f);
    result.bodyMass = clampFinite(bodyMass, 0.0f, 1.0e6f, 0.0f);
    result.timeScale = clampFinite(timeScale, 0.0f, 1000.0f, 1.0f);
    result.substeps = std::clamp(substeps, 1, 64);
    result.particleSize = clampFinite(particleSize, 0.001f, 100.0f, 0.055f);
    if (!finite(result.innerColor)) result.innerColor = glm::vec4{1.0f};
    if (!finite(result.outerColor)) result.outerColor = glm::vec4{1.0f};
    result.innerColor.a = std::clamp(result.innerColor.a, 0.0f, 1.0f);
    result.outerColor.a = std::clamp(result.outerColor.a, 0.0f, 1.0f);
    return result;
}

std::vector<NBodyState> generateNBodyInitialState(const NBodyComponent& component) {
    const NBodyComponent clean = component.sanitized();
    std::vector<NBodyState> bodies;
    bodies.reserve(clean.bodyCount);
    for (std::uint32_t i = 0; i < clean.bodyCount; ++i) {
        std::uint32_t stream = hash32(clean.seed ^ (i * 0x85ebca6bu));
        const auto draw = [&stream] {
            stream = hash32(stream);
            return unitFloat(stream);
        };
        // Radius: sqrt distribution is uniform over disc area; the
        // extra power biases mass toward the centre like a galaxy.
        const float radiusNorm = std::pow(draw(), 0.65f);
        const float radius = std::max(radiusNorm * clean.discRadius, 0.25f);
        const float angle = draw() * 2.0f * std::numbers::pi_v<float>;
        const glm::vec3 position{std::cos(angle) * radius,
                                 (draw() * 2.0f - 1.0f) * clean.discThickness *
                                     (1.0f - radiusNorm * 0.7f),
                                 std::sin(angle) * radius};
        // Circular-orbit speed around the central mass, with jitter so
        // neighbouring bodies shear instead of rotating as a solid.
        // Mutual gravity is a perturbation on top of this.
        const float orbitSpeed =
            std::sqrt(clean.gravitationalConstant * clean.centralMass / radius);
        const float speed = orbitSpeed * (0.90f + 0.20f * draw());
        const glm::vec3 tangent{-std::sin(angle), 0.0f, std::cos(angle)};
        glm::vec3 velocity = tangent * speed;
        velocity.y = (draw() * 2.0f - 1.0f) * orbitSpeed * 0.03f;
        bodies.push_back(NBodyState{{position, radiusNorm}, {velocity, clean.bodyMass}});
    }
    return bodies;
}

} // namespace nebula
