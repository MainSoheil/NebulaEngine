#include "nebula/renderer/Particles.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

namespace nebula {
namespace {

bool finite(float value) { return std::isfinite(value); }
bool finite(const glm::vec3& value) { return finite(value.x) && finite(value.y) && finite(value.z); }
bool finite(const glm::vec4& value) {
    return finite(value.x) && finite(value.y) && finite(value.z) && finite(value.w);
}

float clampFinite(float value, float low, float high, float fallback) {
    return finite(value) ? std::clamp(value, low, high) : fallback;
}

glm::vec3 clampFinite(const glm::vec3& value, float limit, const glm::vec3& fallback) {
    if (!finite(value)) return fallback;
    return glm::clamp(value, glm::vec3{-limit}, glm::vec3{limit});
}

glm::vec4 clampFinite(const glm::vec4& value, float limit, const glm::vec4& fallback) {
    if (!finite(value)) return fallback;
    return glm::clamp(value, glm::vec4{-limit}, glm::vec4{limit});
}

} // namespace

std::optional<std::string> ParticleComponent::validationError() const {
    if (maxParticles == 0) return "maxParticles must be at least 1";
    if (!finite(emissionRate) || emissionRate < 0.0f)
        return "emissionRate must be finite and >= 0";
    if (!finite(lifetime) || lifetime <= 0.0f) return "lifetime must be finite and > 0";
    if (!finite(lifetimeJitter) || lifetimeJitter < 0.0f || lifetimeJitter > 1.0f)
        return "lifetimeJitter must be in [0, 1]";
    if (!finite(speed) || speed < 0.0f) return "speed must be finite and >= 0";
    if (!finite(speedJitter) || speedJitter < 0.0f || speedJitter > 1.0f)
        return "speedJitter must be in [0, 1]";
    if (!finite(direction) || glm::length(direction) < 1e-6f)
        return "direction must be finite and non-zero";
    if (!finite(boxExtents) || boxExtents.x < 0.0f || boxExtents.y < 0.0f ||
        boxExtents.z < 0.0f)
        return "boxExtents must be finite and >= 0";
    if (!finite(coneAngleDegrees) || coneAngleDegrees < 0.0f || coneAngleDegrees > 180.0f)
        return "coneAngleDegrees must be in [0, 180]";
    if (!finite(gravity)) return "gravity must be finite";
    if (!finite(drag) || drag < 0.0f) return "drag must be finite and >= 0";
    if (!finite(attractorOffset) || !finite(attractorStrength))
        return "attractor offset/strength must be finite";
    if (!finite(repulsorOffset) || !finite(repulsorStrength))
        return "repulsor offset/strength must be finite";
    if (!finite(planeHeight)) return "planeHeight must be finite";
    if (!finite(sphereOffset) || !finite(sphereRadius) || sphereRadius < 0.0f)
        return "sphere offset must be finite and sphereRadius >= 0";
    if (!finite(restitution) || restitution < 0.0f || restitution > 1.0f)
        return "restitution must be in [0, 1]";
    if (!finite(bounceFriction) || bounceFriction < 0.0f || bounceFriction > 1.0f)
        return "bounceFriction must be in [0, 1]";
    if (!finite(startSize) || startSize <= 0.0f || !finite(endSize) || endSize <= 0.0f)
        return "startSize/endSize must be finite and > 0";
    if (!finite(startColor) || !finite(endColor)) return "colours must be finite";
    if (!finite(cullingRadius) || cullingRadius < 0.0f)
        return "cullingRadius must be finite and >= 0";
    return std::nullopt;
}

ParticleComponent ParticleComponent::sanitized() const {
    ParticleComponent result = *this;
    // Two million particles is 64 MiB of storage buffer; past that the
    // author almost certainly typed an extra zero. The renderer clamps
    // further to the device's storage-buffer range.
    result.maxParticles = std::clamp(maxParticles, 1u, 2000000u);
    result.emissionRate = clampFinite(emissionRate, 0.0f, 1.0e7f, 0.0f);
    result.lifetime = clampFinite(lifetime, 0.01f, 3600.0f, 3.0f);
    result.lifetimeJitter = clampFinite(lifetimeJitter, 0.0f, 0.95f, 0.0f);
    result.coneAngleDegrees = clampFinite(coneAngleDegrees, 0.0f, 180.0f, 22.0f);
    result.boxExtents = glm::max(clampFinite(boxExtents, 1.0e4f, glm::vec3{0.4f, 0.1f, 0.4f}),
                                 glm::vec3{0.0f});
    result.direction = finite(direction) && glm::length(direction) > 1e-6f
                           ? glm::normalize(direction)
                           : glm::vec3{0.0f, 1.0f, 0.0f};
    result.speed = clampFinite(speed, 0.0f, 1.0e4f, 0.0f);
    result.speedJitter = clampFinite(speedJitter, 0.0f, 0.95f, 0.0f);
    result.gravity = clampFinite(gravity, 1.0e4f, glm::vec3{0.0f});
    result.drag = clampFinite(drag, 0.0f, 100.0f, 0.0f);
    result.attractorOffset = clampFinite(attractorOffset, 1.0e5f, glm::vec3{0.0f});
    result.attractorStrength = clampFinite(attractorStrength, -1.0e6f, 1.0e6f, 0.0f);
    result.repulsorOffset = clampFinite(repulsorOffset, 1.0e5f, glm::vec3{0.0f});
    result.repulsorStrength = clampFinite(repulsorStrength, -1.0e6f, 1.0e6f, 0.0f);
    result.planeHeight = clampFinite(planeHeight, -1.0e5f, 1.0e5f, 0.0f);
    result.sphereOffset = clampFinite(sphereOffset, 1.0e5f, glm::vec3{0.0f});
    result.sphereRadius = clampFinite(sphereRadius, 0.0f, 1.0e5f, 0.0f);
    result.restitution = clampFinite(restitution, 0.0f, 1.0f, 0.45f);
    result.bounceFriction = clampFinite(bounceFriction, 0.0f, 1.0f, 0.25f);
    result.startSize = clampFinite(startSize, 0.001f, 100.0f, 0.06f);
    result.endSize = clampFinite(endSize, 0.001f, 100.0f, 0.02f);
    result.startColor = clampFinite(startColor, 1.0e3f, glm::vec4{1.0f});
    result.endColor = clampFinite(endColor, 1.0e3f, glm::vec4{1.0f, 1.0f, 1.0f, 0.0f});
    result.startColor.a = std::clamp(result.startColor.a, 0.0f, 1.0f);
    result.endColor.a = std::clamp(result.endColor.a, 0.0f, 1.0f);
    result.cullingRadius = clampFinite(cullingRadius, 0.0f, 1.0e5f, 0.0f);
    return result;
}

float ParticleComponent::estimatedAlive() const {
    const ParticleComponent clean = sanitized();
    if (clean.emissionRate <= 0.0f) return static_cast<float>(clean.maxParticles);
    return std::min(static_cast<float>(clean.maxParticles),
                    clean.emissionRate * clean.lifetime);
}

float ParticleComponent::autoCullingRadius() const {
    const ParticleComponent clean = sanitized();
    if (clean.cullingRadius > 0.0f) return clean.cullingRadius;
    // Ballistic reach plus gravity fall, with headroom for bounces and
    // the attractor. Deliberately generous: a too-large sphere only
    // costs a draw call, a too-small one pops visibly.
    const float reach = clean.speed * (1.0f + clean.speedJitter) * clean.lifetime;
    const float fall = 0.5f * glm::length(clean.gravity) * clean.lifetime * clean.lifetime;
    const float emitterExtent = glm::length(clean.boxExtents);
    return reach + fall * 0.25f + emitterExtent + 1.0f;
}

std::uint32_t particleWorkgroupCount(std::uint32_t count, std::uint32_t localSize) {
    if (count == 0 || localSize == 0) return 0;
    return (count + localSize - 1) / localSize;
}

} // namespace nebula
