#pragma once

// Pure rendering mathematics: shadow camera fitting (directional M5,
// spot/point M10), shadow slot selection, MSAA/bloom config maths,
// tone mapping, and the analytic sky with its spherical-harmonic ambient.
//
// No Vulkan, SDL or ImGui types, and no state: everything here is a function
// of its arguments, so it is unit-tested without a GPU (EngineTests) and the
// shaders mirror the formulas documented below. Header-only on purpose --
// these are small closed-form helpers shared by the renderer, the editor
// and the tests, and inlining keeps them free of link-order concerns.
//
// Conventions (the same as Camera):
//  - Right-handed world, +Y up. A camera/light looks along its forward
//    direction; view space has -Z forward, +X right, +Y up.
//  - Projection matrices produce Vulkan clip space: NDC x/y in [-1, 1],
//    depth in [0, 1]. There is NO Y-flip in the matrix; the renderer flips
//    Y once with a negative viewport height, exactly as for the main
//    camera (see Camera::projectionMatrix).

#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Light.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/mat4x4.hpp>
#include <glm/trigonometric.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>

namespace nebula::renderMath {

// ---------------------------------------------------------------------------
// Directional shadow camera
// ---------------------------------------------------------------------------

// An orthographic camera placed "at the sun", looking along the light
// direction, framing a world-space AABB. Render casters into the shadow map
// with viewProjection; sample it by transforming receivers with the same
// matrix (see clipToShadowUv).
struct DirectionalShadowCamera {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 viewProjection{1.0f}; // projection * view
    glm::vec3 eye{0.0f};           // where the shadow camera sits (world)
    float extent = 0.0f;            // ortho half-extent actually used, metres
    float nearPlane = 0.0f;         // distances from eye along the light dir
    float farPlane = 0.0f;
};

// Fit a directional shadow camera around [boundsMin, boundsMax].
//
// lightDirection is the direction the light travels (Light::direction); it
// need not be normalized, and a zero vector falls back to straight down.
// The bounds must contain every caster and receiver that matters: anything
// outside the fitted box is outside the shadow map.
//
// extentOverride > 0 is used verbatim as the ortho half-extent (metres,
// both axes -- the map is square), centred on the bounds centre; corners
// of the bounds may then fall outside the map, which is the point: a small
// extent buys texel density where the action is. extentOverride <= 0
// auto-fits: the smallest square half-extent that contains all eight AABB
// corners in light space.
//
// Depth is fitted to the corners too, with the eye pulled back along the
// light direction so nearPlane stays positive. Because the fit is exact,
// a caster sitting exactly on the bounds face toward the light lands at
// depth ~0; callers who clip casters against the bounds should pad the
// bounds a little toward the light.
[[nodiscard]] inline DirectionalShadowCamera
fitDirectionalShadowCamera(glm::vec3 lightDirection, glm::vec3 boundsMin,
                           glm::vec3 boundsMax, float extentOverride) {
    glm::vec3 forward = lightDirection;
    const float length = glm::length(forward);
    forward = length > 1e-6f ? forward / length : glm::vec3{0.0f, -1.0f, 0.0f};

    // Light-space basis, lookAt-style: right/up span the shadow map plane.
    // Straight up/down lights make the world-up hint degenerate, so swap in
    // a Z hint there; the choice is arbitrary but must be deterministic.
    const glm::vec3 upHint =
        std::abs(forward.y) > 0.99f ? glm::vec3{0.0f, 0.0f, 1.0f} : glm::vec3{0.0f, 1.0f, 0.0f};
    const glm::vec3 right = glm::normalize(glm::cross(forward, upHint));
    const glm::vec3 up = glm::cross(right, forward);

    const glm::vec3 center = (boundsMin + boundsMax) * 0.5f;
    const float radius = std::max(glm::length(boundsMax - boundsMin) * 0.5f, 0.01f);

    // Project the corners into light space (relative to the centre) to find
    // the tight square extent and the depth range along the light.
    float extent = 0.0f;
    float minAlong = 0.0f; // distance along `forward` from the centre plane
    float maxAlong = 0.0f;
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 point{(corner & 1) ? boundsMax.x : boundsMin.x,
                              (corner & 2) ? boundsMax.y : boundsMin.y,
                              (corner & 4) ? boundsMax.z : boundsMin.z};
        const glm::vec3 offset = point - center;
        extent = std::max({extent, std::abs(glm::dot(right, offset)),
                           std::abs(glm::dot(up, offset))});
        const float along = glm::dot(forward, offset);
        minAlong = std::min(minAlong, along);
        maxAlong = std::max(maxAlong, along);
    }
    if (extentOverride > 0.0f)
        extent = extentOverride;
    else
        extent = std::max(extent, 0.01f); // degenerate (point) bounds

    // Pull the eye back past the nearest corner so nearPlane > 0. The pad
    // also gives casters slightly outside the bounds (toward the light) a
    // chance to still land inside the depth range.
    const float pad = std::max(1.0f, radius * 0.1f);
    const glm::vec3 eye = center - forward * (radius + pad);
    const float nearPlane = radius + pad + minAlong; // >= pad, since |minAlong| <= radius
    const float farPlane = radius + pad + maxAlong;

    DirectionalShadowCamera camera;
    camera.eye = eye;
    camera.extent = extent;
    camera.nearPlane = nearPlane;
    camera.farPlane = farPlane;
    // View: rows are right / up / -forward, translation moves the eye to
    // the origin. Written out instead of glm::lookAt so the basis above is
    // the single source of truth.
    camera.view = glm::mat4{
        glm::vec4{right.x, up.x, -forward.x, 0.0f},
        glm::vec4{right.y, up.y, -forward.y, 0.0f},
        glm::vec4{right.z, up.z, -forward.z, 0.0f},
        glm::vec4{-glm::dot(right, eye), -glm::dot(up, eye), glm::dot(forward, eye), 1.0f}};
    // Orthographic projection, Vulkan depth [0, 1], no Y-flip (negative
    // viewport height handles it, as for the main camera). Built by hand
    // rather than glm::ortho so the depth range does not silently depend
    // on GLM_FORCE_DEPTH_ZERO_TO_ONE being defined in the including TU.
    const float depthRange = std::max(farPlane - nearPlane, 1e-4f);
    camera.projection = glm::mat4{0.0f};
    camera.projection[0][0] = 1.0f / extent;
    camera.projection[1][1] = 1.0f / extent;
    camera.projection[2][2] = -1.0f / depthRange;
    camera.projection[3][2] = -nearPlane / depthRange;
    camera.projection[3][3] = 1.0f;
    camera.viewProjection = camera.projection * camera.view;
    return camera;
}

// Shadow-map lookup coordinates for a point already in shadow clip space
// (ndc = clip.xyz / clip.w; for this ortho camera w is 1). Returns
// (u, v, depth) ready for a depth-texture sample/compare.
//
// This assumes the shadow pass was rendered with a NEGATIVE viewport
// height, matching the main camera: NDC +Y then lands on framebuffer row
// 0, i.e. texture v = 0, so v flips here. If a shadow pass ever renders
// with a positive viewport height instead, v must be 0.5 + 0.5 * ndc.y --
// do not mix the two. The GLSL sampling code mirrors this function.
[[nodiscard]] inline glm::vec3 clipToShadowUv(glm::vec3 ndc) {
    return {0.5f + 0.5f * ndc.x, 0.5f - 0.5f * ndc.y, ndc.z};
}


// ---------------------------------------------------------------------------
// Spot + point shadow cameras (M10)
// ---------------------------------------------------------------------------

// View matrix for a shadow camera at `eye` looking along `forward` with
// the given up hint, using the same basis convention as the directional
// fit above (right = forward x upHint, up = right x forward, so
// right x up = -forward: a proper right-handed camera, no mirroring).
// A zero forward falls back to straight down; a hint parallel to the
// forward falls back to a Z hint, deterministically.
[[nodiscard]] inline glm::mat4 shadowViewMatrix(glm::vec3 eye, glm::vec3 forward,
                                                glm::vec3 upHint) {
    const float length = glm::length(forward);
    forward = length > 1e-6f ? forward / length : glm::vec3{0.0f, -1.0f, 0.0f};
    glm::vec3 hint = upHint;
    if (std::abs(glm::dot(forward, glm::normalize(hint))) > 0.99f)
        hint = std::abs(forward.y) > 0.99f ? glm::vec3{0.0f, 0.0f, 1.0f}
                                           : glm::vec3{0.0f, 1.0f, 0.0f};
    const glm::vec3 right = glm::normalize(glm::cross(forward, hint));
    const glm::vec3 up = glm::cross(right, forward);
    return glm::mat4{glm::vec4{right.x, up.x, -forward.x, 0.0f},
                     glm::vec4{right.y, up.y, -forward.y, 0.0f},
                     glm::vec4{right.z, up.z, -forward.z, 0.0f},
                     glm::vec4{-glm::dot(right, eye), -glm::dot(up, eye),
                               glm::dot(forward, eye), 1.0f}};
}

// Perspective projection for shadow cameras: square aspect, Vulkan clip
// depth [0, 1], NO Y-flip (the negative viewport height flips, exactly
// as for the main and directional shadow cameras). Built by hand like
// the ortho fit so the depth range never depends on GLM defines.
// A point at distance d along the forward axis lands at depth
// pointShadowDepth(d, near, far) below.
[[nodiscard]] inline glm::mat4 shadowPerspectiveProjection(float fovYRadians,
                                                           float nearPlane,
                                                           float farPlane) {
    const float f = 1.0f / std::tan(fovYRadians * 0.5f);
    const float a = farPlane / (nearPlane - farPlane); // negative
    glm::mat4 projection{0.0f};
    projection[0][0] = f;
    projection[1][1] = f;
    projection[2][2] = a;
    projection[3][2] = a * nearPlane;
    projection[2][3] = -1.0f;
    return projection;
}

// Depth a point at view-depth `distance` from a perspective shadow
// camera stores, in [0, 1]: 0 at the near plane, 1 at the far plane,
// heavily non-linear in between (most precision near the light, which
// is where shadow acne would otherwise bite). The mesh shader mirrors
// this to compare a receiver against the stored cube depth, feeding it
// the major-axis component of light->receiver (planar face depth), NOT
// the radial distance: cube faces store planar depth, and comparing
// radial receiver depth against it shadows everything off-axis.
[[nodiscard]] inline float pointShadowDepth(float distance, float nearPlane,
                                            float farPlane) {
    const float d = std::max(distance, 1e-6f);
    return farPlane * (d - nearPlane) / ((farPlane - nearPlane) * d);
}

// Near/far for a point/spot shadow camera from the light's range: far
// is the range (attenuation is zero beyond it, so shadowing there is
// moot), near is a small fraction of it, clamped so a huge range does
// not push the near plane metres out (casters closer than near would
// be clipped and leak light) and a tiny range still yields near < far.
inline void shadowNearFar(float range, float& nearPlane, float& farPlane) {
    farPlane = std::max(range, 0.2f);
    nearPlane = std::clamp(farPlane * 0.01f, 0.02f, 0.25f);
    nearPlane = std::min(nearPlane, farPlane * 0.5f);
}

struct SpotShadowCamera {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 viewProjection{1.0f};
    float nearPlane = 0.0f;
    float farPlane = 0.0f;
    float fovYDegrees = 0.0f; // after clamping, see below
};

// A perspective camera at the spot light, looking along its direction,
// with a field of view covering the outer cone. The outer angle is
// clamped to [0.5, 85] degrees for the shadow camera: a cone wider
// than that needs a >170 degree frustum, which a single perspective
// map cannot represent usefully (texel density collapses at the rim);
// the light itself still illuminates the full authored cone, only its
// shadow coverage stops at 85 degrees. Sampling mirrors the
// directional path (clipToShadowUv, negative viewport).
[[nodiscard]] inline SpotShadowCamera fitSpotShadowCamera(glm::vec3 position,
                                                          glm::vec3 direction,
                                                          float outerAngleDegrees,
                                                          float range) {
    SpotShadowCamera camera;
    const float outer = std::clamp(outerAngleDegrees, 0.5f, 85.0f);
    camera.fovYDegrees = outer * 2.0f;
    shadowNearFar(range, camera.nearPlane, camera.farPlane);
    const glm::vec3 forward = glm::length(direction) > 1e-6f
                                  ? glm::normalize(direction)
                                  : glm::vec3{0.0f, -1.0f, 0.0f};
    const glm::vec3 upHint = std::abs(forward.y) > 0.99f
                                 ? glm::vec3{0.0f, 0.0f, 1.0f}
                                 : glm::vec3{0.0f, 1.0f, 0.0f};
    camera.view = shadowViewMatrix(position, forward, upHint);
    camera.projection = shadowPerspectiveProjection(
        glm::radians(camera.fovYDegrees), camera.nearPlane, camera.farPlane);
    camera.viewProjection = camera.projection * camera.view;
    return camera;
}

// Cube shadow camera for a point light: six 90-degree faces in Vulkan
// cube-layer order (+X, -X, +Y, -Y, +Z, -Z). The up hints are the ones
// that make each rendered face line up with samplerCube direction
// lookup under Nebula's negative-viewport convention (derived from the
// cube-map texcoord table; the unit tests pin the centre and edge
// directions of every face). Dual-paraboloid was rejected: it needs a
// custom depth encoding + vertex warping, distorts texel density at
// the rim, and still needs two passes -- the cube is six ordinary
// depth passes reusing the directional/spot pipeline unchanged, and
// hardware cube sampling handles face selection. See ADR 0011.
struct PointShadowCamera {
    std::array<glm::mat4, 6> viewProjection{};
    float nearPlane = 0.0f;
    float farPlane = 0.0f;
};

[[nodiscard]] inline glm::vec3 pointShadowFaceDirection(int face) {
    switch (face) {
    case 0: return {1.0f, 0.0f, 0.0f};
    case 1: return {-1.0f, 0.0f, 0.0f};
    case 2: return {0.0f, 1.0f, 0.0f};
    case 3: return {0.0f, -1.0f, 0.0f};
    case 4: return {0.0f, 0.0f, 1.0f};
    default: return {0.0f, 0.0f, -1.0f};
    }
}

[[nodiscard]] inline glm::vec3 pointShadowFaceUp(int face) {
    switch (face) {
    case 2: return {0.0f, 0.0f, 1.0f};
    case 3: return {0.0f, 0.0f, -1.0f};
    default: return {0.0f, -1.0f, 0.0f};
    }
}

[[nodiscard]] inline PointShadowCamera fitPointShadowCamera(glm::vec3 position,
                                                            float range) {
    PointShadowCamera camera;
    shadowNearFar(range, camera.nearPlane, camera.farPlane);
    const glm::mat4 projection = shadowPerspectiveProjection(
        glm::radians(90.0f), camera.nearPlane, camera.farPlane);
    for (int face = 0; face < 6; ++face) {
        camera.viewProjection[static_cast<std::size_t>(face)] =
            projection * shadowViewMatrix(position, pointShadowFaceDirection(face),
                                          pointShadowFaceUp(face));
    }
    return camera;
}

// Which shadow slot each light gets. Codes (mirrored by mesh.frag):
//   0 = unshadowed, 1 = the directional map,
//   2..5 = spot slots 0..3, 6..7 = point slots 0..1.
// Selection is first-come in light order per type, capped by the
// kMax*ShadowLights constants in Light.hpp; `dropped` counts casters
// that lost the race so the renderer can warn once with a number.
struct ShadowSlotAssignment {
    std::array<int, 8> code{}; // per light index, first 8 lights
    int directional = 0;
    int spot = 0;
    int point = 0;
    int dropped = 0;
};

[[nodiscard]] inline ShadowSlotAssignment
assignShadowSlots(std::span<const Light> lights) {
    ShadowSlotAssignment assignment;
    assignment.code.fill(0);
    const std::size_t count = std::min<std::size_t>(lights.size(), 8);
    for (std::size_t i = 0; i < count; ++i) {
        const Light& light = lights[i];
        if (!light.castShadow) continue;
        switch (light.type) {
        case LightType::Directional:
            if (assignment.directional < kMaxDirectionalShadowLights) {
                assignment.code[i] = 1;
                ++assignment.directional;
            } else {
                ++assignment.dropped;
            }
            break;
        case LightType::Spot:
            if (assignment.spot < kMaxSpotShadowLights) {
                assignment.code[i] = 2 + assignment.spot;
                ++assignment.spot;
            } else {
                ++assignment.dropped;
            }
            break;
        case LightType::Point:
            if (assignment.point < kMaxPointShadowLights) {
                assignment.code[i] = 6 + assignment.point;
                ++assignment.point;
            } else {
                ++assignment.dropped;
            }
            break;
        }
    }
    return assignment;
}

// ---------------------------------------------------------------------------
// MSAA + bloom config maths (M10)
// ---------------------------------------------------------------------------

// Highest sample count in `supportedMask` (bit s set = s samples
// supported, e.g. (1<<1)|(1<<2)|(1<<4)) that does not exceed the
// requested count after PostSettings::sanitized() normalisation.
// Always at least 1: MSAA off is the universal fallback, never an
// error. The renderer builds the mask from queried device limits and
// image-format properties; this function is the pure clamp, tested
// without a GPU.
[[nodiscard]] inline int clampMsaaSamples(int requested, std::uint32_t supportedMask) {
    int wanted = 1;
    while (wanted * 2 <= std::min(requested, 8)) wanted *= 2;
    for (int samples = wanted; samples >= 1; samples /= 2) {
        if (supportedMask & (1u << static_cast<unsigned>(samples))) return samples;
    }
    return 1;
}

// Bloom bright-pass weight for a post-exposure luminance: 0 below
// threshold - knee, 1 above threshold + knee, smoothstep between,
// where knee = threshold * softKnee (the classic soft-threshold from
// Unity's bloom, also used by three.js UnrealBloomPass). A zero
// threshold blooms everything (weight 1 for any positive luminance);
// the shader mirrors this exactly.
[[nodiscard]] inline float bloomWeight(float luminance, float threshold,
                                       float softKnee) {
    const float knee = std::max(threshold * std::clamp(softKnee, 0.0f, 1.0f), 1e-5f);
    const float x = std::clamp((luminance - threshold + knee) / (2.0f * knee),
                               0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

// What the bright pass writes for one HDR pixel: exposure-scaled
// colour times the soft-threshold weight of its luminance (Rec. 709
// weights, the same the shader uses). Exposure is applied here, before
// the threshold, which is what makes the threshold exposure-aware:
// doubling exposure doubles every luminance the threshold sees.
[[nodiscard]] inline glm::vec3 bloomContribution(glm::vec3 hdrColor, float exposure,
                                                 float threshold, float softKnee) {
    const glm::vec3 exposed = glm::max(hdrColor, glm::vec3{0.0f}) *
                              std::max(exposure, 0.0f);
    const float luminance =
        glm::dot(exposed, glm::vec3{0.2126f, 0.7152f, 0.0722f});
    return exposed * bloomWeight(luminance, threshold, softKnee);
}

// ---------------------------------------------------------------------------
// Tone mapping
// ---------------------------------------------------------------------------
//
// The post shader mirrors these formulas exactly. Exposure is applied
// first, then the curve, per channel, on linear HDR colour:
//
//   c = max(colour, 0) * max(exposure, 0)
//   None:     c                                  (unclamped; the swapchain
//                                                 format clamps on write)
//   Reinhard: c / (1 + c)
//   ACES:     clamp((c * (2.51c + 0.03)) / (c * (2.43c + 0.59) + 0.14),
//                   0, 1)   -- Stephen Hill / Krzysztof Narkowicz fit of the
//                              ACES filmic curve, as widely used in engines
//
// Negative input is clamped to zero rather than fed to the curves (HDR
// targets can hold small negatives after filtering; the curves are not
// defined for them).

[[nodiscard]] inline float toneMapChannel(float color, ToneMapping mode, float exposure) {
    const float c = std::max(color, 0.0f) * std::max(exposure, 0.0f);
    switch (mode) {
    case ToneMapping::None: return c;
    case ToneMapping::Reinhard: return c / (1.0f + c);
    case ToneMapping::ACES:
        return std::clamp((c * (2.51f * c + 0.03f)) / (c * (2.43f * c + 0.59f) + 0.14f),
                          0.0f, 1.0f);
    }
    return c;
}

[[nodiscard]] inline glm::vec3 toneMap(glm::vec3 color, ToneMapping mode, float exposure) {
    return {toneMapChannel(color.x, mode, exposure),
            toneMapChannel(color.y, mode, exposure),
            toneMapChannel(color.z, mode, exposure)};
}

// ---------------------------------------------------------------------------
// Analytic sky + spherical-harmonic ambient
// ---------------------------------------------------------------------------
//
// Sky gradient (mirrored by the sky shader). For a normalized direction d
// with h = d.y:
//
//   h >= 0: mix(horizonColor, zenithColor, pow(h, 0.6))
//   h <  0: mix(horizonColor, groundColor, pow(-h, 0.5))
//
// then multiplied by skyIntensity. The exponents hug the horizon colour
// near eye level and reach the zenith/ground colours exactly at the poles.
// skyEnabled is deliberately ignored here: it gates drawing the sky as
// background, not the light the sky casts (see EnvironmentSettings).

[[nodiscard]] inline glm::vec3 skyColor(glm::vec3 direction,
                                        const EnvironmentSettings& environment) {
    const float length = glm::length(direction);
    const glm::vec3 d = length > 1e-6f ? direction / length : glm::vec3{0.0f, 1.0f, 0.0f};
    const float h = std::clamp(d.y, -1.0f, 1.0f);
    const glm::vec3 color =
        h >= 0.0f ? glm::mix(environment.horizonColor, environment.zenithColor,
                             std::pow(h, 0.6f))
                  : glm::mix(environment.horizonColor, environment.groundColor,
                             std::pow(-h, 0.5f));
    return color * environment.skyIntensity;
}

// L0+L1 (4 coefficient) spherical harmonics of the sky radiance, in the
// standard real-SH basis:
//
//   Y0(dir) = 0.282095                 (1 / (2 sqrt(pi)))
//   Y1(dir) = 0.488603 * dir.y         (sqrt(3 / (4 pi)), m = -1)
//   Y2(dir) = 0.488603 * dir.z         (m = 0)
//   Y3(dir) = 0.488603 * dir.x         (m = +1)
//
// coefficients[i] = integral over the sphere of skyColor(dir) * Yi(dir).
// skyIntensity is baked in (through skyColor); ambientIntensity is not --
// it is applied when evaluating, so one coefficient set serves any ambient
// strength. The GLSL ambient term mirrors evaluateSkyIrradiance.
struct SkySh {
    std::array<glm::vec3, 4> coefficients{};
};

// Project the sky gradient onto L0+L1 SH by deterministic numerical
// integration (Fibonacci sphere). The gradient is smooth, so a few hundred
// samples are far more accurate than the L1 approximation itself; doing it
// numerically keeps the coefficients correct if the gradient shape above
// ever changes, at a cost that is trivial once per frame.
[[nodiscard]] inline SkySh computeSkySh(const EnvironmentSettings& environment) {
    constexpr int kSamples = 512;
    constexpr float kY0 = 0.28209479f; // 1 / (2 sqrt(pi))
    constexpr float kY1 = 0.48860251f; // sqrt(3 / (4 pi))
    const float weight = 4.0f * std::numbers::pi_v<float> / static_cast<float>(kSamples);
    const float goldenAngle = std::numbers::pi_v<float> * (3.0f - std::sqrt(5.0f));

    SkySh sh;
    sh.coefficients.fill(glm::vec3{0.0f});
    for (int i = 0; i < kSamples; ++i) {
        // Fibonacci sphere: near-uniform points, no randomness, same result
        // every call (important: ambient must not shimmer between frames).
        const float y = 1.0f - (static_cast<float>(i) + 0.5f) * 2.0f / kSamples;
        const float ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float theta = goldenAngle * static_cast<float>(i);
        const glm::vec3 dir{std::cos(theta) * ring, y, std::sin(theta) * ring};
        const glm::vec3 radiance = skyColor(dir, environment) * weight;
        sh.coefficients[0] += radiance * kY0;
        sh.coefficients[1] += radiance * (kY1 * dir.y);
        sh.coefficients[2] += radiance * (kY1 * dir.z);
        sh.coefficients[3] += radiance * (kY1 * dir.x);
    }
    return sh;
}

// Diffuse irradiance E(n) = integral of sky radiance * max(n . dir, 0),
// via the SH convolution theorem (Ramamoorthi & Hanrahan): each band is
// scaled by its clamped-cosine coefficient, pi for L0 and 2pi/3 for L1.
//
//   E(n) = pi * 0.282095 * c0
//        + (2pi/3) * 0.488603 * (c1 * n.y + c2 * n.z + c3 * n.x)
//        = 0.886227 * c0 + 1.023327 * (c1 * n.y + c2 * n.z + c3 * n.x)
//
// Sanity anchor: a constant unit-radiance sky gives E = pi for every
// normal, as it must. The result is clamped to >= 0 (the L1 fit can dip
// slightly negative opposite a bright hemisphere) and scaled by
// ambientIntensity. Divide by pi for the usual Lambert BRDF term
// (albedo / pi * E); whether that division lives here or in the shader is
// the renderer's choice, but it must happen exactly once.
[[nodiscard]] inline glm::vec3 evaluateSkyIrradiance(const SkySh& sh, glm::vec3 normal,
                                                     float ambientIntensity = 1.0f) {
    const float length = glm::length(normal);
    const glm::vec3 n = length > 1e-6f ? normal / length : glm::vec3{0.0f, 1.0f, 0.0f};
    const glm::vec3 irradiance =
        0.88622693f * sh.coefficients[0] +
        1.02332671f * (sh.coefficients[1] * n.y + sh.coefficients[2] * n.z +
                       sh.coefficients[3] * n.x);
    return glm::max(irradiance, glm::vec3{0.0f}) * std::max(ambientIntensity, 0.0f);
}

// Convenience: sky irradiance for a normal straight from the settings,
// ambientIntensity included. Recomputes the SH projection per call; code
// evaluating many normals should computeSkySh once and reuse it.
[[nodiscard]] inline glm::vec3 skyIrradiance(const EnvironmentSettings& environment,
                                             glm::vec3 normal) {
    return evaluateSkyIrradiance(computeSkySh(environment), normal,
                                 environment.ambientIntensity);
}

} // namespace nebula::renderMath
