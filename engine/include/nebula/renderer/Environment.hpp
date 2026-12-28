#pragma once

#include <glm/vec3.hpp>

#include <algorithm>
#include <cmath>

namespace nebula {

// How the HDR linear frame is squeezed into display range at the end of the
// frame. The exact curves live in RenderMath.hpp (toneMap) and are mirrored
// by the post shader; change one and you must change the other.
enum class ToneMapping { None, Reinhard, ACES };

// The analytic sky and the ambient light it produces. Colours are linear
// RGB. The sky is a three-stop vertical gradient (see renderMath::skyColor):
// zenith overhead, horizon at eye level, ground below. The same gradient
// feeds the ambient term through spherical harmonics
// (renderMath::computeSkySh), so the background and the lighting always
// agree with each other.
struct EnvironmentSettings {
    // Gates drawing the sky as the background. It does not gate the ambient
    // light the sky produces: a scene can hide the sky (clear colour shows
    // instead) and still be lit by it. Turn ambientIntensity down for that.
    bool skyEnabled = true;
    glm::vec3 zenithColor{0.08f, 0.18f, 0.42f};
    glm::vec3 horizonColor{0.62f, 0.72f, 0.86f};
    glm::vec3 groundColor{0.16f, 0.13f, 0.10f};
    float skyIntensity = 1.0f;     // scales sky radiance (background + ambient)
    float ambientIntensity = 1.0f; // scales only the sky-derived ambient term
};

// Final image formation, applied after lighting in linear HDR space.
struct PostSettings {
    ToneMapping toneMapping = ToneMapping::ACES;
    float exposure = 1.0f; // multiplier applied before tone mapping
    // MSAA sample count for the HDR scene pass (M10): 1 = off, else
    // 2/4/8. The renderer clamps this to what the GPU + formats support
    // (queried, never assumed) and reports the count actually used in
    // RenderStats::msaaSamples. Changing it recreates the scene
    // pipelines (a resize-style waitIdle), so it is a quality setting,
    // not something to animate per frame.
    int msaaSamples = 4;
    // Bloom (M10): a bright-pass + separable blur at half resolution,
    // composited in exposure-scaled HDR space before tone mapping, so
    // the threshold is in post-exposure units (1.0 = display white
    // before the curve) and raising exposure blooms more, as a camera
    // would. See renderMath::bloomContribution for the exact curve the
    // shader mirrors.
    bool bloomEnabled = true;
    float bloomThreshold = 1.0f;  // post-exposure luminance where bloom starts
    float bloomSoftKnee = 0.5f;   // soft transition width, fraction of threshold
    float bloomIntensity = 0.35f; // composite multiplier for the blurred glow
    float bloomRadius = 1.0f;     // blur step scale in half-res texels
    // Clamp every field to its supported range, replacing non-finite
    // values with defaults. The renderer, serializer tests and editor
    // all go through this so an authored NaN or a hand-edited scene
    // file cannot produce an invalid pipeline or a NaN frame.
    [[nodiscard]] PostSettings sanitized() const {
        PostSettings out = *this;
        const auto finiteOr = [](float value, float fallback) {
            return std::isfinite(value) ? value : fallback;
        };
        out.exposure = std::clamp(finiteOr(out.exposure, 1.0f), 0.0f, 64.0f);
        // Round down to a power of two in [1, 8]: 3 -> 2, 5..7 -> 4.
        int samples = 1;
        while (samples * 2 <= std::min(out.msaaSamples, 8)) samples *= 2;
        out.msaaSamples = samples;
        out.bloomThreshold = std::clamp(finiteOr(out.bloomThreshold, 1.0f), 0.0f, 16.0f);
        out.bloomSoftKnee = std::clamp(finiteOr(out.bloomSoftKnee, 0.5f), 0.0f, 1.0f);
        out.bloomIntensity = std::clamp(finiteOr(out.bloomIntensity, 0.35f), 0.0f, 4.0f);
        out.bloomRadius = std::clamp(finiteOr(out.bloomRadius, 1.0f), 0.25f, 4.0f);
        return out;
    }
};

} // namespace nebula
