#pragma once

#include <glm/vec3.hpp>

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
};

} // namespace nebula
