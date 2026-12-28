#pragma once

#include <glm/vec3.hpp>

namespace nebula {

enum class LightType { Directional, Point, Spot };

// One light. Which fields matter depends on the type:
//  Directional: direction only (the sun). Position is ignored.
//  Point:       position + range. Radiates in every direction.
//  Spot:        position + direction + range + cone angles.
struct Light {
    LightType type = LightType::Directional;
    glm::vec3 color{1.0f};       // linear RGB
    float intensity = 1.0f;
    glm::vec3 position{0.0f};    // world space (scene fills this from the entity)
    glm::vec3 direction{0.0f, -1.0f, 0.0f}; // direction the light travels
    float range = 20.0f;         // point/spot falloff distance, metres
    float innerAngleDegrees = 25.0f; // spot: fully lit inside this cone
    float outerAngleDegrees = 35.0f; // spot: fades to zero at this cone
    bool castShadow = false;
    // Shadow-map settings. M5 implements directional shadow maps only;
    // castShadow on a point/spot light is stored (and serialized) but has
    // no effect yet. The fields below are ignored while castShadow is false.
    int shadowMapSize = 2048;       // square shadow map edge, texels
    float shadowExtent = 0.0f;      // ortho half-extent, metres; 0 = auto-fit
                                    // the scene bounds (see RenderMath.hpp)
    float shadowBias = 0.0005f;     // depth bias in shadow-map depth units,
                                    // against shadow acne
    float shadowNormalBias = 0.02f; // metres to offset the sample point along
                                    // the surface normal, also against acne
    float shadowFilterRadius = 1.0f; // PCF filter radius, texels (0 = hard)
};

} // namespace nebula
