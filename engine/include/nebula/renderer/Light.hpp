#pragma once

#include <glm/vec3.hpp>

namespace nebula {

enum class LightType { Directional, Point, Spot };

// Shadow-map slot caps (M10, ADR 0011). At most this many lights of each
// type cast shadows in one frame: the first castShadow lights of each
// type in scene (FrameData) order win the slots, later ones are lit but
// unshadowed and the renderer warns once. Order-based selection is
// deterministic and never pops when intensities animate; reorder the
// lights (or disable a caster) to change who gets a slot. A point slot
// is a six-face cube map, so its cap is the smaller one.
inline constexpr int kMaxDirectionalShadowLights = 1;
inline constexpr int kMaxSpotShadowLights = 4;
inline constexpr int kMaxPointShadowLights = 2;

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
    // Shadow-map settings (directional M5, spot + point cube M10; see
    // the slot caps above). The fields below are ignored while
    // castShadow is false, but they serialize either way so tuned values
    // survive toggling shadows off and saving. Spot/point shadow
    // cameras derive from position/direction/range/cone (RenderMath),
    // so shadowExtent applies to directional lights only.
    int shadowMapSize = 2048;       // square shadow map edge, texels
                                    // (per cube face for point lights)
    float shadowExtent = 0.0f;      // directional only: ortho half-extent,
                                    // metres; 0 = auto-fit the scene bounds
                                    // (see RenderMath.hpp)
    float shadowBias = 0.0005f;     // depth bias in shadow-map depth units,
                                    // against shadow acne
    float shadowNormalBias = 0.02f; // metres to offset the sample point along
                                    // the surface normal, also against acne
    float shadowFilterRadius = 1.0f; // PCF filter radius, texels (0 = hard)
};

} // namespace nebula
