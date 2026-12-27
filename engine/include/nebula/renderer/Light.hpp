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
    bool castShadow = false;     // shadow mapping arrives in a later milestone
};

} // namespace nebula
