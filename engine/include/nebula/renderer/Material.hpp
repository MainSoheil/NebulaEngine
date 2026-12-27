#pragma once

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <string>

namespace nebula {

// How a surface responds to light. This is the CPU half of a small PBR model:
// albedo is the base colour, roughness/metallic shape the specular highlight,
// emissive adds light of its own. Texture maps join in a later milestone; the
// fields are named after the maps they will become.
struct Material {
    std::string name = "Material";
    glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f}; // linear RGBA; a < 1 = transparent
    float roughness = 0.6f;                    // 0 = mirror, 1 = fully diffuse
    float metallic = 0.0f;                     // 0 = dielectric, 1 = metal
    glm::vec3 emissive{0.0f};
    float emissiveIntensity = 1.0f;
    bool unlit = false; // editor helpers and debug drawing
};

} // namespace nebula
