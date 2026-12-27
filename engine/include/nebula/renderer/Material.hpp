#pragma once

#include "nebula/renderer/Texture.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <string>

namespace nebula {

// How a surface responds to light: a small PBR model (the same family as
// glTF). Scalar/colour fields are multipliers; each optional map modulates
// its field per-texel, so an untextured material behaves exactly as before
// and a textured one is the same material with detail. A null map means the
// renderer binds a neutral fallback texture (white, flat normal, black
// emissive), so shaders never branch on "has texture".
//
// Colour spaces: baseColorMap and emissiveMap should be sRGB textures;
// normal/roughness/metallic/ao maps must be linear (see Texture.hpp).
// Roughness/metallic/AO read the texture's R channel (glTF packs them into
// G/B/R of one image; Nebula keeps separate maps for clarity).
struct Material {
    std::string name = "Material";
    glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f}; // linear RGBA; a < 1 = transparent
    float roughness = 0.6f;                    // 0 = mirror, 1 = fully diffuse
    float metallic = 0.0f;                     // 0 = dielectric, 1 = metal
    glm::vec3 emissive{0.0f};
    float emissiveIntensity = 1.0f;
    bool unlit = false; // editor helpers and debug drawing

    TexturePtr baseColorMap; // sRGB; multiplies albedo (alpha included)
    TexturePtr normalMap;    // linear tangent-space normal, +Y up
    TexturePtr roughnessMap; // linear; R multiplies roughness
    TexturePtr metallicMap;  // linear; R multiplies metallic
    TexturePtr aoMap;        // linear; R occludes ambient light
    TexturePtr emissiveMap;  // sRGB; multiplies emissive * intensity

    glm::vec2 uvScale{1.0f, 1.0f}; // tiling applied to every map
    float normalScale = 1.0f;       // strength of the normal map
    float aoStrength = 1.0f;        // 0 = ignore AO map, 1 = full effect

    [[nodiscard]] bool hasAnyMap() const {
        return baseColorMap || normalMap || roughnessMap || metallicMap || aoMap || emissiveMap;
    }
    // Transparency comes from the scalar alpha or the base-colour map's
    // alpha; the renderer uses this to pick the transparent pipeline.
    [[nodiscard]] bool isTransparent() const {
        return albedo.a < 0.999f || (baseColorMap && baseColorAlpha);
    }
    // Set by whoever assigns a base-colour map with meaningful alpha (the
    // serializer and demo do; a plain opaque photo should stay opaque even
    // though its alpha channel exists). Kept explicit rather than scanning
    // pixels every frame.
    bool baseColorAlpha = false;
};

} // namespace nebula
