#pragma once

#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Light.hpp"
#include "nebula/renderer/Material.hpp"
#include "nebula/renderer/Mesh.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <vector>

namespace nebula {

// One thing to draw: geometry + where it is + how it looks. The scene produces
// these; the renderer consumes them. Neither side knows about the other.
struct DrawItem {
    MeshPtr mesh;
    glm::mat4 model{1.0f};
    Material material;
    bool selected = false; // editor highlight
};

// Everything the renderer needs to draw one frame, with no Vulkan types.
struct FrameData {
    glm::vec4 clearColor{0.01f, 0.01f, 0.02f, 1.0f}; // linear RGB
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::vec3 cameraPosition{0.0f};
    glm::vec3 ambientLight{0.12f};
    glm::vec3 fogColor{0.01f, 0.01f, 0.02f};
    float fogDensity = 0.0f;
    // Sky/ambient environment and final image formation (M5). clearColor,
    // ambientLight and fog above stay for compatibility: clearColor is the
    // background when the sky is disabled, ambientLight is a flat ambient
    // term on top of the sky-derived one.
    EnvironmentSettings environment;
    PostSettings post;
    std::vector<DrawItem> items;
    std::vector<Light> lights; // renderer uses at most kMaxLights
    bool wireframe = false;    // debug view: draw triangles as lines

    static constexpr std::size_t kMaxLights = 8;

    void clear() {
        items.clear();
        lights.clear();
    }
};

} // namespace nebula
