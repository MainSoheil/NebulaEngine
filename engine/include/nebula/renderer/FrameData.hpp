#pragma once

#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Instancing.hpp"
#include "nebula/renderer/Light.hpp"
#include "nebula/renderer/NBody.hpp"
#include "nebula/renderer/Particles.hpp"
#include "nebula/renderer/Material.hpp"
#include "nebula/renderer/Mesh.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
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

// One GPU particle system to simulate and draw (M9). id is the stable
// identity the renderer keys its GPU buffer on (the entity id when the
// scene builds the frame): the same id across frames is the same system
// continuing, a new id starts fresh, and changing config.seed resets.
// emitterWorld is the emitter entity's world matrix; bounds are the
// frustum-culling sphere (centre in world space).
struct ParticleDrawItem {
    std::uint64_t id = 0;
    ParticleComponent config;
    glm::mat4 emitterWorld{1.0f};
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 10.0f;
    bool selected = false;
};

// One instanced draw (M9): a mesh, a material and every instance's
// transform + tint. The renderer uploads the instance list through its
// streaming ring buffer and issues exactly one draw call. Culling is
// per-item against the bounds sphere (see InstancingComponent).
struct InstancedDrawItem {
    MeshPtr mesh;
    Material material;
    std::vector<InstanceData> instances;
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 10.0f;
    bool castShadow = true;
    bool selected = false;
};

// One GPU N-body system (M9 stretch). Same identity rule as
// ParticleDrawItem: id keys the renderer's ping-pong state buffers,
// changing config.seed or bodyCount resets. Simulation is in
// entity-local space around the origin; emitterWorld places it.
struct NBodyDrawItem {
    std::uint64_t id = 0;
    NBodyComponent config;
    glm::mat4 emitterWorld{1.0f};
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 10.0f;
    bool selected = false;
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
    std::vector<InstancedDrawItem> instancedItems;
    std::vector<ParticleDrawItem> particleSystems;
    std::vector<NBodyDrawItem> nbodySystems;
    std::vector<Light> lights; // renderer uses at most kMaxLights
    bool wireframe = false;    // debug view: draw triangles as lines
    // Simulation clock for GPU particles: seconds since the previous
    // frame (0 = paused; the compute dispatch is skipped) and total
    // elapsed seconds. Front-ends own the clock; the renderer clamps
    // deltaTime so a hitch cannot teleport particles.
    float deltaTime = 0.0f;
    float time = 0.0f;

    static constexpr std::size_t kMaxLights = 8;

    void clear() {
        items.clear();
        instancedItems.clear();
        particleSystems.clear();
        nbodySystems.clear();
        lights.clear();
    }
};

} // namespace nebula
