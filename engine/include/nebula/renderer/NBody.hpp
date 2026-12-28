#pragma once

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nebula {

// GPU N-body gravity (M9 stretch): every body attracts every other
// body, computed in a compute shader with shared-memory tiling -- the
// classic all-pairs kernel. This is deliberately separate from the
// physics module: PhysicsWorld is double-precision and verified
// against energy oracles (ADR 0008), while this is float32 GPU work
// for visual scale (tens of thousands of bodies). Energy will drift
// more than the CPU integrator; the trade is documented in ADR 0010
// and the component is for demos/visualisation, not measurement.
//
// Bodies orbit a fixed central mass (a uniform, not a body) plus
// their mutual gravity. Initial conditions are a rotating disc
// generated deterministically on the CPU (generateNBodyInitialState),
// uploaded once; after that the state ping-pongs between two GPU
// buffers and never returns to the CPU.
struct NBodyComponent {
    std::uint32_t bodyCount = 16384;
    float gravitationalConstant = 1.0f;
    // Plummer softening length (metres): force uses
    // d / (|d|^2 + softening^2)^(3/2), disclosed like the physics
    // module's softeningSquared. Prevents singular slingshots when
    // two bodies pass through each other.
    float softening = 0.08f;
    float discRadius = 7.0f;    // initial disc radius, metres
    float discThickness = 0.18f; // initial disc half-thickness
    float centralMass = 260.0f; // fixed mass at the entity origin
    float bodyMass = 0.004f;    // per-body mass (mutual gravity)
    float timeScale = 1.0f;     // simulation seconds per real second
    int substeps = 2;           // integrator steps per frame
    float particleSize = 0.055f; // billboard diameter, metres
    // Colour by initial radius: innerColor at the centre, outerColor
    // at the disc edge (stored in the state buffer's age channel, so
    // the particle billboard shader colours it with no extra code).
    glm::vec4 innerColor{1.6f, 1.15f, 0.65f, 0.75f};
    glm::vec4 outerColor{0.35f, 0.50f, 1.35f, 0.75f};
    std::uint32_t seed = 5; // changing the seed resets the system

    [[nodiscard]] std::optional<std::string> validationError() const;
    [[nodiscard]] NBodyComponent sanitized() const;
};

// One body, exactly as the compute shader reads it (32 bytes, same
// layout as a particle so the billboard renderer is shared):
// positionRadiusNorm.w is the initial radius fraction for colouring,
// velocityMass.w is the body mass.
struct NBodyState {
    glm::vec4 positionRadiusNorm{0.0f};
    glm::vec4 velocityMass{0.0f};
};
static_assert(sizeof(NBodyState) == 32);

// Deterministic disc initial conditions: radius biased toward the
// centre, tangential velocity for a circular orbit around the central
// mass (plus jitter, so the disc is not a rigid ring), small vertical
// scatter. Same component -> same state, bit for bit.
[[nodiscard]] std::vector<NBodyState> generateNBodyInitialState(
    const NBodyComponent& component);

} // namespace nebula
