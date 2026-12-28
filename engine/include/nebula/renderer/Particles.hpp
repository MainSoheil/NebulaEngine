#pragma once

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <optional>
#include <string>

namespace nebula {

// GPU particle systems (M9). ParticleComponent is the authored data, in
// the same pattern as PhysicsComponent: it lives on an Entity, is edited
// in the inspector and serializes in scene files. The simulation state
// (one position/velocity pair per particle) lives only in a GPU storage
// buffer owned by the renderer; a compute shader integrates it each
// frame and a billboard draw reads it back. Nothing here knows Vulkan.
//
// Space conventions: direction, boxExtents and the attractor / repulsor /
// sphere offsets are in the emitter entity's local space and are rotated
// into world space by the entity's world matrix when the frame is built.
// gravity and planeHeight are world space (a floor is a floor whichever
// way the emitter points). With worldSpace=true (the default) a spawned
// particle keeps its world position when the emitter moves -- a moving
// emitter leaves a trail. With worldSpace=false particles are simulated
// in emitter-local space and the whole cloud follows the entity rigidly;
// gravity is then interpreted in that local frame too.
enum class EmitterShape { Point, Cone, Box };

// Additive glows (fire, sparks, magic): colour accumulates and black is
// invisible, so draw order does not matter. Alpha is ordinary
// transparency (smoke, dust): also unsorted (sorting 100k particles on
// the CPU would defeat the point), so overlapping alpha particles can
// show ordering artefacts. Both depth-test against opaque geometry and
// neither writes depth.
enum class ParticleBlendMode { Additive, Alpha };

struct ParticleComponent {
    // Capacity of the GPU buffer. The renderer clamps this to what the
    // device can actually allocate (storage-buffer range and workgroup
    // limits) and logs when it does.
    std::uint32_t maxParticles = 20000;
    // Spawns per second. The steady-state alive count is roughly
    // emissionRate * lifetime, capped by maxParticles; a rate of 0 means
    // "initial fill only": the system starts full and dead particles are
    // not respawned (a one-shot burst when looping is also false).
    float emissionRate = 6000.0f;
    float lifetime = 3.0f;       // seconds, mean
    float lifetimeJitter = 0.35f; // fraction: lifetime *= 1 +/- jitter*rand

    EmitterShape shape = EmitterShape::Point;
    float coneAngleDegrees = 22.0f; // Cone: half-angle around direction
    glm::vec3 boxExtents{0.4f, 0.1f, 0.4f}; // Box: half extents, local metres

    glm::vec3 direction{0.0f, 1.0f, 0.0f}; // local emission direction
    float speed = 6.0f;                    // m/s, mean spawn speed
    float speedJitter = 0.25f;             // fraction, like lifetimeJitter

    glm::vec3 gravity{0.0f, -9.81f, 0.0f}; // world m/s^2
    float drag = 0.08f; // 1/s: velocity *= exp(-drag * dt) each step

    // Point forces with Plummer softening, acceleration =
    // strength * d / (|d|^2 + 0.25)^(3/2) where d points from the
    // particle to the centre. The softening keeps the force finite at
    // the centre. attractorStrength > 0 pulls in, < 0 pushes away (a
    // repulsor); repulsorStrength is the same field with the sign
    // convention flipped (> 0 pushes away), so a scene can author one
    // of each without sign gymnastics. Offsets are emitter-local.
    glm::vec3 attractorOffset{0.0f, 3.0f, 0.0f};
    float attractorStrength = 0.0f;
    glm::vec3 repulsorOffset{0.0f, 0.0f, 0.0f};
    float repulsorStrength = 0.0f;

    // Collision: an infinite world-space floor plane y = planeHeight
    // and one sphere (centre = emitter-local sphereOffset, radius 0 =
    // disabled). Particles bounce with restitution and lose tangential
    // speed to bounceFriction. There is no particle-particle collision
    // and no collision with scene meshes -- that is the honest scope of
    // a stateless-per-particle compute pass.
    bool collidePlane = true;
    float planeHeight = 0.0f;
    glm::vec3 sphereOffset{0.0f, 1.0f, 0.0f};
    float sphereRadius = 0.0f;
    float restitution = 0.45f;   // 0 = stick, 1 = perfect bounce
    float bounceFriction = 0.25f; // fraction of tangential speed lost

    // Billboard diameter in metres at birth and death (lerped), and the
    // colour over life (linear RGBA, lerped; RGB may exceed 1 for HDR
    // glow that the tone mapper rolls off). Alpha is multiplied by a
    // soft round sprite falloff and a fade in/out at the life ends.
    float startSize = 0.06f;
    float endSize = 0.02f;
    glm::vec4 startColor{1.0f, 0.75f, 0.35f, 1.0f};
    glm::vec4 endColor{0.9f, 0.25f, 0.08f, 0.0f};

    ParticleBlendMode blendMode = ParticleBlendMode::Additive;
    bool looping = true;    // respawn dead particles (rate permitting)
    bool worldSpace = true; // see the space conventions above
    std::uint32_t seed = 1; // changing the seed resets the GPU system
    // Frustum-culling radius around the emitter, metres. 0 = estimate
    // from speed * lifetime (see autoCullingRadius). Particles that
    // travel further than the estimate (strong attractor, long bounces)
    // can pop out when the emitter leaves the frustum; author a radius
    // for those.
    float cullingRadius = 0.0f;

    // First authoring problem found, or nullopt when the component is
    // usable as-is. The renderer never trusts authored values blindly:
    // it simulates sanitized(), so a bad scene file degrades instead of
    // dispatching nonsense to the GPU.
    [[nodiscard]] std::optional<std::string> validationError() const;
    // A copy with every field clamped to a range the compute shader can
    // handle (finite, positive lifetimes, normalised direction, ...).
    [[nodiscard]] ParticleComponent sanitized() const;
    // Steady-state alive estimate: min(maxParticles, rate * lifetime),
    // or maxParticles for the rate-0 initial-fill case.
    [[nodiscard]] float estimatedAlive() const;
    [[nodiscard]] float autoCullingRadius() const;
};

// Workgroups needed to cover count particles at localSize invocations
// each. The renderer picks localSize from the queried device limits;
// this helper is the shared arithmetic (and is unit-tested).
[[nodiscard]] std::uint32_t particleWorkgroupCount(std::uint32_t count,
                                                   std::uint32_t localSize);

} // namespace nebula
