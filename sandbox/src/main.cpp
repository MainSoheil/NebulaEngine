// Nebula sandbox: a demo scene plus the keyboard/mouse editor front-end.
// The editor logic itself lives in nebula/editor/Editor.hpp and is shared with
// the future ImGui panels; this file only translates input into editor calls.

#include "nebula/assets/ModelImporter.hpp"
#include "nebula/core/Application.hpp"
#include "nebula/core/Experiment.hpp"
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/physics/PhysicsScene.hpp"
#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Texture.hpp"
#include "nebula/renderer/Validation.hpp"
#include "nebula/scene/Scene.hpp"
#include "nebula/scene/SceneSerializer.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>

namespace {

using namespace nebula;

Scene makeDemoScene() {
    Scene scene;
    scene.name = "Nebula Demo";
    scene.camera.transform.position = {0.0f, 2.7f, 7.6f};
    scene.camera.lookAt({0.0f, 0.8f, 0.0f});
    // M5 demo: analytic sky + HDR tone mapping. Fog colour sits near the
    // sky horizon so the ground plane melts into the sky instead of ending
    // at a visible edge; density is gentle enough to keep shadows readable.
    scene.environment.skyEnabled = true;
    scene.environment.zenithColor = {0.02f, 0.07f, 0.30f};
    scene.environment.horizonColor = {0.36f, 0.50f, 0.72f};
    scene.environment.groundColor = {0.14f, 0.12f, 0.10f};
    scene.environment.skyIntensity = 1.0f;
    scene.environment.ambientIntensity = 0.42f;
    scene.post.toneMapping = ToneMapping::ACES;
    scene.post.exposure = 1.0f;
    scene.fogColor = {0.36f, 0.47f, 0.66f};
    scene.fogDensity = 0.007f;
    scene.ambientLight = {0.03f, 0.035f, 0.045f}; // flat term under the sky ambient

    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    ground.transform.scale = {90.0f, 1.0f, 90.0f};
    ground.material.albedo = {0.9f, 0.92f, 0.98f, 1.0f};
    ground.material.roughness = 0.95f;
    // M3 demo: procedural maps (no binary assets in the repo). The ground
    // tiles a checker + noise roughness + bump normals; uvScale repeats it.
    ground.material.baseColorMap = makeCheckerTexture(
        "Ground Checker", 256, 2, {0.34f, 0.37f, 0.44f, 1.0f}, {0.50f, 0.52f, 0.58f, 1.0f},
        TextureColorSpace::Srgb);
    ground.material.roughnessMap =
        makeNoiseTexture("Ground Roughness", 256, 7, 0.55f, 1.0f, TextureColorSpace::Linear);
    // Bump frequency x uvScale = 240 normal periods across the plane;
    // at grazing angles that aliases into diagonal striping (M10 A/B:
    // present with --no-shadows, barely changed by MSAA -- it is
    // texture-space normal aliasing, not shadow acne or edge aliasing,
    // and 8x anisotropy is already on). Keep strength/scale modest so
    // the pattern reads as surface variation, not stripes. A real fix
    // is normal-map filtering (Toksvig / LEAN), deferred.
    ground.material.normalMap = makeBumpNormalTexture("Ground Bumps", 256, 8.0f, 0.35f);
    ground.material.uvScale = {30.0f, 30.0f};
    ground.material.normalScale = 0.18f;

    Entity& grid = scene.createPrimitive("Grid", {0.0f, 0.01f, 0.0f});
    grid.material.unlit = true;
    grid.editorOnly = true;

    Entity& cube = scene.createPrimitive("Cube", {-2.4f, 0.5f, 0.0f});
    cube.name = "Textured Cube";
    cube.material.albedo = {1.0f, 1.0f, 1.0f, 1.0f};
    cube.material.roughness = 0.9f;
    cube.material.baseColorMap = makeCheckerTexture(
        "Cube Checker", 256, 4, {0.85f, 0.30f, 0.20f, 1.0f}, {0.95f, 0.85f, 0.70f, 1.0f},
        TextureColorSpace::Srgb);
    cube.material.normalMap = makeBumpNormalTexture("Cube Bumps", 256, 4.0f, 1.2f);
    cube.material.roughnessMap =
        makeCheckerTexture("Cube Roughness", 256, 4, {0.25f, 0.25f, 0.25f, 1.0f},
                           {0.95f, 0.95f, 0.95f, 1.0f}, TextureColorSpace::Linear);
    cube.material.aoMap =
        makeRadialTexture("Cube AO", 256, {1.0f, 1.0f, 1.0f, 1.0f}, {0.35f, 0.35f, 0.35f, 1.0f},
                          TextureColorSpace::Linear);

    Entity& sphere = scene.createPrimitive("Sphere", {-0.8f, 0.5f, 0.0f});
    sphere.name = "Metal Sphere";
    sphere.material.albedo = {0.85f, 0.87f, 0.90f, 1.0f};
    sphere.material.metallic = 1.0f;
    sphere.material.roughness = 0.55f;
    // Noise maps break up the perfect mirror: roughness and metallic vary
    // across the surface like brushed, tarnished metal.
    sphere.material.roughnessMap =
        makeNoiseTexture("Sphere Roughness", 256, 42, 0.08f, 0.65f, TextureColorSpace::Linear);
    sphere.material.metallicMap =
        makeNoiseTexture("Sphere Metallic", 256, 99, 0.55f, 1.0f, TextureColorSpace::Linear);
    sphere.material.uvScale = {3.0f, 2.0f};

    Entity& cylinder = scene.createPrimitive("Cylinder", {0.8f, 0.5f, 0.0f});
    cylinder.material.albedo = {0.16f, 0.45f, 0.75f, 1.0f};
    cylinder.material.roughness = 0.35f;

    Entity& cone = scene.createPrimitive("Cone", {2.4f, 0.5f, 0.0f});
    cone.material.albedo = {0.20f, 0.65f, 0.35f, 1.0f};

    // Tall pillar: throws a long, unmistakable shadow across the ground.
    Entity& pillar = scene.createPrimitive("Cylinder", {-3.6f, 1.1f, -1.8f});
    pillar.name = "Shadow Pillar";
    pillar.transform.scale = {0.7f, 2.2f, 0.7f};
    pillar.material.albedo = {0.75f, 0.55f, 0.35f, 1.0f};
    pillar.material.roughness = 0.7f;

    Entity& glass = scene.createPrimitive("Cube", {0.0f, 0.5f, 2.2f});
    glass.name = "Glass Cube";
    glass.material.albedo = {0.35f, 0.65f, 0.95f, 0.35f};
    glass.material.roughness = 0.08f;

    Entity& glow = scene.createPrimitive("Cube", {-2.4f, 0.35f, 2.2f});
    glow.name = "Emissive Cube";
    glow.transform.scale = {0.7f, 0.7f, 0.7f};
    glow.material.albedo = {0.05f, 0.05f, 0.05f, 1.0f};
    glow.material.emissive = {1.0f, 0.45f, 0.10f};
    glow.material.emissiveIntensity = 2.5f;
    glow.material.emissiveMap = makeRadialTexture(
        "Glow Core", 256, {1.0f, 0.9f, 0.6f, 1.0f}, {0.05f, 0.01f, 0.0f, 1.0f},
        TextureColorSpace::Srgb);

    // Parent-child demo: the small sphere orbits because its parent rotates.
    Entity& pivot = scene.create("Orbit Pivot");
    pivot.transform.position = {2.4f, 1.6f, 2.2f};
    Entity& orbiter = scene.createPrimitive("Sphere", {1.1f, 0.0f, 0.0f});
    orbiter.name = "Orbiter";
    orbiter.transform.scale = {0.45f, 0.45f, 0.45f};
    orbiter.material.albedo = {0.95f, 0.75f, 0.20f, 1.0f};
    orbiter.material.metallic = 0.9f;
    orbiter.material.roughness = 0.25f;
    (void)scene.setParent(orbiter.id, pivot.id);

    Light sun;
    sun.type = LightType::Directional;
    sun.color = {1.0f, 0.95f, 0.85f};
    sun.intensity = 3.2f; // HDR: ACES rolls the highlights off
    // Light travels toward +x/+z (toward the camera's right), so shadows
    // fall in front of the objects where the demo camera can see them.
    sun.direction = glm::normalize(glm::vec3{0.45f, -1.0f, 0.30f});
    // M5: the sun casts the demo's shadows. shadowExtent frames the demo
    // area (auto-fit would include the whole 90 m ground plane and waste
    // texels); the PCF radius softens edges over ~3 texels.
    sun.castShadow = true;
    sun.shadowMapSize = 2048;
    sun.shadowExtent = 10.0f;
    sun.shadowBias = 0.0005f;
    sun.shadowNormalBias = 0.03f;
    sun.shadowFilterRadius = 1.5f;
    scene.createLight("Sun", sun, {0.0f, 8.0f, 0.0f});

    Light lamp;
    lamp.type = LightType::Point;
    lamp.color = {1.0f, 0.55f, 0.25f};
    lamp.intensity = 18.0f;
    lamp.range = 14.0f;
    scene.createLight("Orbiting Lamp", lamp, {3.5f, 2.2f, 0.0f});

    Light spot;
    spot.type = LightType::Spot;
    spot.color = {0.55f, 0.75f, 1.0f};
    spot.intensity = 60.0f;
    spot.range = 25.0f;
    spot.direction = glm::normalize(glm::vec3{0.15f, -1.0f, 0.25f});
    scene.createLight("Spot", spot, {-3.0f, 6.0f, -2.0f});
    return scene;
}


// --- M7 physics demo scenes -------------------------------------------------
// Each is an ordinary authored Scene with physics components; press Tab
// (or pass --play) and the runtime snapshot simulates. Authored transforms
// are the initial conditions, initialVelocity is in the component.

Scene makePhysicsBase(const std::string& name, bool ground) {
    Scene scene;
    scene.name = name;
    scene.camera.transform.position = {0.0f, 3.2f, 9.5f};
    scene.camera.lookAt({0.0f, 1.2f, 0.0f});
    scene.environment.skyEnabled = true;
    scene.environment.zenithColor = {0.02f, 0.07f, 0.30f};
    scene.environment.horizonColor = {0.36f, 0.50f, 0.72f};
    scene.environment.groundColor = {0.14f, 0.12f, 0.10f};
    scene.environment.ambientIntensity = 0.42f;
    scene.post.toneMapping = ToneMapping::ACES;
    scene.fogColor = {0.36f, 0.47f, 0.66f};
    scene.fogDensity = ground ? 0.007f : 0.0f;
    scene.ambientLight = {0.03f, 0.035f, 0.045f};
    if (ground) {
        Entity& floor = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
        floor.name = "Ground";
        floor.transform.scale = {60.0f, 1.0f, 60.0f};
        floor.material.albedo = {0.45f, 0.48f, 0.55f, 1.0f};
        floor.material.roughness = 0.95f;
        floor.material.baseColorMap = makeCheckerTexture(
            "Ground Checker", 256, 2, {0.34f, 0.37f, 0.44f, 1.0f},
            {0.50f, 0.52f, 0.58f, 1.0f}, TextureColorSpace::Srgb);
        floor.material.uvScale = {20.0f, 20.0f};
        physics::PhysicsComponent plane;
        plane.type = physics::BodyType::Static;
        plane.shape = physics::ShapeType::Plane;
        plane.friction = 0.8;
        plane.restitution = 0.2;
        floor.physics = plane;
        Entity& grid = scene.createPrimitive("Grid", {0.0f, 0.01f, 0.0f});
        grid.material.unlit = true;
        grid.editorOnly = true;
    }
    Light sun;
    sun.type = LightType::Directional;
    sun.color = {1.0f, 0.95f, 0.85f};
    sun.intensity = 3.2f;
    sun.direction = glm::normalize(glm::vec3{0.45f, -1.0f, 0.30f});
    sun.castShadow = true;
    sun.shadowMapSize = 2048;
    sun.shadowExtent = 10.0f;
    sun.shadowBias = 0.0005f;
    sun.shadowNormalBias = 0.03f;
    sun.shadowFilterRadius = 1.5f;
    scene.createLight("Sun", sun, {0.0f, 8.0f, 0.0f});
    return scene;
}

Entity& addBody(Scene& scene, const std::string& primitive, const std::string& name,
                glm::vec3 position, float scale, glm::vec3 albedo,
                physics::PhysicsComponent component) {
    Entity& entity = scene.createPrimitive(primitive, position);
    entity.name = name;
    entity.transform.scale = glm::vec3{scale};
    entity.material.albedo = {albedo, 1.0f};
    entity.material.roughness = 0.45f;
    entity.physics = component;
    return entity;
}

// Central mass + three orbiters (circular, circular, eccentric). Pure
// N-body: uniform gravity off, G = 1, softening disclosed in settings.
Scene makeOrbitDemo() {
    Scene scene = makePhysicsBase("Physics: Orbits", false);
    scene.camera.transform.position = {0.0f, 7.5f, 10.5f};
    scene.camera.lookAt({0.0f, 0.0f, 0.0f});
    scene.physics.gravity = {0.0, 0.0, 0.0};
    scene.physics.nBodyGravity = true;
    scene.physics.gravitationalConstant = 1.0;
    scene.physics.softeningSquared = 0.0004;
    physics::PhysicsComponent star;
    star.mass = 20.0;
    star.radius = 0.6;
    star.collide = false;
    star.allowSleep = false;
    Entity& sun = addBody(scene, "Sphere", "Star", {0.0f, 0.0f, 0.0f}, 1.2f,
                          {0.98f, 0.75f, 0.25f}, star);
    sun.material.emissive = {1.0f, 0.65f, 0.20f};
    sun.material.emissiveIntensity = 2.0f;
    const struct {
        const char* name;
        float radius;
        float speedScale;
        float size;
        glm::vec3 colour;
    } planets[] = {
        {"Inner Planet", 3.0f, 1.0f, 0.45f, {0.30f, 0.60f, 0.95f}},
        {"Outer Planet", 5.2f, 1.0f, 0.65f, {0.35f, 0.80f, 0.45f}},
        {"Eccentric Comet", 4.2f, 0.72f, 0.35f, {0.90f, 0.45f, 0.30f}},
    };
    for (const auto& planet : planets) {
        physics::PhysicsComponent body;
        body.mass = 0.01;
        body.radius = planet.size * 0.5;
        body.collide = false;
        body.allowSleep = false;
        const double speed = std::sqrt(20.0 / planet.radius) * planet.speedScale;
        body.initialVelocity = {0.0, 0.0, -speed};
        addBody(scene, "Sphere", planet.name, {planet.radius, 0.0f, 0.0f}, planet.size,
                planet.colour, body);
    }
    return scene;
}

// The Chenciner-Montgomery figure-eight: three equal masses chasing each
// other along one curve. Scaled x2.5 in space, masses x5, velocities by
// sqrt(m/L) so the same solution holds (see tutorial part 17).
Scene makeFigureEightDemo() {
    Scene scene = makePhysicsBase("Physics: Figure-Eight", false);
    scene.camera.transform.position = {0.0f, 8.5f, 7.5f};
    scene.camera.lookAt({0.0f, 0.0f, 0.0f});
    scene.physics.gravity = {0.0, 0.0, 0.0};
    scene.physics.nBodyGravity = true;
    scene.physics.softeningSquared = 0.0004;
    const double lengthScale = 2.5;
    const double mass = 5.0;
    const double velocityScale = std::sqrt(mass / lengthScale);
    const physics::Vec3 p{0.97000436, -0.24308753, 0.0};
    const physics::Vec3 v3{-0.93240737, -0.86473146, 0.0};
    const glm::vec3 colours[] = {{0.95f, 0.45f, 0.30f}, {0.30f, 0.65f, 0.95f},
                                 {0.40f, 0.85f, 0.45f}};
    const physics::Vec3 positions[] = {p * lengthScale, -p * lengthScale, {0.0, 0.0, 0.0}};
    const physics::Vec3 velocities[] = {-v3 * 0.5 * velocityScale,
                                        -v3 * 0.5 * velocityScale, v3 * velocityScale};
    for (int i = 0; i < 3; ++i) {
        physics::PhysicsComponent body;
        body.mass = mass;
        body.radius = 0.3;
        body.collide = false;
        body.allowSleep = false;
        // The classic solution is planar (x, y); Nebula's ground plane is
        // XZ, so map physics y onto scene z for position and velocity.
        body.initialVelocity = {velocities[i].x, 0.0, velocities[i].y};
        Entity& entity = addBody(
            scene, "Sphere", "Body " + std::to_string(i + 1),
            {static_cast<float>(positions[i].x), 0.0f,
             static_cast<float>(positions[i].y)},
            0.6f, colours[i], body);
        entity.material.emissive = colours[i];
        entity.material.emissiveIntensity = 0.6f;
    }
    return scene;
}

// 48 spheres launched upward in a deterministic cone; they bounce, roll
// and settle (sleeping). Uniform gravity + sphere/plane/sphere contacts.
Scene makeFountainDemo() {
    Scene scene = makePhysicsBase("Physics: Fountain", true);
    std::uint32_t state = 12345; // deterministic LCG, same fountain every run
    const auto nextRandom = [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<double>((state >> 8) & 0xFFFFFF) / 16777216.0;
    };
    for (int i = 0; i < 48; ++i) {
        physics::PhysicsComponent body;
        body.mass = 0.2;
        body.radius = 0.14;
        body.restitution = 0.55;
        body.friction = 0.5;
        const double angle = nextRandom() * 6.283185307;
        const double spread = 0.4 + nextRandom() * 1.1;
        body.initialVelocity = {std::cos(angle) * spread, 6.5 + nextRandom() * 2.5,
                                std::sin(angle) * spread};
        const float hue = static_cast<float>(i) / 48.0f;
        addBody(scene, "Sphere", "Drop " + std::to_string(i + 1),
                {static_cast<float>(std::cos(angle) * 0.3), 0.4f,
                 static_cast<float>(std::sin(angle) * 0.3)},
                0.28f, {0.35f + 0.6f * hue, 0.55f, 0.95f - 0.5f * hue}, body);
    }
    return scene;
}

// Box stack + dropped spheres + one tumbling box: rigid-body rotation,
// friction and resting contacts.
Scene makePileDemo() {
    Scene scene = makePhysicsBase("Physics: Rigid-Body Pile", true);
    const glm::vec3 colours[] = {{0.85f, 0.40f, 0.25f}, {0.30f, 0.60f, 0.90f},
                                 {0.40f, 0.80f, 0.45f}, {0.95f, 0.75f, 0.30f}};
    int index = 0;
    for (int layer = 0; layer < 3; ++layer) {
        for (int i = 0; i < 3 - layer; ++i) {
            physics::PhysicsComponent box;
            box.shape = physics::ShapeType::Box;
            box.halfExtents = {0.45, 0.45, 0.45};
            box.mass = 1.0;
            box.restitution = 0.05;
            box.friction = 0.8;
            ++index;
            Entity& entity = addBody(
                scene, "Cube", "Crate " + std::to_string(index),
                {-0.95f + static_cast<float>(i) * 0.95f +
                     static_cast<float>(layer) * 0.47f,
                 0.46f + static_cast<float>(layer) * 0.92f, 0.0f},
                0.9f, colours[index % 4], box);
            entity.transform.setEulerDegrees(
                {0.0f, static_cast<float>((index * 7) % 13) - 6.0f, 0.0f});
        }
    }
    for (int i = 0; i < 5; ++i) {
        physics::PhysicsComponent ball;
        ball.mass = 0.5;
        ball.radius = 0.32;
        ball.restitution = 0.45;
        ball.friction = 0.6;
        addBody(scene, "Sphere", "Ball " + std::to_string(i + 1),
                {-1.6f + static_cast<float>(i) * 0.8f, 4.2f + static_cast<float>(i % 2),
                 0.6f},
                0.64f, colours[(i + 1) % 4], ball);
    }
    physics::PhysicsComponent tumbler;
    tumbler.shape = physics::ShapeType::Box;
    tumbler.halfExtents = {0.4, 0.4, 0.4};
    tumbler.mass = 0.8;
    tumbler.restitution = 0.25;
    tumbler.friction = 0.7;
    tumbler.initialAngularVelocity = {2.2, 0.7, 1.1};
    Entity& entity = addBody(scene, "Cube", "Tumbler", {2.6f, 3.4f, 0.4f}, 0.8f,
                             {0.75f, 0.35f, 0.85f}, tumbler);
    entity.transform.setEulerDegrees({25.0f, 10.0f, 40.0f});
    return scene;
}

// --- M8 simulation-depth demo scenes ----------------------------------------
// Same pattern as M7: ordinary authored scenes with joint/cloth/soft
// components; Play (Tab / --play) builds them in the runtime snapshot.

physics::PhysicsComponent dynamicSphere(double radius, double mass) {
    physics::PhysicsComponent component;
    component.radius = radius;
    component.mass = mass;
    component.restitution = 0.1;
    component.friction = 0.6;
    component.allowSleep = false;
    return component;
}

// A ball-socket pendulum chain (8 links + heavy bob) beside a distance-
// joint rope with slack limits. Watch the chain keep its length: joint
// constraint error is in the editor profiler.
Scene makeChainDemo() {
    Scene scene = makePhysicsBase("Physics: Chain & Rope", true);
    scene.camera.transform.position = {0.0f, 3.0f, 10.5f};
    scene.camera.lookAt({0.0f, 2.2f, 0.0f});
    // Anchor beam.
    physics::PhysicsComponent beam;
    beam.type = physics::BodyType::Static;
    beam.shape = physics::ShapeType::Box;
    beam.halfExtents = {0.5, 0.5, 0.5}; // x entity scale 6.4/0.24/0.24
    Entity& beamEntity = addBody(scene, "Cube", "Anchor Beam", {0.0f, 4.7f, 0.0f},
                                 1.0f, {0.35f, 0.32f, 0.30f}, beam);
    beamEntity.transform.scale = {6.4f, 0.24f, 0.24f};

    const physics::Vec3 dir{0.574, -0.819, 0.0}; // 35 degrees from vertical
    const double spacing = 0.55;
    const physics::Vec3 anchor{-2.2, 4.55, 0.0};
    std::vector<Entity*> links;
    for (int i = 0; i < 8; ++i) {
        const physics::Vec3 centre = anchor + dir * (spacing * (i + 0.5));
        const bool bob = i == 7;
        Entity& link = addBody(
            scene, "Sphere", bob ? "Bob" : "Link " + std::to_string(i + 1),
            {static_cast<float>(centre.x), static_cast<float>(centre.y), 0.0f},
            bob ? 0.62f : 0.34f,
            bob ? glm::vec3{0.90f, 0.35f, 0.25f} : glm::vec3{0.75f, 0.78f, 0.85f},
            dynamicSphere(bob ? 0.31 : 0.17, bob ? 4.0 : 0.5));
        links.push_back(&link);
    }
    for (int i = 0; i < 8; ++i) {
        physics::JointComponent joint;
        joint.type = physics::JointType::BallSocket;
        joint.anchor = -dir * (spacing * 0.5);
        if (i == 0) {
            joint.target = ""; // world frame anchor point
            joint.targetAnchor = anchor;
        } else {
            joint.target = links[i - 1]->name;
            joint.targetEntity = links[i - 1]->id;
            joint.targetAnchor = dir * (spacing * 0.5);
        }
        links[i]->joints.push_back(joint);
    }
    // Rope: distance joints with a max-length limit only, so it can go
    // slack and fold -- a rope, not a rod.
    const physics::Vec3 ropeAnchor{1.6, 4.55, 0.0};
    Entity* previous = nullptr;
    for (int i = 0; i < 7; ++i) {
        Entity& link = addBody(scene, "Sphere", "Rope " + std::to_string(i + 1),
                               {1.6f + 0.42f * static_cast<float>(i), 4.3f, 0.0f},
                               0.26f, {0.85f, 0.65f, 0.35f},
                               dynamicSphere(0.13, 0.3));
        physics::JointComponent joint;
        joint.type = physics::JointType::Distance;
        joint.enableLimits = true;
        joint.minLimit = 0.0;
        joint.maxLimit = 0.45;
        if (!previous) {
            joint.target = "";
            joint.targetAnchor = ropeAnchor;
        } else {
            joint.target = previous->name;
            joint.targetEntity = previous->id;
        }
        link.joints.push_back(joint);
        previous = &link;
    }
    return scene;
}

// A flag in wind (left column pinned) plus a sheet draped over a crate
// (a sphere drape is an unstable equilibrium and slides off -- measured;
// the flat crate top holds the sheet). Cloth coupling is one-way:
// particles collide with the crate/ground, bodies do not feel the cloth.
Scene makeClothDemo() {
    Scene scene = makePhysicsBase("Physics: Cloth", true);
    scene.camera.transform.position = {0.0f, 2.6f, 9.5f};
    scene.camera.lookAt({0.0f, 1.8f, 0.0f});
    physics::PhysicsComponent pole;
    pole.type = physics::BodyType::Static;
    pole.shape = physics::ShapeType::Capsule;
    pole.radius = 0.5;              // x entity scale 0.1 -> 0.05 m
    pole.capsuleHalfHeight = 0.5;   // x entity scale 3.9 -> 1.95 m
    Entity& poleEntity = addBody(scene, "Cylinder", "Flag Pole", {-2.6f, 1.95f, 0.0f},
                                 1.0f, {0.55f, 0.55f, 0.60f}, pole);
    poleEntity.transform.scale = {0.1f, 3.9f, 0.1f};

    Entity& flag = scene.create("Flag");
    flag.transform.position = {-2.52f, 3.55f, 0.0f};
    flag.material.albedo = {0.85f, 0.30f, 0.28f, 1.0f};
    flag.material.roughness = 0.85f;
    flag.material.doubleSided = true;
    physics::ClothComponent flagCloth;
    flagCloth.definition.columns = 21;
    flagCloth.definition.rows = 13;
    flagCloth.definition.spacing = 0.11;
    flagCloth.definition.windVelocity = {3.5, 0.3, 1.8};
    flagCloth.definition.windDrag = 1.2;
    for (int row = 0; row < flagCloth.definition.rows; ++row)
        flagCloth.definition.pinnedIndices.push_back(
            row * flagCloth.definition.columns); // left column on the pole
    flag.cloth = flagCloth;
    flag.mesh = physics::makeClothPreviewMesh(flagCloth);

    physics::PhysicsComponent crate;
    crate.type = physics::BodyType::Static;
    crate.shape = physics::ShapeType::Box;
    crate.halfExtents = {0.5, 0.5, 0.5}; // x entity scale 1.7/1.36/1.7
    crate.friction = 0.9;
    Entity& crateEntity = addBody(scene, "Cube", "Drape Crate", {1.9f, 0.68f, 0.0f},
                                  1.0f, {0.35f, 0.55f, 0.90f}, crate);
    crateEntity.transform.scale = {1.7f, 1.36f, 1.7f};
    Entity& drape = scene.create("Drape Cloth");
    drape.transform.position = {0.58f, 1.61f, -1.32f};
    drape.transform.setEulerDegrees({-90.0f, 0.0f, 0.0f}); // sheet lies in XZ
    drape.material.albedo = {0.95f, 0.80f, 0.35f, 1.0f};
    drape.material.roughness = 0.9f;
    drape.material.doubleSided = true;
    physics::ClothComponent drapeCloth;
    drapeCloth.definition.columns = 23;
    drapeCloth.definition.rows = 23;
    drapeCloth.definition.spacing = 0.12;
    drapeCloth.definition.friction = 0.6;
    drape.cloth = drapeCloth;
    drape.mesh = physics::makeClothPreviewMesh(drapeCloth);
    return scene;
}

// Jelly cubes dropped on the ground and on a crate: XPBD lattice + volume
// (pressure) constraint. Compliance is the stiffness knob.
Scene makeSoftDemo() {
    Scene scene = makePhysicsBase("Physics: Soft Bodies", true);
    scene.camera.transform.position = {0.0f, 2.4f, 7.5f};
    scene.camera.lookAt({0.0f, 1.0f, 0.0f});
    physics::PhysicsComponent crate;
    crate.type = physics::BodyType::Static;
    crate.shape = physics::ShapeType::Box;
    crate.halfExtents = {0.5, 0.5, 0.5}; // x entity scale 1.4/0.7/1.4
    crate.friction = 0.8;
    Entity& crateEntity = addBody(scene, "Cube", "Crate", {1.8f, 0.35f, 0.0f}, 1.0f,
                                  {0.55f, 0.42f, 0.30f}, crate);
    crateEntity.transform.scale = {1.4f, 0.7f, 1.4f};

    const struct {
        const char* name;
        glm::vec3 position;
        float size;
        int resolution;
        double compliance;
        glm::vec3 colour;
        physics::Vec3 velocity;
    } jellies[] = {
        {"Jelly Cube", {-1.6f, 2.4f, 0.0f}, 1.1f, 5, 2e-6,
         {0.35f, 0.85f, 0.45f}, {0.0, 0.0, 0.0}},
        {"Soft Jelly", {0.1f, 3.1f, 0.3f}, 0.9f, 4, 8e-6,
         {0.95f, 0.55f, 0.30f}, {0.6, 0.0, 0.0}},
        {"Crate Jelly", {1.8f, 2.6f, 0.0f}, 0.95f, 5, 3e-6,
         {0.40f, 0.60f, 0.95f}, {0.0, 0.0, 0.0}},
    };
    for (const auto& jelly : jellies) {
        Entity& entity = scene.create(jelly.name);
        entity.transform.position = jelly.position;
        entity.material.albedo = {jelly.colour, 1.0f};
        entity.material.roughness = 0.35f;
        physics::SoftBodyComponent soft;
        soft.definition.size = {jelly.size, jelly.size, jelly.size};
        soft.definition.resolution = jelly.resolution;
        soft.definition.compliance = jelly.compliance;
        soft.definition.initialVelocity = jelly.velocity;
        entity.softBody = soft;
        entity.mesh = physics::makeSoftBodyPreviewMesh(soft);
    }
    return scene;
}

// A single-column box tower (manifold contacts + warm starting keep it
// standing) with a capsule dropped beside it.
Scene makeStackDemo() {
    Scene scene = makePhysicsBase("Physics: Box Stack", true);
    scene.camera.transform.position = {0.0f, 3.4f, 10.0f};
    scene.camera.lookAt({0.0f, 2.4f, 0.0f});
    const glm::vec3 colours[] = {{0.85f, 0.40f, 0.25f}, {0.30f, 0.60f, 0.90f},
                                 {0.40f, 0.80f, 0.45f}, {0.95f, 0.75f, 0.30f}};
    for (int i = 0; i < 7; ++i) {
        physics::PhysicsComponent box;
        box.shape = physics::ShapeType::Box;
        box.halfExtents = {0.42, 0.42, 0.42};
        box.mass = 1.0;
        box.restitution = 0.02;
        box.friction = 0.85;
        addBody(scene, "Cube", "Tower Box " + std::to_string(i + 1),
                {(i % 2 == 0 ? 0.015f : -0.015f),
                 0.43f + static_cast<float>(i) * 0.845f, 0.0f},
                0.84f, colours[i % 4], box);
    }
    physics::PhysicsComponent capsule;
    capsule.shape = physics::ShapeType::Capsule;
    capsule.radius = 0.5;           // x entity scale 0.64 -> 0.32 m
    capsule.capsuleHalfHeight = 0.29; // x entity scale 1.54 -> 0.45 m
    capsule.mass = 1.2;
    capsule.restitution = 0.35;
    capsule.friction = 0.5;
    capsule.initialAngularVelocity = {0.0, 0.0, 1.4};
    Entity& capsuleEntity = addBody(scene, "Cylinder", "Capsule", {2.4f, 2.6f, 0.0f},
                                    1.0f, {0.80f, 0.40f, 0.85f}, capsule);
    capsuleEntity.transform.scale = {0.64f, 1.54f, 0.64f};
    capsuleEntity.transform.setEulerDegrees({0.0f, 0.0f, 55.0f});
    physics::PhysicsComponent ball = dynamicSphere(0.3, 0.8);
    ball.initialVelocity = {-3.2, 1.2, 0.0};
    ball.allowSleep = true;
    addBody(scene, "Sphere", "Wrecking Ball", {3.6f, 4.6f, 0.0f}, 0.6f,
            {0.90f, 0.85f, 0.80f}, ball);
    return scene;
}

// --- M9 particle / instancing demo scenes ----------------------------------
// Authored like the physics demos: ordinary scenes with components.
// Particles simulate in edit mode too (the renderer owns the GPU state),
// so no --play is needed; Tab still snapshots like everywhere else.

Scene makeParticleBase(const std::string& name, bool ground) {
    Scene scene = makePhysicsBase(name, ground);
    // Dusk palette: additive particles need a darker backdrop than the
    // midday physics demos to read as glow instead of washing out.
    scene.environment.zenithColor = {0.008f, 0.015f, 0.05f};
    scene.environment.horizonColor = {0.10f, 0.13f, 0.22f};
    scene.environment.groundColor = {0.03f, 0.03f, 0.035f};
    scene.environment.ambientIntensity = 0.5f;
    scene.fogColor = {0.08f, 0.10f, 0.16f};
    scene.fogDensity = ground ? 0.01f : 0.0f;
    scene.ambientLight = {0.02f, 0.022f, 0.03f};
    return scene;
}

// 120k-particle fountain: cone emitter, gravity, floor bounce and a
// sphere collider the stream splashes around. Capacity is the headline
// number; emissionRate * lifetime is tuned to keep it nearly full.
Scene makeFountainDemo(std::uint32_t particleCount) {
    Scene scene = makeParticleBase("Particles: Fountain", true);
    scene.camera.transform.position = {0.0f, 3.4f, 11.5f};
    scene.camera.lookAt({0.0f, 2.3f, 0.0f});
    Entity& basin = scene.createPrimitive("Cylinder", {0.0f, 0.25f, 0.0f});
    basin.name = "Basin";
    basin.transform.scale = {2.6f, 0.5f, 2.6f};
    basin.material.albedo = {0.30f, 0.32f, 0.38f, 1.0f};
    basin.material.roughness = 0.6f;
    Entity& orb = scene.createPrimitive("Sphere", {1.9f, 0.85f, 0.4f});
    orb.name = "Collider Orb";
    orb.transform.scale = {1.7f, 1.7f, 1.7f};
    orb.material.albedo = {0.35f, 0.55f, 0.90f, 1.0f};
    orb.material.roughness = 0.25f;
    orb.material.metallic = 0.4f;

    Entity& emitter = scene.create("Fountain Emitter");
    emitter.transform.position = {0.0f, 0.55f, 0.0f};
    ParticleComponent particles;
    particles.maxParticles = particleCount;
    particles.lifetime = 2.4f;
    particles.emissionRate =
        static_cast<float>(particleCount) / particles.lifetime * 0.98f;
    particles.shape = EmitterShape::Cone;
    particles.coneAngleDegrees = 13.0f;
    particles.direction = {0.12f, 1.0f, 0.0f}; // slight lean toward the orb
    particles.speed = 9.0f;
    particles.speedJitter = 0.18f;
    particles.gravity = {0.0f, -9.81f, 0.0f};
    particles.drag = 0.04f;
    particles.planeHeight = 0.02f;
    particles.restitution = 0.42f;
    particles.bounceFriction = 0.35f;
    particles.sphereOffset = {1.9f, 0.3f, 0.4f}; // the orb, emitter-local
    particles.sphereRadius = 0.88f;
    particles.startSize = 0.05f;
    particles.endSize = 0.022f;
    particles.startColor = {2.4f, 1.25f, 0.38f, 0.55f};
    particles.endColor = {0.85f, 0.22f, 0.08f, 0.0f};
    particles.seed = 11;
    emitter.particles = particles;
    return scene;
}

// A rotating disc of particles held by a central attractor. The cloud
// simulates in emitter-local space (worldSpace=false) under a pivot
// the sandbox rotates, so the whole galaxy turns rigidly while the
// attractor keeps it bound -- a cheap, honest stand-in for orbital
// motion until the GPU N-body stretch (see ADR 0010).
Scene makeGalaxyDemo(std::uint32_t particleCount) {
    Scene scene = makeParticleBase("Particles: Galaxy", false);
    scene.camera.transform.position = {0.0f, 7.0f, 11.0f};
    scene.camera.lookAt({0.0f, 0.0f, 0.0f});
    Entity& pivot = scene.create("Galaxy Pivot");
    Entity& core = scene.createPrimitive("Sphere", {0.0f, 0.0f, 0.0f});
    core.name = "Galactic Core";
    core.transform.scale = {0.9f, 0.9f, 0.9f};
    core.material.albedo = {0.10f, 0.08f, 0.05f, 1.0f};
    core.material.emissive = {1.0f, 0.75f, 0.45f};
    core.material.emissiveIntensity = 6.0f;
    // Radial emissive map: bright centre, dimmer rim (the map
    // modulates emissive colour x intensity).
    core.material.emissiveMap = makeRadialTexture(
        "Core Glow", 128, {1.0f, 0.9f, 0.7f, 1.0f}, {0.4f, 0.25f, 0.1f, 1.0f},
        TextureColorSpace::Srgb);
    (void)scene.setParent(core.id, pivot.id);

    Entity& emitter = scene.create("Galaxy Emitter");
    ParticleComponent particles;
    particles.maxParticles = particleCount;
    particles.lifetime = 5.0f;
    particles.emissionRate =
        static_cast<float>(particleCount) / particles.lifetime * 0.98f;
    particles.shape = EmitterShape::Box;
    particles.boxExtents = {4.2f, 0.10f, 4.2f};
    particles.direction = {0.0f, 0.0f, 1.0f};
    particles.speed = 0.8f;
    particles.speedJitter = 0.5f;
    particles.lifetimeJitter = 0.4f;
    particles.gravity = {0.0f, 0.0f, 0.0f};
    particles.drag = 0.015f;
    particles.attractorOffset = {0.0f, 0.0f, 0.0f};
    particles.attractorStrength = 24.0f;
    particles.collidePlane = false;
    particles.startSize = 0.04f;
    particles.endSize = 0.03f;
    particles.startColor = {1.35f, 0.95f, 0.62f, 0.28f};
    particles.endColor = {0.30f, 0.42f, 1.25f, 0.0f};
    particles.worldSpace = false;
    particles.seed = 23;
    emitter.particles = particles;
    (void)scene.setParent(emitter.id, pivot.id);
    return scene;
}

// Three spherical bursts (cone angle 180 = full sphere) with drag, so
// sparks decelerate and rain down. Alpha-free additive colour, HDR
// start colours for the tone mapper to roll off.
Scene makeFireworksDemo(std::uint32_t particleCount) {
    Scene scene = makeParticleBase("Particles: Fireworks", true);
    scene.camera.transform.position = {0.0f, 3.6f, 13.0f};
    scene.camera.lookAt({0.0f, 3.8f, 0.0f});
    const struct {
        const char* name;
        glm::vec3 position;
        glm::vec4 start;
        glm::vec4 end;
        std::uint32_t seed;
    } bursts[] = {
        {"Firework Gold", {-3.6f, 4.6f, 0.0f}, {2.6f, 1.5f, 0.35f, 0.8f},
         {0.9f, 0.25f, 0.05f, 0.0f}, 31},
        {"Firework Cyan", {0.2f, 5.8f, -1.2f}, {0.4f, 1.8f, 2.4f, 0.8f},
         {0.10f, 0.30f, 0.9f, 0.0f}, 47},
        {"Firework Violet", {3.8f, 4.4f, 0.3f}, {1.7f, 0.5f, 2.4f, 0.8f},
         {0.45f, 0.10f, 0.8f, 0.0f}, 59},
    };
    for (const auto& burst : bursts) {
        Entity& emitter = scene.create(burst.name);
        emitter.transform.position = burst.position;
        ParticleComponent particles;
        particles.maxParticles = particleCount / 3;
        particles.lifetime = 2.6f;
        particles.lifetimeJitter = 0.55f;
        particles.emissionRate =
            static_cast<float>(particles.maxParticles) / particles.lifetime * 0.98f;
        particles.shape = EmitterShape::Cone;
        particles.coneAngleDegrees = 180.0f;
        particles.direction = {0.0f, 1.0f, 0.0f};
        particles.speed = 6.5f;
        particles.speedJitter = 0.35f;
        particles.gravity = {0.0f, -3.2f, 0.0f};
        particles.drag = 0.55f;
        particles.planeHeight = 0.02f;
        particles.restitution = 0.3f;
        particles.startSize = 0.06f;
        particles.endSize = 0.02f;
        particles.startColor = burst.start;
        particles.endColor = burst.end;
        particles.seed = burst.seed;
        emitter.particles = particles;
    }
    return scene;
}

// 64x64 = 4096 crates in one draw call (plus one shadow draw), each
// with its own transform and tint from the instance storage buffer.
// The H key / periodic stats log proves the draw count.
Scene makeInstancingDemo() {
    Scene scene = makePhysicsBase("Instancing: Crate Field", true);
    scene.camera.transform.position = {0.0f, 24.0f, 40.0f};
    scene.camera.lookAt({0.0f, 0.0f, -8.0f});
    scene.fogDensity = 0.004f;
    if (Entity* ground = scene.findByName("Ground")) {
        ground->transform.scale = {240.0f, 1.0f, 240.0f};
    }
    if (Entity* sun = scene.findByName("Sun")) {
        sun->light->shadowExtent = 52.0f;
        sun->light->shadowMapSize = 2048;
    }
    Entity& field = scene.createPrimitive("Cube", {0.0f, 0.45f, -8.0f});
    field.name = "Crate Field";
    field.material.albedo = {1.0f, 1.0f, 1.0f, 1.0f};
    field.material.roughness = 0.75f;
    field.material.baseColorMap = makeCheckerTexture(
        "Crate Checker", 128, 2, {0.92f, 0.88f, 0.82f, 1.0f},
        {0.55f, 0.50f, 0.45f, 1.0f}, TextureColorSpace::Srgb);
    InstancingComponent instancing;
    instancing.columns = 64;
    instancing.rows = 64;
    instancing.layers = 1;
    instancing.spacing = 1.38f;
    instancing.jitter = 0.20f;
    instancing.scaleMin = 0.62f;
    instancing.scaleMax = 1.08f;
    instancing.rotationJitterDegrees = 180.0f;
    instancing.colorA = {0.95f, 0.42f, 0.22f, 1.0f};
    instancing.colorB = {0.20f, 0.45f, 0.95f, 1.0f};
    instancing.seed = 7;
    field.instancing = instancing;
    // A regular (non-instanced) object for scale and shadow comparison.
    Entity& tower = scene.createPrimitive("Cylinder", {-8.0f, 2.5f, 6.0f});
    tower.name = "Watch Tower";
    tower.transform.scale = {1.6f, 5.0f, 1.6f};
    tower.material.albedo = {0.75f, 0.72f, 0.68f, 1.0f};
    tower.material.roughness = 0.5f;
    return scene;
}

// GPU N-body galaxy: 16384 bodies, all-pairs gravity in a compute
// shader with shared-memory tiling, ping-pong state buffers. The disc
// orbits a fixed central mass; mutual gravity makes spiral structure
// emerge. Float32 visual scale -- the verified double-precision path
// is the physics module's orbit demo (ADR 0008/0010).
Scene makeNBodyDemo(std::uint32_t bodyCount) {
    Scene scene = makeParticleBase("N-Body: Galaxy", false);
    scene.camera.transform.position = {0.0f, 9.5f, 13.5f};
    scene.camera.lookAt({0.0f, 0.0f, 0.0f});
    Entity& core = scene.createPrimitive("Sphere", {0.0f, 0.0f, 0.0f});
    core.name = "Central Mass";
    core.transform.scale = {1.1f, 1.1f, 1.1f};
    core.material.albedo = {0.10f, 0.08f, 0.05f, 1.0f};
    core.material.emissive = {1.0f, 0.72f, 0.42f};
    core.material.emissiveIntensity = 5.0f;
    core.material.emissiveMap = makeRadialTexture(
        "Core Glow", 128, {1.0f, 0.9f, 0.7f, 1.0f}, {0.4f, 0.25f, 0.1f, 1.0f},
        TextureColorSpace::Srgb);
    Entity& galaxy = scene.create("N-Body Galaxy");
    NBodyComponent nbody;
    nbody.bodyCount = bodyCount;
    galaxy.nbody = nbody;
    return scene;
}


// --- M10 rendering demos ----------------------------------------------------
// Shadow demo: a dark stage lit by two shadow-casting spot lights and
// one shadow-casting point light (plus a dim unshadowed directional),
// so every new shadow path is visible at once. Compare with
// --no-shadows for the A/B. Lamp markers are unlit, so they glow
// (bloom) without casting a shadow that would block their own light.
Scene makeShadowDemo() {
    Scene scene;
    scene.name = "Shadows: Spot + Point";
    scene.camera.transform.position = {0.0f, 3.6f, 10.0f};
    scene.camera.lookAt({0.0f, 0.9f, -0.5f});
    scene.environment.skyEnabled = true;
    scene.environment.zenithColor = {0.01f, 0.02f, 0.06f};
    scene.environment.horizonColor = {0.05f, 0.08f, 0.14f};
    scene.environment.groundColor = {0.02f, 0.02f, 0.025f};
    scene.environment.ambientIntensity = 0.30f;
    scene.ambientLight = {0.012f, 0.014f, 0.02f};
    scene.fogColor = {0.04f, 0.06f, 0.10f};
    scene.fogDensity = 0.006f;
    scene.post.toneMapping = ToneMapping::ACES;
    scene.post.msaaSamples = 4;
    scene.post.bloomEnabled = true;
    scene.post.bloomThreshold = 1.0f;
    scene.post.bloomIntensity = 0.5f;

    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    ground.transform.scale = {44.0f, 1.0f, 44.0f};
    ground.material.albedo = {0.62f, 0.64f, 0.70f, 1.0f};
    ground.material.roughness = 0.95f;
    ground.material.baseColorMap = makeCheckerTexture(
        "Shadow Ground Checker", 256, 2, {0.42f, 0.44f, 0.50f, 1.0f},
        {0.58f, 0.60f, 0.66f, 1.0f}, TextureColorSpace::Srgb);
    ground.material.uvScale = {16.0f, 16.0f};

    // Back wall: catches the long spot/point shadows where the camera
    // can read them.
    Entity& wall = scene.createPrimitive("Cube", {0.0f, 2.5f, -4.6f});
    wall.name = "Back Wall";
    wall.transform.scale = {17.0f, 5.0f, 0.5f};
    wall.material.albedo = {0.48f, 0.50f, 0.58f, 1.0f};
    wall.material.roughness = 0.9f;

    const auto pillar = [&](const char* name, const char* primitive, glm::vec3 position,
                            glm::vec3 scale, glm::vec3 albedo) {
        Entity& entity = scene.createPrimitive(primitive, position);
        entity.name = name;
        entity.transform.scale = scale;
        entity.material.albedo = {albedo, 1.0f};
        entity.material.roughness = 0.55f;
    };
    pillar("Orange Pillar", "Cylinder", {-2.6f, 1.0f, -1.2f}, {0.75f, 2.0f, 0.75f},
           {0.85f, 0.45f, 0.20f});
    pillar("Teal Cube", "Cube", {0.4f, 0.75f, -0.6f}, {1.5f, 1.5f, 1.5f},
           {0.15f, 0.60f, 0.65f});
    pillar("Violet Pillar", "Cylinder", {2.9f, 1.3f, -1.8f}, {0.65f, 2.6f, 0.65f},
           {0.55f, 0.35f, 0.85f});
    pillar("Gold Sphere", "Sphere", {-0.9f, 0.55f, 1.3f}, {1.1f, 1.1f, 1.1f},
           {0.90f, 0.70f, 0.25f});
    pillar("Green Cone", "Cone", {1.9f, 0.8f, 0.9f}, {1.1f, 1.6f, 1.1f},
           {0.25f, 0.75f, 0.40f});

    // A small instanced field in front: its casters join every shadow
    // pass as one draw per pass, like the 4096-crate demo's field.
    Entity& crates = scene.createPrimitive("Cube", {-3.4f, 0.35f, 2.2f});
    crates.name = "Instanced Crates";
    crates.material.albedo = {0.80f, 0.62f, 0.40f, 1.0f};
    crates.material.roughness = 0.8f;
    InstancingComponent field;
    field.columns = 5;
    field.rows = 2;
    field.layers = 1;
    field.spacing = 0.85f;
    field.jitter = 0.06f;
    field.scaleMin = 0.55f;
    field.scaleMax = 0.75f;
    field.rotationJitterDegrees = 25.0f;
    field.castShadow = true;
    crates.instancing = field;

    const auto lampMarker = [&](const char* name, glm::vec3 position, glm::vec3 color) {
        Entity& marker = scene.createPrimitive("Sphere", position);
        marker.name = name;
        marker.transform.scale = glm::vec3{0.30f};
        marker.material.unlit = true; // unlit items never cast shadows
        marker.material.albedo = {color, 1.0f};
        marker.material.emissive = color;
        marker.material.emissiveIntensity = 5.0f;
    };

    Light moon;
    moon.type = LightType::Directional;
    moon.color = {0.55f, 0.65f, 0.90f};
    moon.intensity = 0.22f;
    moon.direction = glm::normalize(glm::vec3{0.3f, -1.0f, 0.2f});
    scene.createLight("Moonlight (no shadow)", moon, {0.0f, 9.0f, 0.0f});

    Light spot;
    spot.type = LightType::Spot;
    spot.color = {1.0f, 0.72f, 0.42f};
    spot.intensity = 260.0f;
    spot.range = 30.0f;
    spot.direction = glm::normalize(glm::vec3{3.6f, -5.6f, -3.2f});
    spot.innerAngleDegrees = 24.0f;
    spot.outerAngleDegrees = 38.0f;
    spot.castShadow = true;
    spot.shadowMapSize = 1024;
    spot.shadowBias = 0.001f;
    spot.shadowNormalBias = 0.03f;
    spot.shadowFilterRadius = 1.5f;
    scene.createLight("Warm Spot (shadow)", spot, {-4.2f, 6.2f, 2.6f});
    lampMarker("Warm Spot Lamp", {-4.2f, 6.2f, 2.6f}, {1.0f, 0.72f, 0.42f});

    Light spot2;
    spot2.type = LightType::Spot;
    spot2.color = {0.85f, 0.45f, 1.0f};
    spot2.intensity = 150.0f;
    spot2.range = 28.0f;
    spot2.direction = glm::normalize(glm::vec3{-4.6f, -4.8f, 3.4f});
    spot2.innerAngleDegrees = 20.0f;
    spot2.outerAngleDegrees = 34.0f;
    spot2.castShadow = true;
    spot2.shadowMapSize = 1024;
    spot2.shadowBias = 0.001f;
    spot2.shadowNormalBias = 0.03f;
    spot2.shadowFilterRadius = 1.5f;
    scene.createLight("Violet Spot (shadow)", spot2, {4.6f, 5.4f, -3.0f});
    lampMarker("Violet Spot Lamp", {4.6f, 5.4f, -3.0f}, {0.85f, 0.45f, 1.0f});

    Light point;
    point.type = LightType::Point;
    point.color = {0.40f, 0.80f, 1.0f};
    point.intensity = 70.0f;
    point.range = 18.0f;
    point.castShadow = true;
    point.shadowMapSize = 512;
    point.shadowBias = 0.002f;
    point.shadowNormalBias = 0.04f;
    point.shadowFilterRadius = 1.5f;
    scene.createLight("Cyan Point (cube shadow)", point, {3.9f, 2.7f, 2.4f});
    lampMarker("Cyan Point Lamp", {3.9f, 2.7f, 2.4f}, {0.40f, 0.80f, 1.0f});
    return scene;
}

// Post demo: bright emissive orbs (bloom) over thin diagonal geometry
// (MSAA edges). Compare --bloom off and --msaa 1 for the A/B shots.
Scene makePostDemo() {
    Scene scene;
    scene.name = "Post: MSAA + Bloom";
    scene.camera.transform.position = {0.0f, 2.2f, 7.5f};
    scene.camera.lookAt({0.0f, 1.0f, 0.0f});
    scene.environment.skyEnabled = true;
    scene.environment.zenithColor = {0.015f, 0.03f, 0.09f};
    scene.environment.horizonColor = {0.10f, 0.16f, 0.28f};
    scene.environment.groundColor = {0.03f, 0.03f, 0.04f};
    scene.environment.ambientIntensity = 0.25f;
    scene.ambientLight = {0.02f, 0.022f, 0.03f};
    scene.fogColor = {0.08f, 0.12f, 0.20f};
    scene.fogDensity = 0.008f;
    scene.post.toneMapping = ToneMapping::ACES;
    scene.post.msaaSamples = 4;
    scene.post.bloomEnabled = true;
    scene.post.bloomThreshold = 0.9f;
    scene.post.bloomSoftKnee = 0.6f;
    scene.post.bloomIntensity = 0.65f;
    scene.post.bloomRadius = 1.4f;

    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    ground.transform.scale = {44.0f, 1.0f, 44.0f};
    ground.material.albedo = {0.22f, 0.25f, 0.34f, 1.0f};
    ground.material.roughness = 0.35f;
    ground.material.metallic = 0.35f;

    // Thin diagonal rails: long straight edges at glancing angles are
    // where aliasing (and MSAA) is easiest to see.
    for (int i = 0; i < 5; ++i) {
        Entity& rail = scene.createPrimitive(
            "Cube", {-3.2f + static_cast<float>(i) * 1.6f, 0.55f, -1.6f});
        rail.name = "Diagonal Rail " + std::to_string(i + 1);
        rail.transform.scale = {0.12f, 0.12f, 7.5f};
        rail.transform.setEulerDegrees({0.0f, 24.0f, 0.0f});
        rail.material.albedo = {0.85f, 0.88f, 0.95f, 1.0f};
        rail.material.roughness = 0.25f;
        rail.material.metallic = 0.8f;
    }
    // Emissive orbs at HDR intensities well past the bloom threshold.
    const struct {
        glm::vec3 position;
        glm::vec3 color;
        float intensity;
    } orbs[] = {{{-2.8f, 1.5f, 0.4f}, {1.0f, 0.45f, 0.12f}, 3.5f},
                {{-0.9f, 2.1f, -0.6f}, {0.25f, 0.75f, 1.0f}, 4.5f},
                {{1.1f, 1.4f, 0.7f}, {0.55f, 1.0f, 0.45f}, 3.0f},
                {{2.9f, 2.3f, -0.9f}, {1.0f, 0.35f, 0.85f}, 4.0f}};
    for (const auto& orb : orbs) {
        Entity& entity = scene.createPrimitive("Sphere", orb.position);
        entity.name = "Emissive Orb";
        entity.transform.scale = glm::vec3{0.9f};
        entity.material.albedo = {orb.color * 0.25f, 1.0f};
        entity.material.emissive = orb.color;
        entity.material.emissiveIntensity = orb.intensity;
        entity.material.roughness = 0.4f;
    }
    Entity& pedestal = scene.createPrimitive("Cylinder", {0.1f, 0.45f, 1.9f});
    pedestal.name = "Pedestal";
    pedestal.transform.scale = {1.5f, 0.9f, 1.5f};
    pedestal.material.albedo = {0.55f, 0.58f, 0.68f, 1.0f};
    pedestal.material.roughness = 0.5f;

    Light sun;
    sun.type = LightType::Directional;
    sun.color = {0.85f, 0.90f, 1.0f};
    sun.intensity = 1.0f;
    sun.direction = glm::normalize(glm::vec3{0.45f, -1.0f, 0.30f});
    sun.castShadow = true;
    sun.shadowMapSize = 2048;
    sun.shadowExtent = 9.0f;
    sun.shadowBias = 0.0005f;
    sun.shadowNormalBias = 0.03f;
    sun.shadowFilterRadius = 1.5f;
    scene.createLight("Sun", sun, {0.0f, 8.0f, 0.0f});
    return scene;
}

class SandboxExperiment final : public Experiment {
public:
    Application* app = nullptr;
    Scene scene = makeDemoScene();
    Editor editor;
    std::string screenshotAtStart;
    int screenshotAfterFrames = 0; // >0: capture on that frame instead
    bool autoPlay = false;         // --play: enter play mode immediately
    int playCycles = 0;            // --play-cycles N: stress play/stop
    // Post override (4 cycles tone mapping, Shift+Left/Right exposure, or
    // --exposure/--tonemap). Applied over the scene's own post settings
    // only once the user touches it, so a loaded scene file keeps its
    // authored exposure until then.
    bool postOverridden = false;
    ToneMapping toneMapping = ToneMapping::ACES;
    float exposure = 1.0f;
    // A/B overrides (M10): --msaa/--bloom/--no-shadows, applied over
    // the scene's authored settings every frame. Unlike the exposure
    // override these survive reset(), so a screenshot comparison keeps
    // its conditions.
    std::optional<int> msaaOverride;
    std::optional<bool> bloomOverride;
    bool shadowsOff = false;

    SandboxExperiment() { editor.scene = &scene; }

    void fixedUpdate(double dt) override {
        // Simulation only ever touches the runtime snapshot. In edit mode
        // nothing moves, so the authored scene cannot drift by being viewed.
        if (!editor.inRuntime()) return;
        time_ += dt;
        editor.stepPhysics(dt); // M7: runtime bodies -> runtime transforms
        if (Entity* pivot = findByName("Orbit Pivot")) {
            const glm::quat turn =
                glm::angleAxis(static_cast<float>(dt * 0.9), glm::vec3{0.0f, 1.0f, 0.0f});
            pivot->transform.rotation = glm::normalize(turn * pivot->transform.rotation);
        }
        if (Entity* lamp = findByName("Orbiting Lamp")) {
            lamp->transform.position = {std::cos(time_ * 0.6) * 3.5f, 2.2f,
                                        std::sin(time_ * 0.6) * 3.5f};
        }
    }

    void update(const Input& input, double frameSeconds) override {
        const float dt = static_cast<float>(frameSeconds);
        // Particle clock: real frame time, frozen while the editor is
        // paused. (The Application-level Space pause stops fixedUpdate
        // physics; particles are a visual system and keep flowing --
        // Tab/P in the editor is the pause that freezes them.)
        lastFrameSeconds_ = editor.isPaused() ? 0.0f : dt;
        elapsed_ += lastFrameSeconds_;
        if (Entity* pivot = findByName("Galaxy Pivot")) {
            const glm::quat turn = glm::angleAxis(
                lastFrameSeconds_ * 0.16f, glm::vec3{0.0f, 1.0f, 0.0f});
            pivot->transform.rotation =
                glm::normalize(turn * pivot->transform.rotation);
        }
        Camera& camera = editor.activeScene()->camera;

        // --- camera -------------------------------------------------------
        const float speed = (input.isDown(Key::Shift) ? 14.0f : 4.5f) * dt;
        glm::vec3 move{0.0f};
        if (input.isDown(Key::W)) move.z -= 1.0f;
        if (input.isDown(Key::S)) move.z += 1.0f;
        if (input.isDown(Key::A)) move.x -= 1.0f;
        if (input.isDown(Key::D) && !input.isDown(Key::Control)) move.x += 1.0f;
        if (input.isDown(Key::E)) move.y += 1.0f;
        if (input.isDown(Key::Q)) move.y -= 1.0f;
        if (glm::length(move) > 0.0f) camera.moveLocal(glm::normalize(move) * speed);
        if (input.mouseDown(MouseButton::Right)) {
            camera.rotate(-input.mouseDeltaX() * 0.12f, -input.mouseDeltaY() * 0.12f);
        }
        if (input.wheelDelta() != 0.0f) camera.moveLocal({0.0f, 0.0f, -input.wheelDelta() * 0.6f});
        if (app && input.mousePressed(MouseButton::Right)) app->setRelativeMouse(true);
        if (app && !input.mouseDown(MouseButton::Right) && wasLooking_) app->setRelativeMouse(false);
        wasLooking_ = input.mouseDown(MouseButton::Right);

        // --- editor mode / view ------------------------------------------
        if (input.wasPressed(Key::Tab)) {
            // Play snapshots the authored scene; Stop discards the snapshot.
            if (editor.runtime == RuntimeState::Editing) (void)editor.play();
            else (void)editor.stop();
        }
        if (input.wasPressed(Key::P)) {
            if (editor.isPlaying()) (void)editor.pause();
            else if (editor.isPaused()) (void)editor.resume();
        }
        if (input.wasPressed(Key::G)) editor.showGrid = !editor.showGrid;
        if (input.wasPressed(Key::Num4)) {
            toneMapping = toneMapping == ToneMapping::ACES      ? ToneMapping::Reinhard
                          : toneMapping == ToneMapping::Reinhard ? ToneMapping::None
                                                                 : ToneMapping::ACES;
            postOverridden = true;
            log::info("Tone mapping: {} (exposure {:.2f})",
                      toneMapping == ToneMapping::ACES       ? "ACES"
                      : toneMapping == ToneMapping::Reinhard ? "Reinhard"
                                                             : "None",
                      exposure);
        }
        if (input.isDown(Key::Shift) && input.wasPressed(Key::Left)) {
            exposure = std::max(exposure / 1.25f, 0.05f);
            postOverridden = true;
            log::info("Exposure {:.2f}", exposure);
        }
        if (input.isDown(Key::Shift) && input.wasPressed(Key::Right)) {
            exposure = std::min(exposure * 1.25f, 16.0f);
            postOverridden = true;
            log::info("Exposure {:.2f}", exposure);
        }
        if (input.wasPressed(Key::F1)) editor.wireframe = !editor.wireframe;
        if (input.wasPressed(Key::F2) && app) app->requestScreenshot("nebula-screenshot.ppm");
        if (input.wasPressed(Key::H)) {
            log::info("Scene hierarchy:");
            for (const std::string& line : editor.hierarchyLines()) log::info("  {}", line);
            const RenderStats stats = app ? app->renderStats() : RenderStats{};
            log::info("Stats: {} draws, {} triangles, {} culled, {} lights, {} GPU meshes, "
                      "{} GPU textures ({} KiB), shadow {} draws/{} triangles/{}px, HDR {}",
                      stats.drawCalls, stats.triangles, stats.culledItems, stats.activeLights,
                      stats.loadedMeshes, stats.loadedTextures, stats.textureBytes / 1024,
                      stats.shadowDrawCalls, stats.shadowTriangles, stats.shadowMapSize,
                      stats.hdrEnabled ? "on" : "off");
            log::info("Stats M9: compute {}, GPU frame {:.2f} ms, GPU compute {:.3f} ms, "
                      "{} particle systems ({} capacity, {} draws), {} instanced draws "
                      "({} instances), streamed {} KiB in {} uploads ({:.3f} ms CPU)",
                      stats.computeSupported ? "on" : "off", stats.gpuFrameMs,
                      stats.gpuComputeMs, stats.particleSystems, stats.particleCapacity,
                      stats.particleDrawCalls, stats.instancedDrawCalls,
                      stats.instancedInstances, stats.streamedBytes / 1024,
                      stats.dynamicUploads, stats.dynamicUploadCpuMs);
            log::info("Stats M10: shadow lights {} ({} directional / {} spot / {} point), "
                      "MSAA {}x, bloom {} ({}x{})",
                      stats.shadowLights, stats.directionalShadowLights,
                      stats.spotShadowLights, stats.pointShadowLights, stats.msaaSamples,
                      stats.bloomEnabled ? "on" : "off", stats.bloomWidth,
                      stats.bloomHeight);
        }

        // --- selection and gizmos ----------------------------------------
        if (input.wasPressed(Key::Num1)) editor.gizmoMode = GizmoMode::Translate;
        if (input.wasPressed(Key::Num2)) editor.gizmoMode = GizmoMode::Rotate;
        if (input.wasPressed(Key::Num3)) editor.gizmoMode = GizmoMode::Scale;
        if (input.wasPressed(Key::X)) toggleAxis(GizmoAxis::X);
        if (input.wasPressed(Key::Y)) toggleAxis(GizmoAxis::Y);
        if (input.wasPressed(Key::Z)) toggleAxis(GizmoAxis::Z);
        if (input.wasPressed(Key::F)) editor.focusCameraOnSelected();
        if (input.wasPressed(Key::Delete)) editor.deleteSelected();
        if (input.isDown(Key::Control) && input.wasPressed(Key::Z)) (void)editor.undo();
        if (input.isDown(Key::Control) && input.wasPressed(Key::Y)) (void)editor.redo();
        if (input.isDown(Key::Control) && input.wasPressed(Key::D)) editor.duplicateSelected();
        if (input.wasPressed(Key::C)) editor.createPrimitive("Cube");
        if (input.wasPressed(Key::V)) editor.createPrimitive("Sphere");
        if (!input.isDown(Key::Shift) && input.wasPressed(Key::Left))
            editor.nudgeSelected({-0.25f, 0.0f, 0.0f});
        if (!input.isDown(Key::Shift) && input.wasPressed(Key::Right))
            editor.nudgeSelected({0.25f, 0.0f, 0.0f});

        // Left mouse: click picks, drag manipulates the selection.
        if (input.mousePressed(MouseButton::Left)) {
            dragging_ = false;
            dragDistance_ = 0.0f;
        }
        if (input.mouseDown(MouseButton::Left) && editor.selected != kNoEntity) {
            dragDistance_ += std::abs(input.mouseDeltaX()) + std::abs(input.mouseDeltaY());
            if (dragDistance_ > 4.0f) {
                if (!dragging_) editor.beginTransaction("Gizmo drag");
                dragging_ = true;
                const float distance =
                    glm::length(camera.transform.position - editor.activeScene()->worldPosition(editor.selected));
                editor.gizmoDrag({input.mouseDeltaX(), input.mouseDeltaY()},
                                 camera.transform.right(), camera.transform.up(),
                                 distance * 0.0016f);
            }
        }
        if (!input.mouseDown(MouseButton::Left) && wasLeftDown_ && dragging_) {
            editor.endTransaction(); // whole drag = one undo step
        }
        if (!input.mouseDown(MouseButton::Left) && wasLeftDown_ && !dragging_ && app) {
            const Extent size = app->windowSize();
            if (size.width > 0 && size.height > 0) {
                const glm::vec2 ndc{input.mouseX() / static_cast<float>(size.width) * 2.0f - 1.0f,
                                    1.0f - input.mouseY() / static_cast<float>(size.height) * 2.0f};
                const float aspect = static_cast<float>(size.width) / static_cast<float>(size.height);
                if (editor.pickAndSelect(ndc, aspect)) {
                    if (const Entity* entity = editor.selectedEntity())
                        log::info("Selected '{}' at ({:.2f}, {:.2f}, {:.2f})", entity->name,
                                  entity->transform.position.x, entity->transform.position.y,
                                  entity->transform.position.z);
                }
            }
        }
        wasLeftDown_ = input.mouseDown(MouseButton::Left);

        if (autoPlay && editor.runtime == RuntimeState::Editing) {
            (void)editor.play();
            autoPlay = false;
        }
        // --play-cycles N (M10 stress): toggle play/stop every 30
        // frames for N full cycles. Each cycle snapshots the authored
        // scene, builds physics/dynamic meshes/particle systems from
        // it, then discards the snapshot -- exactly the lifetime churn
        // validation and leak checks want to see repeated.
        if (playCycles > 0 && ++playCycleFrames_ >= 30) {
            playCycleFrames_ = 0;
            if (editor.runtime == RuntimeState::Editing) {
                (void)editor.play();
            } else {
                (void)editor.stop();
                if (--playCycles == 0) log::info("Play cycles complete");
            }
        }
        ++frameCount_;
        if (app && (frameCount_ == 90 || frameCount_ % 600 == 0)) {
            const RenderStats stats = app->renderStats();
            log::info("Frame {} stats: {} draws, {} triangles, GPU {:.2f} ms "
                      "(compute {:.3f} ms), {} particle systems/{} capacity, "
                      "{} instanced draws/{} instances, streamed {} KiB/{} uploads "
                      "({:.3f} ms CPU)",
                      frameCount_, stats.drawCalls, stats.triangles, stats.gpuFrameMs,
                      stats.gpuComputeMs, stats.particleSystems, stats.particleCapacity,
                      stats.instancedDrawCalls, stats.instancedInstances,
                      stats.streamedBytes / 1024, stats.dynamicUploads,
                      stats.dynamicUploadCpuMs);
            if (stats.nbodySystems > 0)
                log::info("Frame {} N-body: {} systems, {} bodies", frameCount_,
                          stats.nbodySystems, stats.nbodyBodies);
        }
        if (!screenshotAtStart.empty() && app &&
            (screenshotAfterFrames <= 0 || frameCount_ >= screenshotAfterFrames)) {
            app->requestScreenshot(screenshotAtStart);
            screenshotAtStart.clear();
        }
    }

    void render(FrameData& frame, double /*alpha*/) override {
        float aspect = 16.0f / 9.0f;
        if (app) {
            const Extent size = app->pixelSize();
            if (size.height > 0) aspect = static_cast<float>(size.width) / static_cast<float>(size.height);
        }
        const bool editing = editor.runtime == RuntimeState::Editing;
        editor.activeScene()->buildFrame(frame, aspect, editing, editor.selected,
                                         lastFrameSeconds_, static_cast<float>(elapsed_));
        frame.wireframe = editor.wireframe;
        if (postOverridden) {
            frame.post.toneMapping = toneMapping;
            frame.post.exposure = exposure;
        }
        if (msaaOverride) frame.post.msaaSamples = *msaaOverride;
        if (bloomOverride) frame.post.bloomEnabled = *bloomOverride;
        if (shadowsOff) {
            for (Light& light : frame.lights) light.castShadow = false;
        }
        if (!editor.showGrid) {
            std::erase_if(frame.items, [](const DrawItem& item) {
                return item.mesh && item.mesh->name == "Grid";
            });
        }
        // Axes marker on the selection, drawn unlit on top of the scene list.
        if (editing && editor.selected != kNoEntity) {
            if (!axes_) {
                axes_ = makeAxes(1.2f);
            }
            DrawItem marker;
            marker.mesh = axes_;
            marker.model = glm::translate(glm::mat4{1.0f}, editor.activeScene()->worldPosition(editor.selected));
            marker.material.unlit = true;
            frame.items.push_back(marker);
        }
    }

    void reset() override {
        (void)editor.stop();
        const EntityId selected = editor.selected;
        scene = makeDemoScene();
        editor.scene = &scene;
        editor.selected = selected;
        postOverridden = false;
        toneMapping = ToneMapping::ACES;
        exposure = 1.0f;
        time_ = 0.0;
        elapsed_ = 0.0;
    }

private:
    Entity* findByName(const std::string& name) {
        Scene* active = editor.activeScene();
        return active ? active->findByName(name) : nullptr;
    }
    void toggleAxis(GizmoAxis axis) {
        editor.gizmoAxis = editor.gizmoAxis == axis ? GizmoAxis::None : axis;
    }

    double time_ = 0.0;
    double elapsed_ = 0.0;      // particle clock (seconds)
    float lastFrameSeconds_ = 0.0f;
    int frameCount_ = 0;
    int playCycleFrames_ = 0;
    bool wasLooking_ = false;
    bool wasLeftDown_ = false;
    bool dragging_ = false;
    float dragDistance_ = 0.0f;
    MeshPtr axes_;
};

} // namespace

namespace {

void printSandboxHelp() {
    std::fputs(
        "Nebula sandbox -- demo scene + keyboard/mouse editor front-end\n"
        "\n"
        "Usage: nebula_sandbox [options]\n"
        "\n"
        "Options:\n"
        "  --help, -h              print this help and exit (code 0)\n"
        "  --frames N              run N frames and exit (smoke test; exit 2 if\n"
        "                          validation reported errors)\n"
        "  --screenshot PATH.ppm   save a frame as a PPM image\n"
        "  --screenshot-after N    capture the screenshot on frame N\n"
        "  --scene PATH.nebula     load a scene file instead of the demo\n"
        "  --model PATH.gltf|.glb  import a model into the scene at the origin\n"
        "  --play                  enter play mode immediately (physics runs)\n"
        "  --play-cycles N         stress: N play/stop cycles, 30 frames each way\n"
        "  --physics-demo NAME     orbit | figure-eight | fountain | pile |\n"
        "                          chain | cloth | soft | stack\n"
        "  --particles-demo NAME   fountain | galaxy | fireworks (GPU compute)\n"
        "  --particles-count N     particle capacity / N-body body count\n"
        "                          (default 120000; N-body default 16384)\n"
        "  --instancing-demo       4096 instanced crates, one draw call\n"
        "  --nbody-demo            GPU N-body galaxy (bodies via --particles-count)\n"
        "  --shadow-demo           spot + point shadow stage (M10)\n"
        "  --post-demo             MSAA edges + bloom orbs (M10)\n"
        "  --no-shadows            disable every light's castShadow (A/B shots)\n"
        "  --msaa 1|2|4|8          override MSAA samples (default 4, GPU-clamped)\n"
        "  --bloom on|off          override bloom (default on)\n"
        "  --exposure X            override exposure (tone-mapping input scale)\n"
        "  --tonemap MODE          aces | reinhard | none\n"
        "  --validation            force the Vulkan validation layer on\n"
        "  --no-validation         force it off (default: on in Debug builds;\n"
        "                          NEBULA_VALIDATION=1|0 also works)\n"
        "\n"
        "In-app keys are logged at startup. See README.md and docs/tutorial/.\n",
        stdout);
}

} // namespace

int main(int argc, char** argv) {
    // Declared outside the try block: validation messages during
    // shutdown count too.
    ValidationMessageCounts validationMessages;
    bool validationEnabled = false;
    try {
        ApplicationConfig config;
        config.renderer.validationMessages = &validationMessages;
        std::optional<bool> validationChoice;
        std::string scenePath;
        std::string modelPath;
        std::string physicsDemo;
        std::string particlesDemo;
        bool instancingDemo = false;
        bool nbodyDemo = false;
        bool shadowDemo = false;
        bool postDemo = false;
        bool shadowsOff = false;
        std::optional<int> msaaOverride;
        std::optional<bool> bloomOverride;
        std::uint32_t particleCount = 120000;
        bool autoPlay = false;
        int playCycles = 0;
        int screenshotAfter = 0;
        std::string screenshotPath;
        bool postOverridden = false;
        ToneMapping toneMapping = ToneMapping::ACES;
        float exposure = 1.0f;

        // --frames N      run N frames and exit (smoke test)
        // --screenshot P  save the first frame as a PPM image
        // --scene P       load a .nebula scene file instead of the demo
        // --model P       import a glTF/GLB model into the scene at the origin
        // --exposure X    override exposure (tone mapping input multiplier)
        // --tonemap M     override tone mapping: aces | reinhard | none
        // --physics-demo D  orbit | figure-eight | fountain | pile | chain | cloth | soft | stack
        // --particles-demo D  fountain | galaxy | fireworks (GPU compute, M9)
        // --particles-count N  particle capacity for the demo (default 120000)
        // --instancing-demo  4096 instanced crates, one draw call (M9)
        // --nbody-demo    GPU N-body galaxy (bodies via --particles-count)
        // --shadow-demo   spot + point shadow stage (M10)
        // --post-demo     MSAA edges + bloom orbs (M10)
        // --no-shadows    disable every light's castShadow (A/B shots)
        // --msaa N        override MSAA samples: 1 | 2 | 4 | 8
        // --bloom M       override bloom: on | off
        // --validation    force the Vulkan validation layer on (also
        //                 NEBULA_VALIDATION=1; default: on in Debug)
        // --no-validation force it off
        // --play          enter play mode immediately (physics runs)
        // --play-cycles N stress: N play/stop cycles, 30 frames each way
        // --screenshot-after N  capture the screenshot on frame N
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                printSandboxHelp();
                return 0;
            }
            if (argument == "--validation" || argument == "--no-validation") {
                validationChoice = argument == "--validation";
                continue;
            }
            if (argument == "--play") {
                autoPlay = true;
                continue;
            }
            if (argument == "--instancing-demo") {
                instancingDemo = true;
                continue;
            }
            if (argument == "--nbody-demo") {
                nbodyDemo = true;
                continue;
            }
            if (argument == "--shadow-demo") {
                shadowDemo = true;
                continue;
            }
            if (argument == "--post-demo") {
                postDemo = true;
                continue;
            }
            if (argument == "--no-shadows") {
                shadowsOff = true;
                continue;
            }
            const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
            bool ok = !value.empty();
            if (argument == "--frames") {
                ok = std::from_chars(value.data(), value.data() + value.size(), config.maxFrames)
                         .ec == std::errc{};
            } else if (argument == "--screenshot") {
                screenshotPath = value;
            } else if (argument == "--scene") {
                scenePath = value;
            } else if (argument == "--model") {
                modelPath = value;
            } else if (argument == "--physics-demo") {
                physicsDemo = value;
                ok = physicsDemo == "orbit" || physicsDemo == "figure-eight" ||
                     physicsDemo == "fountain" || physicsDemo == "pile" ||
                     physicsDemo == "chain" || physicsDemo == "cloth" ||
                     physicsDemo == "soft" || physicsDemo == "stack";
            } else if (argument == "--particles-demo") {
                particlesDemo = value;
                ok = particlesDemo == "fountain" || particlesDemo == "galaxy" ||
                     particlesDemo == "fireworks";
            } else if (argument == "--particles-count") {
                ok = std::from_chars(value.data(), value.data() + value.size(),
                                     particleCount)
                             .ec == std::errc{} &&
                     particleCount > 0;
            } else if (argument == "--play-cycles") {
                ok = std::from_chars(value.data(), value.data() + value.size(),
                                     playCycles)
                             .ec == std::errc{} &&
                     playCycles > 0;
            } else if (argument == "--screenshot-after") {
                ok = std::from_chars(value.data(), value.data() + value.size(),
                                     screenshotAfter)
                         .ec == std::errc{};
            } else if (argument == "--exposure") {
                ok = std::from_chars(value.data(), value.data() + value.size(), exposure).ec ==
                     std::errc{};
                postOverridden = ok;
            } else if (argument == "--msaa") {
                int samples = 0;
                ok = std::from_chars(value.data(), value.data() + value.size(), samples)
                             .ec == std::errc{} &&
                     (samples == 1 || samples == 2 || samples == 4 || samples == 8);
                if (ok) msaaOverride = samples;
            } else if (argument == "--bloom") {
                if (value == "on") bloomOverride = true;
                else if (value == "off") bloomOverride = false;
                else ok = false;
            } else if (argument == "--tonemap") {
                if (value == "aces") toneMapping = ToneMapping::ACES;
                else if (value == "reinhard") toneMapping = ToneMapping::Reinhard;
                else if (value == "none") toneMapping = ToneMapping::None;
                else ok = false;
                postOverridden = ok;
            } else {
                ok = false;
            }
            if (!ok) {
                std::fputs("Usage: nebula_sandbox [--frames N] [--screenshot path.ppm] "
                           "[--scene path.nebula] [--model path.gltf|path.glb] "
                           "[--exposure X] [--tonemap aces|reinhard|none] "
                           "[--physics-demo orbit|figure-eight|fountain|pile|chain|cloth|soft|stack] "
                           "[--particles-demo fountain|galaxy|fireworks] [--particles-count N] "
                           "[--instancing-demo] [--nbody-demo] [--shadow-demo] "
                           "[--post-demo] [--no-shadows] [--msaa 1|2|4|8] "
                           "[--bloom on|off] [--play] [--screenshot-after N] "
                           "[--validation|--no-validation] [--play-cycles N]\n",
                           stderr);
                return 1;
            }
            ++i;
        }

        config.renderer.validation = resolveValidation(
            validationChoice, validationFromEnvironment(), config.renderer.validation);
        validationEnabled = config.renderer.validation;
        {
            Application application{config};
            SandboxExperiment experiment;
            experiment.app = &application;
            experiment.screenshotAtStart = screenshotPath;
            experiment.postOverridden = postOverridden;
            experiment.toneMapping = toneMapping;
            experiment.exposure = exposure;
            experiment.msaaOverride = msaaOverride;
            experiment.bloomOverride = bloomOverride;
            experiment.shadowsOff = shadowsOff;
            experiment.autoPlay = autoPlay || playCycles > 0;
            experiment.playCycles = playCycles;
            experiment.screenshotAfterFrames = screenshotAfter;
            if (!physicsDemo.empty()) {
                experiment.scene = physicsDemo == "orbit"         ? makeOrbitDemo()
                                   : physicsDemo == "figure-eight" ? makeFigureEightDemo()
                                   : physicsDemo == "fountain"     ? makeFountainDemo()
                                   : physicsDemo == "pile"         ? makePileDemo()
                                   : physicsDemo == "chain"        ? makeChainDemo()
                                   : physicsDemo == "cloth"        ? makeClothDemo()
                                   : physicsDemo == "soft"         ? makeSoftDemo()
                                                                   : makeStackDemo();
                experiment.editor.scene = &experiment.scene;
                log::info("Physics demo '{}': {} entities (Tab or --play to simulate)",
                          physicsDemo, experiment.scene.size());
            }
            if (!particlesDemo.empty()) {
                experiment.scene = particlesDemo == "fountain"
                                       ? makeFountainDemo(particleCount)
                                   : particlesDemo == "galaxy"
                                       ? makeGalaxyDemo(particleCount)
                                       : makeFireworksDemo(particleCount);
                experiment.editor.scene = &experiment.scene;
                log::info("Particles demo '{}': {} entities, capacity {} "
                          "(GPU compute; H for stats)",
                          particlesDemo, experiment.scene.size(), particleCount);
            }
            if (instancingDemo) {
                experiment.scene = makeInstancingDemo();
                experiment.editor.scene = &experiment.scene;
                log::info("Instancing demo: {} entities (4096 crates, 1 instanced "
                          "draw; H for stats)",
                          experiment.scene.size());
            }
            if (nbodyDemo) {
                // --particles-count doubles as the body count here.
                const std::uint32_t bodies =
                    particleCount == 120000 ? 16384 : particleCount;
                experiment.scene = makeNBodyDemo(bodies);
                experiment.editor.scene = &experiment.scene;
                log::info("N-body demo: {} entities, {} bodies (all-pairs GPU "
                          "gravity; H for stats)",
                          experiment.scene.size(), bodies);
            }
            if (shadowDemo) {
                experiment.scene = makeShadowDemo();
                experiment.editor.scene = &experiment.scene;
                log::info("Shadow demo: {} entities (2 spot + 1 point shadow lights; "
                          "--no-shadows for the A/B)",
                          experiment.scene.size());
            }
            if (postDemo) {
                experiment.scene = makePostDemo();
                experiment.editor.scene = &experiment.scene;
                log::info("Post demo: {} entities (MSAA + bloom; --msaa 1 / "
                          "--bloom off for the A/B)",
                          experiment.scene.size());
            }
            if (!scenePath.empty()) {
                experiment.scene = loadScene(scenePath);
                experiment.editor.scene = &experiment.scene;
                log::info("Loaded scene '{}' ({} entities)", experiment.scene.name,
                          experiment.scene.size());
            }
            if (!modelPath.empty()) {
                // Import into the demo scene (or the --scene scene, if one
                // was loaded) at the origin. A failure throws like a failed
                // --scene load: caught below, logged as Fatal, exit 1.
                // Importer warnings are already logged by importModel; the
                // report line carries the counts.
                const ImportReport report = importModel(experiment.scene, modelPath);
                log::info("Imported model '{}' at the origin: {} entities, {} meshes, "
                          "{} materials, {} textures, {} warning(s)",
                          modelPath, report.entitiesCreated, report.meshes, report.materials,
                          report.textures, report.warnings.size());
            }
            log::info("Camera: WASD+QE move, hold Right Mouse to look, wheel dolly, Shift fast");
            log::info("Editor: Left click select, drag to move/rotate/scale (1/2/3), X/Y/Z axis, "
                      "F focus, C/V create cube/sphere, Ctrl+D duplicate, Delete removes, Ctrl+Z/Y undo/redo");
            log::info("View: Tab play/stop (snapshot), P pause/resume, G grid, F1 wireframe, F2 screenshot, H hierarchy+stats");
            log::info("Post: 4 cycle tone mapping (ACES/Reinhard/None), Shift+Left/Right exposure");
            log::info("Simulation: Space pause, N step, Up/Down speed, R reset, Esc quit");
            application.run(experiment);
        } // everything is destroyed here
    } catch (const std::exception& e) {
        log::error("Fatal: {}", e.what());
        return 1;
    }

    if (validationEnabled || validationMessages.errors.load() != 0 ||
        validationMessages.warnings.load() != 0) {
        log::info("Validation summary: {} error(s), {} warning(s)",
                  validationMessages.errors.load(), validationMessages.warnings.load());
    }
    if (validationMessages.errors.load() != 0) return 2;
    log::info("Clean shutdown");
    return 0;
}
