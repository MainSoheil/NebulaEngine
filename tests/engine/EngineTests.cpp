// Tests for scene, camera, meshes, editor logic and serialization.
// Everything here runs without a window or GPU.
#include "nebula/assets/ModelImporter.hpp"
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/editor/Gizmo.hpp"
#include "nebula/physics/Physics.hpp"
#include "nebula/physics/PhysicsScene.hpp"
#include "nebula/renderer/Frustum.hpp"
#include "nebula/renderer/Instancing.hpp"
#include "nebula/renderer/NBody.hpp"
#include "nebula/renderer/Particles.hpp"
#include "nebula/renderer/RenderMath.hpp"
#include "nebula/renderer/Texture.hpp"
#include "nebula/renderer/Validation.hpp"
#include "nebula/scene/Scene.hpp"
#include "nebula/scene/SceneSerializer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

using namespace nebula;

namespace {

int failures = 0;

#define CHECK(condition)                                                                     \
    do {                                                                                     \
        if (!(condition)) {                                                                  \
            std::cerr << __FILE__ << ':' << __LINE__ << ": failed: " #condition "\n";         \
            ++failures;                                                                      \
        }                                                                                    \
    } while (false)

bool near(float a, float b, float eps = 1e-4f) { return std::abs(a - b) < eps; }
bool nearVec(glm::vec3 a, glm::vec3 b, float eps = 1e-4f) {
    return near(a.x, b.x, eps) && near(a.y, b.y, eps) && near(a.z, b.z, eps);
}

void transformBasics() {
    Transform t;
    t.position = {1.0f, 2.0f, 3.0f};
    t.scale = {2.0f, 2.0f, 2.0f};
    const glm::vec3 p = glm::vec3{t.matrix() * glm::vec4{1.0f, 0.0f, 0.0f, 1.0f}};
    CHECK(nearVec(p, {3.0f, 2.0f, 3.0f}));

    t.setEulerDegrees({0.0f, 90.0f, 0.0f}); // yaw left: forward -Z becomes -X
    CHECK(nearVec(t.forward(), {-1.0f, 0.0f, 0.0f}, 1e-3f));
    const glm::vec3 euler = t.eulerDegrees();
    CHECK(near(euler.y, 90.0f, 0.1f));
}

void cameraBasics() {
    Camera camera;
    camera.transform.position = {0.0f, 0.0f, 5.0f};
    camera.lookAt({0.0f, 0.0f, 0.0f});
    CHECK(nearVec(camera.transform.forward(), {0.0f, 0.0f, -1.0f}, 1e-3f));
    const glm::vec4 clip = camera.projectionMatrix(1.0f) * camera.viewMatrix() *
                           glm::vec4{0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(near(clip.x / clip.w, 0.0f, 1e-3f));
    CHECK(clip.z / clip.w > 0.0f && clip.z / clip.w < 1.0f); // Vulkan depth range

    camera.rotate(0.0f, 500.0f); // pitch clamps instead of flipping
    CHECK(near(camera.pitchDegrees(), 89.0f));
    camera.projection = Projection::Orthographic;
    CHECK(camera.projectionMatrix(2.0f)[0][0] > 0.0f);
}

void primitiveGeometry() {
    const MeshPtr cube = makeCube();
    CHECK(cube->vertices.size() == 24);
    CHECK(cube->triangleCount() == 12);
    CHECK(nearVec(cube->bounds().min, {-0.5f, -0.5f, -0.5f}));
    CHECK(nearVec(cube->bounds().max, {0.5f, 0.5f, 0.5f}));

    const MeshPtr sphere = makeSphere(1.0f, 16, 8);
    CHECK(sphere->triangleCount() == 16u * 8u * 2u);
    for (const Vertex& v : sphere->vertices) CHECK(near(glm::length(v.position), 1.0f, 1e-3f));

    CHECK(makeCylinder()->triangleCount() > 0);
    CHECK(makeCone()->triangleCount() > 0);
    CHECK(makePlane()->triangleCount() == 2);
    CHECK(makeGrid()->topology == Topology::LineList);
    CHECK(makePrimitive("Cube") != nullptr);
    CHECK(makePrimitive("Teapot") == nullptr);

    MeshData custom{"Custom"};
    custom.vertices = {{{0.0f, 0.0f, 0.0f}}, {{1.0f, 0.0f, 0.0f}}, {{0.0f, 0.0f, -1.0f}}};
    custom.computeNormals();
    CHECK(nearVec(custom.vertices[0].normal, {0.0f, 1.0f, 0.0f}, 1e-3f));
}

void sceneHierarchy() {
    Scene scene;
    Entity& parent = scene.createPrimitive("Cube", {1.0f, 0.0f, 0.0f});
    Entity& child = scene.createPrimitive("Sphere", {0.0f, 2.0f, 0.0f});
    CHECK(scene.setParent(child.id, parent.id));
    CHECK(nearVec(scene.worldPosition(child.id), {1.0f, 2.0f, 0.0f}));
    CHECK(!scene.setParent(parent.id, child.id)); // would cycle
    CHECK(scene.childrenOf(parent.id).size() == 1);

    FrameData frame;
    scene.buildFrame(frame, 1.0f, true);
    CHECK(frame.items.size() == 2);

    CHECK(scene.destroy(parent.id)); // child goes with it
    CHECK(scene.size() == 0);
}

void lightsReachFrame() {
    Scene scene;
    Light point;
    point.type = LightType::Point;
    scene.createLight("Lamp", point, {1.0f, 2.0f, 3.0f});
    FrameData frame;
    scene.buildFrame(frame, 1.0f, true);
    CHECK(frame.lights.size() == 1);
    CHECK(nearVec(frame.lights[0].position, {1.0f, 2.0f, 3.0f}));
}

void frustumCulling() {
    Camera camera;
    camera.transform.position = {0.0f, 0.0f, 0.0f};
    camera.lookAt({0.0f, 0.0f, -1.0f});
    const Frustum frustum{camera.projectionMatrix(1.0f) * camera.viewMatrix()};
    CHECK(frustum.intersectsSphere({0.0f, 0.0f, -5.0f}, 1.0f));   // in front
    CHECK(!frustum.intersectsSphere({0.0f, 0.0f, 5.0f}, 1.0f));   // behind
    CHECK(!frustum.intersectsSphere({50.0f, 0.0f, -5.0f}, 1.0f)); // far to the side
}

void editorOperations() {
    Scene scene;
    scene.camera.transform.position = {0.0f, 0.0f, 8.0f};
    scene.camera.lookAt({0.0f, 0.0f, 0.0f});
    Entity& cube = scene.createPrimitive("Cube", {0.0f, 0.0f, 0.0f});

    Editor editor;
    editor.scene = &scene;
    CHECK(editor.pick({0.0f, 0.0f}, 1.0f) == cube.id); // centre of screen
    CHECK(!editor.pick({0.95f, 0.95f}, 1.0f).has_value());

    editor.select(cube.id);
    editor.gizmoAxis = GizmoAxis::X;
    editor.nudgeSelected({1.0f, 5.0f, 5.0f}); // axis constraint keeps only X
    CHECK(nearVec(cube.transform.position, {1.0f, 0.0f, 0.0f}));

    editor.snapEnabled = true;
    editor.snapStep = 0.5f;
    editor.setSelectedPosition({1.24f, 0.0f, 0.0f});
    CHECK(near(cube.transform.position.x, 1.0f));
    editor.snapEnabled = false;

    Entity* copy = editor.duplicateSelected();
    CHECK(copy != nullptr && scene.size() == 2);
    CHECK(editor.deleteSelected());
    CHECK(scene.size() == 1);
    CHECK(!editor.hierarchyLines().empty());
}


void editPlayIsolation() {
    Scene scene;
    Entity& cube = scene.createPrimitive("Cube", {1.0f, 2.0f, 3.0f});
    cube.material.albedo = {1.0f, 0.0f, 0.0f, 1.0f};
    Entity& child = scene.createPrimitive("Sphere", {0.0f, 1.0f, 0.0f});
    CHECK(scene.setParent(child.id, cube.id));
    const EntityId cubeId = cube.id;
    const std::size_t authoredVertices = cube.mesh->vertices.size();

    Editor editor;
    editor.scene = &scene;
    editor.select(cubeId);
    CHECK(editor.activeScene() == &scene);
    CHECK(editor.play());
    CHECK(!editor.play()); // already playing
    Scene* runtime = editor.activeScene();
    CHECK(runtime != nullptr && runtime != &scene);
    CHECK(runtime->size() == scene.size());

    // Simulate aggressively: move, recolour, edit vertices, spawn, delete.
    Entity* runtimeCube = runtime->find(cubeId);
    CHECK(runtimeCube != nullptr);
    runtimeCube->transform.position = {99.0f, 99.0f, 99.0f};
    runtimeCube->material.albedo = {0.0f, 1.0f, 0.0f, 1.0f};
    runtimeCube->mesh->vertices.clear();
    runtimeCube->mesh->touch();
    runtime->createPrimitive("Cone", {5.0f, 0.0f, 0.0f});
    CHECK(runtime->destroy(child.id));
    runtime->camera.transform.position = {42.0f, 0.0f, 0.0f};

    // Authored scene is untouched in every respect.
    CHECK(scene.size() == 2);
    CHECK(nearVec(scene.find(cubeId)->transform.position, {1.0f, 2.0f, 3.0f}));
    CHECK(near(scene.find(cubeId)->material.albedo.r, 1.0f));
    CHECK(scene.find(cubeId)->mesh->vertices.size() == authoredVertices);
    CHECK(scene.find(child.id) != nullptr);
    CHECK(!near(scene.camera.transform.position.x, 42.0f));

    // Editor mutations are refused during play and pause.
    CHECK(editor.createPrimitive("Cube") == nullptr);
    CHECK(!editor.deleteSelected());
    CHECK(!editor.renameSelected("Nope"));
    editor.setSelectedPosition({7.0f, 7.0f, 7.0f});
    CHECK(nearVec(scene.find(cubeId)->transform.position, {1.0f, 2.0f, 3.0f}));

    CHECK(editor.pause());
    CHECK(editor.isPaused());
    editor.requestStep();
    CHECK(editor.consumeStepRequest());
    CHECK(!editor.consumeStepRequest());
    CHECK(editor.resume());
    CHECK(editor.isPlaying());

    CHECK(editor.stop());
    CHECK(editor.runtime == RuntimeState::Editing);
    CHECK(editor.activeScene() == &scene);
    CHECK(editor.selected == cubeId); // selection survives
    CHECK(scene.size() == 2);
    CHECK(nearVec(scene.find(cubeId)->transform.position, {1.0f, 2.0f, 3.0f}));

    // Editing works again after stop, and a second play snapshots afresh.
    editor.setSelectedPosition({2.0f, 2.0f, 3.0f});
    CHECK(nearVec(scene.find(cubeId)->transform.position, {2.0f, 2.0f, 3.0f}));
    CHECK(editor.play());
    CHECK(nearVec(editor.activeScene()->find(cubeId)->transform.position, {2.0f, 2.0f, 3.0f}));
    CHECK(editor.stop());
}

void serializationRoundTrip() {
    Scene scene;
    scene.name = "Round Trip";
    scene.camera.transform.position = {1.0f, 2.0f, 3.0f};
    Entity& cube = scene.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
    cube.material.albedo = {1.0f, 0.0f, 0.0f, 1.0f};
    cube.material.roughness = 0.25f;
    Entity& child = scene.createPrimitive("Sphere", {0.0f, 1.0f, 0.0f});
    CHECK(scene.setParent(child.id, cube.id));
    Light sun;
    sun.intensity = 3.0f;
    scene.createLight("Sun", sun, {0.0f, 5.0f, 0.0f});

    const Scene loaded = deserializeScene(serializeScene(scene));
    CHECK(loaded.name == "Round Trip");
    CHECK(loaded.size() == 3);
    CHECK(nearVec(loaded.camera.transform.position, {1.0f, 2.0f, 3.0f}, 1e-3f));
    const Entity* loadedCube = nullptr;
    for (const Entity& entity : loaded.entities())
        if (entity.name == "Cube") loadedCube = &entity;
    CHECK(loadedCube != nullptr);
    if (loadedCube) {
        CHECK(loadedCube->mesh && loadedCube->mesh->name == "Cube");
        CHECK(near(loadedCube->material.roughness, 0.25f, 1e-3f));
        CHECK(nearVec(scene.worldPosition(child.id), {0.0f, 1.5f, 0.0f}));
    }

    bool threw = false;
    try {
        (void)deserializeScene("entity \"X\" position a b c\n");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}


void textureBasics() {
    const TexturePtr checker = makeCheckerTexture("Checker", 64, 4, {1.0f, 0.0f, 0.0f, 1.0f},
                                                  {0.0f, 0.0f, 1.0f, 1.0f},
                                                  TextureColorSpace::Srgb);
    CHECK(checker->valid());
    CHECK(checker->width == 64 && checker->height == 64);
    CHECK(checker->pixels.size() == 64u * 64u * 4u);
    CHECK(checker->pixels[0] == 255 && checker->pixels[2] == 0); // red cell
    const std::size_t blueCell = (0 * 64 + 16) * 4;
    CHECK(checker->pixels[blueCell + 2] == 255); // blue cell

    const TexturePtr noise =
        makeNoiseTexture("Noise", 64, 42, 0.2f, 0.8f, TextureColorSpace::Linear);
    CHECK(noise->valid());
    bool varied = false;
    for (std::size_t i = 4; i < noise->pixels.size(); i += 4)
        if (noise->pixels[i] != noise->pixels[0]) varied = true;
    CHECK(varied);
    // Deterministic: same seed, same pixels.
    const TexturePtr noiseAgain =
        makeNoiseTexture("Noise2", 64, 42, 0.2f, 0.8f, TextureColorSpace::Linear);
    CHECK(noise->pixels == noiseAgain->pixels);

    const TexturePtr normal = makeBumpNormalTexture("Bumps", 64, 4.0f, 1.0f);
    CHECK(normal->colorSpace == TextureColorSpace::Linear);
    // Encoded normals are unit vectors: decode a few and check length.
    for (std::size_t i = 0; i + 2 < normal->pixels.size(); i += 4 * 97) {
        const glm::vec3 n{normal->pixels[i] / 255.0f * 2.0f - 1.0f,
                          normal->pixels[i + 1] / 255.0f * 2.0f - 1.0f,
                          normal->pixels[i + 2] / 255.0f * 2.0f - 1.0f};
        CHECK(near(glm::length(n), 1.0f, 0.02f));
        CHECK(n.z > 0.0f);
    }

    // Descriptor round-trip: source rebuilds an identical texture.
    const TexturePtr rebuilt = resolveTextureSource(checker->source, TextureColorSpace::Srgb);
    CHECK(rebuilt->pixels == checker->pixels);
    CHECK(rebuilt->id() != checker->id());

    // Clone: fresh id, independent pixels.
    TexturePtr cloned = checker->clone();
    CHECK(cloned->id() != checker->id());
    cloned->pixels[0] = 0;
    CHECK(checker->pixels[0] == 255);

    // Invalid data is rejected loudly.
    TextureData broken{"Broken"};
    broken.width = 4;
    broken.height = 4;
    broken.pixels.assign(10, 0);
    bool threw = false;
    try {
        broken.validate();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // Missing file throws with a reason instead of returning garbage.
    threw = false;
    try {
        (void)loadTexture("definitely-not-a-real-file.png", TextureColorSpace::Srgb);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void materialTextureSerialization() {
    Scene scene;
    Entity& cube = scene.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
    cube.material.baseColorMap = makeCheckerTexture(
        "Albedo", 32, 2, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f},
        TextureColorSpace::Srgb);
    cube.material.normalMap = makeBumpNormalTexture("Normal", 32, 2.0f, 0.5f);
    cube.material.roughnessMap =
        makeNoiseTexture("Rough", 32, 3, 0.1f, 0.9f, TextureColorSpace::Linear);
    cube.material.uvScale = {2.0f, 3.0f};
    cube.material.normalScale = 0.5f;
    cube.material.aoStrength = 0.25f;

    const Scene loaded = deserializeScene(serializeScene(scene));
    const Entity* loadedCube = nullptr;
    for (const Entity& entity : loaded.entities())
        if (entity.name == "Cube") loadedCube = &entity;
    CHECK(loadedCube != nullptr);
    if (loadedCube) {
        const Material& m = loadedCube->material;
        CHECK(m.baseColorMap && m.baseColorMap->colorSpace == TextureColorSpace::Srgb);
        CHECK(m.normalMap && m.normalMap->colorSpace == TextureColorSpace::Linear);
        CHECK(m.roughnessMap && m.roughnessMap->colorSpace == TextureColorSpace::Linear);
        CHECK(m.baseColorMap && m.baseColorMap->pixels == cube.material.baseColorMap->pixels);
        CHECK(near(m.uvScale.x, 2.0f, 1e-3f) && near(m.uvScale.y, 3.0f, 1e-3f));
        CHECK(near(m.normalScale, 0.5f, 1e-3f));
        CHECK(near(m.aoStrength, 0.25f, 1e-3f));
        CHECK(m.hasAnyMap());
    }

    // A missing texture file warns and keeps the scene (fallback material).
    const Scene missing = deserializeScene(
        "nebula-scene 1\nentity \"Cube\" mesh Cube baseColorMap \"no-such-texture.png\"\n");
    CHECK(missing.size() == 1);
    CHECK(missing.entities().front().material.baseColorMap == nullptr);
}

void logHistory() {
    log::clearHistory();
    log::info("hello {}", 42);
    log::warn("careful");
    const auto entries = log::history();
    CHECK(entries.size() == 2);
    CHECK(entries[0].message == "hello 42");
    CHECK(entries[0].timestamp.size() == 8); // HH:MM:SS for the editor console
    CHECK(entries[1].sequence > entries[0].sequence);
    CHECK(log::countAtLeast(log::Level::Warning) == 1);
    log::clearHistory();
}

void gizmoMaths() {
    using namespace gizmo;
    const glm::quat identity{1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(nearVec(axisDirection(GizmoAxis::X, identity, GizmoSpace::World), {1, 0, 0}));
    // Local X of an entity yawed 90 degrees points along world -Z.
    Transform yawed;
    yawed.setEulerDegrees({0.0f, 90.0f, 0.0f});
    CHECK(nearVec(axisDirection(GizmoAxis::X, yawed.rotation, GizmoSpace::Local),
                  {0, 0, -1}, 1e-3f));
    CHECK(nearVec(axisDirection(GizmoAxis::X, yawed.rotation, GizmoSpace::World), {1, 0, 0}));

    CHECK(near(snapValue(1.13f, 0.25f), 1.25f));
    CHECK(near(snapValue(1.13f, 0.0f), 1.13f));

    // Camera looking down -Z: world X is screen-right, world Y is screen-up
    // (negative screen y), world Z points at the camera and cannot be dragged.
    const glm::vec3 right{1, 0, 0};
    const glm::vec3 up{0, 1, 0};
    CHECK(nearVec(glm::vec3{screenDirection({1, 0, 0}, right, up), 0}, {1, 0, 0}));
    CHECK(near(screenDirection({0, 1, 0}, right, up).y, -1.0f));
    const auto amount = dragAmount({100.0f, 0.0f}, screenDirection({1, 0, 0}, right, up), 0.01f);
    CHECK(amount && near(*amount, 1.0f));
    CHECK(!dragAmount({100.0f, 0.0f}, screenDirection({0, 0, 1}, right, up), 0.01f));

    // Hit-testing picks the nearest handle within the threshold only.
    const std::array<glm::vec2, 3> ends{glm::vec2{100, 0}, glm::vec2{0, -100}, glm::vec2{-70, 70}};
    CHECK(hitTestAxis({50, 3}, {0, 0}, ends, 8.0f) == GizmoAxis::X);
    CHECK(hitTestAxis({2, -50}, {0, 0}, ends, 8.0f) == GizmoAxis::Y);
    CHECK(hitTestAxis({50, 50}, {0, 0}, ends, 8.0f) == GizmoAxis::None);
    CHECK(near(distancePointToSegment({50, 10}, {0, 0}, {100, 0}), 10.0f));

    // World translation snaps the resulting coordinate onto the grid.
    const glm::vec3 moved = applyTranslation({0.1f, 0, 0}, GizmoAxis::X, 0.3f, identity,
                                             GizmoSpace::World, 0.25f);
    CHECK(near(moved.x, 0.5f));
    // Local translation follows the entity rotation and snaps distance.
    const glm::vec3 localMoved = applyTranslation({0, 0, 0}, GizmoAxis::X, 1.13f,
                                                  yawed.rotation, GizmoSpace::Local, 0.25f);
    CHECK(nearVec(localMoved, {0, 0, -1.25f}, 1e-3f));

    // Rotation snapping: 20 degrees with a 15-degree step lands on 15.
    const glm::quat rotated = applyRotation(identity, GizmoAxis::Y, 20.0f, GizmoSpace::World, 15.0f);
    Transform check;
    check.rotation = rotated;
    CHECK(near(check.eulerDegrees().y, 15.0f, 0.1f));

    // Scale: one axis only, snapped, never below the floor.
    const glm::vec3 scaled = applyScale({1, 2, 1}, GizmoAxis::Y, 1.13f, 0.1f);
    CHECK(nearVec(scaled, {1, 2.3f, 1}, 1e-3f));
    CHECK(applyScale({1, 1, 1}, GizmoAxis::None, 0.0f, 0.0f).x >= 0.001f);
}

void undoRedo() {
    Scene scene;
    Editor editor;
    editor.scene = &scene;
    Entity* cube = editor.createPrimitive("Cube");
    CHECK(cube != nullptr);
    const EntityId cubeId = cube->id;
    CHECK(editor.canUndo());
    CHECK(editor.undo()); // un-create
    CHECK(scene.size() == 0);
    CHECK(editor.redo());
    CHECK(scene.size() == 1);
    CHECK(scene.find(cubeId) != nullptr); // ids survive undo/redo

    // Transform, material, rename, reparent, delete all undo cleanly.
    editor.select(cubeId);
    editor.setSelectedPosition({3, 0, 0});
    CHECK(near(scene.find(cubeId)->transform.position.x, 3.0f));
    CHECK(editor.undo());
    CHECK(!near(scene.find(cubeId)->transform.position.x, 3.0f));
    CHECK(editor.redo());
    CHECK(near(scene.find(cubeId)->transform.position.x, 3.0f));

    Material material = scene.find(cubeId)->material;
    material.roughness = 0.11f;
    editor.setMaterial(cubeId, material);
    CHECK(near(scene.find(cubeId)->material.roughness, 0.11f));
    CHECK(editor.undo());
    CHECK(!near(scene.find(cubeId)->material.roughness, 0.11f));

    CHECK(editor.renameEntity(cubeId, "Hero Cube"));
    CHECK(scene.find(cubeId)->name == "Hero Cube");
    CHECK(editor.undo());
    CHECK(scene.find(cubeId)->name != "Hero Cube");

    Entity* parent = editor.createEntity("Parent");
    const EntityId parentId = parent->id;
    CHECK(editor.reparent(cubeId, parentId));
    CHECK(scene.find(cubeId)->parent == parentId);
    CHECK(!editor.reparent(parentId, cubeId)); // cycle refused, no history entry
    CHECK(editor.undo());                      // undoes the reparent, not the refusal
    CHECK(scene.find(cubeId)->parent == kNoEntity);
    CHECK(editor.redo());
    CHECK(scene.find(cubeId)->parent == parentId);

    // Deleting a parent deletes the subtree; undo restores both.
    CHECK(editor.deleteEntity(parentId));
    CHECK(scene.size() == 0);
    CHECK(editor.undo());
    CHECK(scene.size() == 2);
    CHECK(scene.find(cubeId) != nullptr && scene.find(parentId) != nullptr);

    // A new edit clears the redo stack.
    CHECK(editor.undo()); // undo reparent again
    CHECK(editor.canRedo());
    editor.createPrimitive("Sphere");
    CHECK(!editor.canRedo());

    // Transactions coalesce a drag into one undo step.
    const EntityId sphereId = editor.selected;
    editor.beginTransaction("Drag sphere");
    for (int i = 1; i <= 10; ++i) editor.setSelectedPosition({static_cast<float>(i), 0, 0});
    editor.endTransaction();
    CHECK(near(scene.find(sphereId)->transform.position.x, 10.0f));
    CHECK(editor.undoLabel() == "Drag sphere");
    CHECK(editor.undo());
    CHECK(!near(scene.find(sphereId)->transform.position.x, 10.0f));

    // Undo is refused while playing; authored scene stays put.
    CHECK(editor.play());
    CHECK(!editor.undo());
    CHECK(editor.stop());
    editor.clearHistory();
    CHECK(!editor.canUndo() && !editor.canRedo());
}

void gizmoDragSession() {
    Scene scene;
    Editor editor;
    editor.scene = &scene;
    Entity* cube = editor.createPrimitive("Cube");
    cube->transform.position = {0, 0, 0};
    const EntityId cubeId = cube->id; // undo replaces the scene; never keep the pointer
    editor.select(cubeId);
    editor.clearHistory();
    editor.snapEnabled = true;
    editor.snapStep = 0.25f;
    editor.gizmoMode = GizmoMode::Translate;
    // Camera looking down -Z, 0.01 world units per pixel: a 130px drag
    // along X is 1.3m, snapped to 1.25m, as ONE undo step.
    CHECK(editor.beginGizmoDrag(GizmoAxis::X));
    editor.applyGizmoDrag({60, 0}, {1, 0, 0}, {0, 1, 0}, 0.01f);
    editor.applyGizmoDrag({130, 0}, {1, 0, 0}, {0, 1, 0}, 0.01f);
    editor.endGizmoDrag();
    CHECK(near(scene.find(cubeId)->transform.position.x, 1.25f));
    CHECK(editor.undo());
    CHECK(near(scene.find(cubeId)->transform.position.x, 0.0f));
    CHECK(editor.redo());
    CHECK(near(scene.find(cubeId)->transform.position.x, 1.25f));

    // Local-space drag follows the entity rotation.
    editor.snapEnabled = false;
    scene.find(cubeId)->transform.setEulerDegrees({0, 90, 0});
    scene.find(cubeId)->transform.position = {0, 0, 0};
    editor.gizmoSpace = GizmoSpace::Local;
    CHECK(editor.beginGizmoDrag(GizmoAxis::X));
    editor.applyGizmoDrag({100, 0}, {1, 0, 0}, {0, 1, 0}, 0.01f);
    editor.endGizmoDrag();
    // Local X points along world -Z, which is screen-invisible from this
    // camera, so the drag is a no-op rather than a wrong-axis move.
    CHECK(nearVec(scene.find(cubeId)->transform.position, {0, 0, 0}, 1e-3f));
}

void shadowCameraFit() {
    using namespace renderMath;
    const glm::vec3 boundsMin{-5.0f, 0.0f, -3.0f};
    const glm::vec3 boundsMax{4.0f, 6.0f, 7.0f};
    const float radius = glm::length(boundsMax - boundsMin) * 0.5f;

    const auto cornersInside = [&](const DirectionalShadowCamera& camera) {
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 point{(corner & 1) ? boundsMax.x : boundsMin.x,
                                  (corner & 2) ? boundsMax.y : boundsMin.y,
                                  (corner & 4) ? boundsMax.z : boundsMin.z};
            const glm::vec4 clip = camera.viewProjection * glm::vec4{point, 1.0f};
            const glm::vec3 ndc = glm::vec3{clip} / clip.w;
            CHECK(std::abs(ndc.x) <= 1.0f + 1e-4f);
            CHECK(std::abs(ndc.y) <= 1.0f + 1e-4f);
            CHECK(ndc.z >= -1e-4f && ndc.z <= 1.0f + 1e-4f); // Vulkan depth [0, 1]
        }
    };

    // Auto-fit contains every corner, for a typical sun, a straight-down
    // sun (degenerate up hint), a horizontal light and a shallow one.
    for (const glm::vec3 direction : {glm::vec3{-0.45f, -1.0f, -0.35f},
                                      glm::vec3{0.0f, -1.0f, 0.0f}, glm::vec3{1.0f, 0.0f, 0.0f},
                                      glm::vec3{0.2f, -0.1f, 1.0f}, glm::vec3{0.0f, 0.0f, 0.0f}}) {
        const DirectionalShadowCamera camera =
            fitDirectionalShadowCamera(direction, boundsMin, boundsMax, 0.0f);
        cornersInside(camera);
        CHECK(camera.extent > 0.0f && camera.extent <= radius + 1e-4f); // tight, not sphere
        CHECK(camera.nearPlane > 0.0f && camera.farPlane > camera.nearPlane);
        // viewProjection really is projection * view.
        const glm::vec4 viaParts =
            camera.projection * (camera.view * glm::vec4{1.0f, 2.0f, 3.0f, 1.0f});
        const glm::vec4 viaCombined = camera.viewProjection * glm::vec4{1.0f, 2.0f, 3.0f, 1.0f};
        CHECK(near(viaParts.x, viaCombined.x, 1e-3f) && near(viaParts.z, viaCombined.z, 1e-3f));
    }

    // Extent override is respected verbatim, large or small: it is not
    // silently expanded to fit (that would defeat the texel-density knob).
    const DirectionalShadowCamera wide =
        fitDirectionalShadowCamera({0.0f, -1.0f, 0.0f}, boundsMin, boundsMax, 25.0f);
    CHECK(near(wide.extent, 25.0f));
    CHECK(near(wide.projection[0][0], 1.0f / 25.0f, 1e-6f));
    CHECK(near(wide.projection[1][1], 1.0f / 25.0f, 1e-6f));
    cornersInside(wide);
    const DirectionalShadowCamera tight =
        fitDirectionalShadowCamera({0.0f, -1.0f, 0.0f}, boundsMin, boundsMax, 0.5f);
    CHECK(near(tight.extent, 0.5f));
    bool anyOutside = false;
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 point{(corner & 1) ? boundsMax.x : boundsMin.x,
                              (corner & 2) ? boundsMax.y : boundsMin.y,
                              (corner & 4) ? boundsMax.z : boundsMin.z};
        const glm::vec4 clip = tight.viewProjection * glm::vec4{point, 1.0f};
        if (std::abs(clip.x) > 1.0f || std::abs(clip.y) > 1.0f) anyOutside = true;
    }
    CHECK(anyOutside);

    // Degenerate point bounds still produce a finite, usable camera.
    const DirectionalShadowCamera point =
        fitDirectionalShadowCamera({-1.0f, -1.0f, 0.0f}, {1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f},
                                   0.0f);
    const glm::vec4 clip = point.viewProjection * glm::vec4{1.0f, 2.0f, 3.0f, 1.0f};
    CHECK(std::isfinite(clip.x) && std::isfinite(clip.y) && std::isfinite(clip.z));
    CHECK(std::abs(clip.x) <= 1.0f && std::abs(clip.y) <= 1.0f);
    CHECK(clip.z >= 0.0f && clip.z <= 1.0f);

    // UV mapping matches the negative-viewport-height convention: NDC +Y
    // is the top row of the shadow map (v = 0).
    CHECK(nearVec(clipToShadowUv({1.0f, 1.0f, 0.5f}), {1.0f, 0.0f, 0.5f}));
    CHECK(nearVec(clipToShadowUv({-1.0f, -1.0f, 0.0f}), {0.0f, 1.0f, 0.0f}));
    CHECK(nearVec(clipToShadowUv({0.0f, 0.0f, 0.25f}), {0.5f, 0.5f, 0.25f}));
}


void spotAndPointShadowCameras() {
    using namespace renderMath;
    const auto ndcOf = [](const glm::mat4& vp, glm::vec3 point) {
        const glm::vec4 clip = vp * glm::vec4{point, 1.0f};
        return glm::vec3{clip} / clip.w;
    };
    // Spot: a point on the cone axis lands at the map centre, a point on
    // the outer-cone rim lands at the map edge, behind the light is
    // behind the camera (w < 0), depth is Vulkan [0, 1] and monotonic.
    const glm::vec3 pos{1.0f, 4.0f, 2.0f};
    const glm::vec3 dir = glm::normalize(glm::vec3{0.2f, -1.0f, 0.1f});
    const SpotShadowCamera spot = fitSpotShadowCamera(pos, dir, 35.0f, 20.0f);
    CHECK(near(spot.fovYDegrees, 70.0f));
    CHECK(near(spot.farPlane, 20.0f));
    CHECK(spot.nearPlane > 0.0f && spot.nearPlane < spot.farPlane);
    const glm::vec3 centre = ndcOf(spot.viewProjection, pos + dir * 5.0f);
    CHECK(near(centre.x, 0.0f, 1e-4f) && near(centre.y, 0.0f, 1e-4f));
    CHECK(centre.z > 0.0f && centre.z < 1.0f);
    // Rim point: rotate the axis by the outer angle around any
    // perpendicular; its NDC radius must be ~1 (on the frustum edge).
    const glm::vec3 perp = glm::normalize(glm::cross(dir, glm::vec3{1.0f, 0.0f, 0.0f}));
    const glm::vec3 rimDir = glm::normalize(
        dir * std::cos(glm::radians(35.0f)) + perp * std::sin(glm::radians(35.0f)));
    const glm::vec3 rim = ndcOf(spot.viewProjection, pos + rimDir * 5.0f);
    CHECK(near(glm::length(glm::vec2{rim.x, rim.y}), 1.0f, 1e-3f));
    const glm::vec4 behind = spot.viewProjection * glm::vec4{pos - dir * 5.0f, 1.0f};
    CHECK(behind.w < 0.0f);
    const float nearDepth = ndcOf(spot.viewProjection, pos + dir * spot.nearPlane).z;
    const float farDepth = ndcOf(spot.viewProjection, pos + dir * spot.farPlane).z;
    CHECK(near(nearDepth, 0.0f, 1e-4f));
    CHECK(near(farDepth, 1.0f, 1e-4f));
    // Straight-down spot (degenerate up hint) and clamped wide cone.
    const SpotShadowCamera down =
        fitSpotShadowCamera({0.0f, 5.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, 40.0f, 10.0f);
    const glm::vec3 downCentre = ndcOf(down.viewProjection, {0.0f, 0.0f, 0.0f});
    CHECK(near(downCentre.x, 0.0f, 1e-4f) && near(downCentre.y, 0.0f, 1e-4f));
    CHECK(near(fitSpotShadowCamera(pos, dir, 120.0f, 20.0f).fovYDegrees, 170.0f));
    CHECK(near(fitSpotShadowCamera(pos, dir, 0.0f, 20.0f).fovYDegrees, 1.0f));
    // Zero direction / tiny range stay finite and usable.
    const SpotShadowCamera degenerate = fitSpotShadowCamera(pos, {0.0f, 0.0f, 0.0f}, 30.0f, 0.0f);
    CHECK(degenerate.nearPlane < degenerate.farPlane);
    CHECK(std::isfinite(ndcOf(degenerate.viewProjection, pos + glm::vec3{0.0f, -1.0f, 0.0f}).z));

    // Point cube: each face centre direction projects to the face
    // centre, face-edge directions land on the shared edge (NDC radius
    // component ~1), and the six faces agree on depth at equal distance.
    const glm::vec3 lightPos{0.5f, 2.0f, -1.0f};
    const PointShadowCamera point = fitPointShadowCamera(lightPos, 15.0f);
    CHECK(near(point.farPlane, 15.0f));
    for (int face = 0; face < 6; ++face) {
        const glm::vec3 faceDir = pointShadowFaceDirection(face);
        const glm::vec3 c = ndcOf(point.viewProjection[face], lightPos + faceDir * 3.0f);
        CHECK(near(c.x, 0.0f, 1e-4f) && near(c.y, 0.0f, 1e-4f));
        CHECK(near(c.z, pointShadowDepth(3.0f, point.nearPlane, point.farPlane), 1e-4f));
        // A direction 45 degrees toward the face's up hint is on the
        // edge of the face toward that hint: NDC y = +1, x still
        // centred. This pins the up-hint table: get a hint wrong and
        // the rendered face is rotated vs samplerCube (cube faces
        // render with a positive-height viewport, unlike the mesh
        // pass -- see RendererImpl recordShadowInstance).
        const glm::vec3 edgeDir =
            glm::normalize(faceDir + pointShadowFaceUp(face));
        const glm::vec3 e = ndcOf(point.viewProjection[face], lightPos + edgeDir * 3.0f);
        CHECK(near(e.x, 0.0f, 1e-3f));
        CHECK(near(e.y, 1.0f, 1e-3f));
    }
    // Planar vs radial depth: an off-axis point stores depth from its
    // major-axis component, not its radial distance. The mesh shader's
    // receiver depth must use the same planar value or everything
    // off-axis self-shadows (found by rendering, M10).
    {
        const glm::vec3 offAxis{2.0f, 1.0f, -0.5f}; // +X face, radial 2.29
        const glm::vec3 n = ndcOf(point.viewProjection[0], lightPos + offAxis);
        CHECK(near(n.z, pointShadowDepth(2.0f, point.nearPlane, point.farPlane), 1e-4f));
        CHECK(!near(n.z,
                    pointShadowDepth(glm::length(offAxis), point.nearPlane, point.farPlane),
                    1e-4f));
    }
    // Depth curve anchors + monotonicity.
    CHECK(near(pointShadowDepth(point.nearPlane, point.nearPlane, point.farPlane), 0.0f, 1e-5f));
    CHECK(near(pointShadowDepth(point.farPlane, point.nearPlane, point.farPlane), 1.0f, 1e-5f));
    CHECK(pointShadowDepth(1.0f, 0.1f, 20.0f) < pointShadowDepth(2.0f, 0.1f, 20.0f));
    CHECK(pointShadowDepth(2.0f, 0.1f, 20.0f) < pointShadowDepth(10.0f, 0.1f, 20.0f));
}

void shadowSlotSelection() {
    using namespace renderMath;
    const auto caster = [](LightType type) {
        Light light;
        light.type = type;
        light.castShadow = true;
        return light;
    };
    // First-come per type, caps 1 directional / 4 spot / 2 point.
    std::vector<Light> lights;
    lights.push_back(caster(LightType::Spot));        // spot slot 0 -> code 2
    lights.push_back(caster(LightType::Directional)); // code 1
    lights.push_back(caster(LightType::Point));       // point slot 0 -> code 6
    lights.push_back(caster(LightType::Directional)); // dropped (cap 1)
    lights.push_back(caster(LightType::Point));       // point slot 1 -> code 7
    lights.push_back(caster(LightType::Point));       // dropped (cap 2)
    Light off = caster(LightType::Spot);
    off.castShadow = false;
    lights.push_back(off);                            // unshadowed, no slot used
    lights.push_back(caster(LightType::Spot));        // spot slot 1 -> code 3
    const ShadowSlotAssignment a = assignShadowSlots(lights);
    CHECK(a.code[0] == 2 && a.code[1] == 1 && a.code[2] == 6 && a.code[3] == 0);
    CHECK(a.code[4] == 7 && a.code[5] == 0 && a.code[6] == 0 && a.code[7] == 3);
    CHECK(a.directional == 1 && a.spot == 2 && a.point == 2 && a.dropped == 2);
    // Spot cap: five spot casters, the fifth drops.
    std::vector<Light> spots(5, caster(LightType::Spot));
    const ShadowSlotAssignment b = assignShadowSlots(spots);
    CHECK(b.spot == kMaxSpotShadowLights && b.dropped == 1 && b.code[4] == 0);
    // Empty / no casters.
    const ShadowSlotAssignment c = assignShadowSlots({});
    CHECK(c.directional == 0 && c.spot == 0 && c.point == 0 && c.dropped == 0);
}

void postSettingsValidation() {
    using namespace renderMath;
    // MSAA normalisation + clamp to a supported mask (bit s = s samples).
    const std::uint32_t mask124 = (1u << 1) | (1u << 2) | (1u << 4);
    CHECK(clampMsaaSamples(4, mask124) == 4);
    CHECK(clampMsaaSamples(8, mask124) == 4);  // unsupported -> step down
    CHECK(clampMsaaSamples(3, mask124) == 2);  // round down to power of two
    CHECK(clampMsaaSamples(1, mask124) == 1);
    CHECK(clampMsaaSamples(0, mask124) == 1);
    CHECK(clampMsaaSamples(-4, mask124) == 1);
    CHECK(clampMsaaSamples(64, mask124) == 4);
    CHECK(clampMsaaSamples(8, (1u << 1)) == 1); // no MSAA support at all
    CHECK(clampMsaaSamples(8, 0) == 1);         // empty mask still yields 1

    // Sanitised post settings: NaNs become defaults, ranges clamp.
    PostSettings bad;
    bad.exposure = std::numeric_limits<float>::quiet_NaN();
    bad.msaaSamples = 7;
    bad.bloomThreshold = -2.0f;
    bad.bloomSoftKnee = 5.0f;
    bad.bloomIntensity = std::numeric_limits<float>::infinity();
    bad.bloomRadius = 0.0f;
    const PostSettings clean = bad.sanitized();
    CHECK(near(clean.exposure, 1.0f));
    CHECK(clean.msaaSamples == 4);
    CHECK(near(clean.bloomThreshold, 0.0f));
    CHECK(near(clean.bloomSoftKnee, 1.0f));
    CHECK(near(clean.bloomIntensity, 0.35f));
    CHECK(near(clean.bloomRadius, 0.25f));
    PostSettings good;
    good.msaaSamples = 8;
    CHECK(good.sanitized().msaaSamples == 8);
    good.msaaSamples = 0;
    CHECK(good.sanitized().msaaSamples == 1);

    // Bloom soft threshold: 0 well below, 1 well above, 0.5 at the
    // threshold, monotonic between; zero threshold blooms everything.
    CHECK(near(bloomWeight(0.0f, 1.0f, 0.5f), 0.0f));
    CHECK(near(bloomWeight(0.5f, 1.0f, 0.5f), 0.0f, 1e-4f));
    CHECK(near(bloomWeight(1.0f, 1.0f, 0.5f), 0.5f, 1e-4f));
    CHECK(near(bloomWeight(1.5f, 1.0f, 0.5f), 1.0f, 1e-4f));
    CHECK(bloomWeight(0.8f, 1.0f, 0.5f) < bloomWeight(1.2f, 1.0f, 0.5f));
    CHECK(bloomWeight(0.1f, 0.0f, 0.5f) > 0.99f);
    // Exposure-aware: the same HDR pixel blooms at exposure 4 and not
    // at exposure 0.25, with the threshold fixed at 1.
    const glm::vec3 dim = bloomContribution({0.5f, 0.5f, 0.5f}, 0.25f, 1.0f, 0.5f);
    const glm::vec3 bright = bloomContribution({0.5f, 0.5f, 0.5f}, 4.0f, 1.0f, 0.5f);
    CHECK(nearVec(dim, {0.0f, 0.0f, 0.0f}, 1e-4f));
    CHECK(nearVec(bright, {2.0f, 2.0f, 2.0f}, 1e-3f));
    // Negatives clamp instead of producing negative glow.
    CHECK(nearVec(bloomContribution({-3.0f, -1.0f, 0.0f}, 1.0f, 1.0f, 0.5f),
                  {0.0f, 0.0f, 0.0f}, 1e-4f));
}

void postSettingsSerializationAndUndo() {
    Scene scene;
    scene.post.msaaSamples = 8;
    scene.post.bloomEnabled = false;
    scene.post.bloomThreshold = 1.75f;
    scene.post.bloomSoftKnee = 0.25f;
    scene.post.bloomIntensity = 0.9f;
    scene.post.bloomRadius = 2.5f;
    // Spot/point shadow settings round-trip too (they serialized since
    // M5; M10 is when they take effect).
    Light spot;
    spot.type = LightType::Spot;
    spot.castShadow = true;
    spot.shadowMapSize = 1024;
    spot.shadowBias = 0.002f;
    spot.shadowNormalBias = 0.05f;
    spot.shadowFilterRadius = 2.0f;
    scene.createLight("Spot", spot, {0.0f, 5.0f, 0.0f});
    Light point;
    point.type = LightType::Point;
    point.castShadow = true;
    point.shadowMapSize = 512;
    scene.createLight("Lamp", point, {2.0f, 2.0f, 0.0f});

    Scene loaded = deserializeScene(serializeScene(scene));
    CHECK(loaded.post.msaaSamples == 8);
    CHECK(!loaded.post.bloomEnabled);
    CHECK(near(loaded.post.bloomThreshold, 1.75f, 1e-3f));
    CHECK(near(loaded.post.bloomSoftKnee, 0.25f, 1e-3f));
    CHECK(near(loaded.post.bloomIntensity, 0.9f, 1e-3f));
    CHECK(near(loaded.post.bloomRadius, 2.5f, 1e-3f));
    const Entity* loadedSpot = loaded.findByName("Spot");
    CHECK(loadedSpot && loadedSpot->light && loadedSpot->light->castShadow);
    if (loadedSpot && loadedSpot->light) {
        CHECK(loadedSpot->light->shadowMapSize == 1024);
        CHECK(near(loadedSpot->light->shadowBias, 0.002f, 1e-6f));
        CHECK(near(loadedSpot->light->shadowFilterRadius, 2.0f, 1e-3f));
    }
    const Entity* loadedPoint = loaded.findByName("Lamp");
    CHECK(loadedPoint && loadedPoint->light && loadedPoint->light->castShadow);
    if (loadedPoint && loadedPoint->light)
        CHECK(loadedPoint->light->shadowMapSize == 512);

    // Pre-M10 post line (no msaa/bloom keys) loads with the defaults.
    const Scene old = deserializeScene(
        "nebula-scene 1\nscene \"Old\"\npost toneMapping reinhard exposure 0.5\n");
    const PostSettings defaults;
    CHECK(old.post.msaaSamples == defaults.msaaSamples);
    CHECK(old.post.bloomEnabled == defaults.bloomEnabled);
    CHECK(near(old.post.bloomThreshold, defaults.bloomThreshold));

    // Undo/redo cover MSAA/bloom edits made the editor's way (direct
    // writes inside a transaction + noteMutation).
    Scene edited;
    Editor editor;
    editor.scene = &edited;
    editor.beginTransaction("Edit Post");
    edited.post.msaaSamples = 1;
    edited.post.bloomEnabled = false;
    edited.post.bloomIntensity = 1.5f;
    editor.noteMutation();
    editor.endTransaction();
    CHECK(edited.post.msaaSamples == 1 && !edited.post.bloomEnabled);
    CHECK(editor.undo());
    CHECK(edited.post.msaaSamples == defaults.msaaSamples);
    CHECK(edited.post.bloomEnabled == defaults.bloomEnabled);
    CHECK(near(edited.post.bloomIntensity, defaults.bloomIntensity));
    CHECK(editor.redo());
    CHECK(edited.post.msaaSamples == 1 && !edited.post.bloomEnabled);
    CHECK(near(edited.post.bloomIntensity, 1.5f));
}

void toneMappingCurves() {
    using namespace renderMath;
    for (const ToneMapping mode : {ToneMapping::None, ToneMapping::Reinhard, ToneMapping::ACES}) {
        CHECK(near(toneMapChannel(0.0f, mode, 1.0f), 0.0f));   // black stays black
        CHECK(near(toneMapChannel(-2.0f, mode, 1.0f), 0.0f));  // negatives clamp
        float previous = -1.0f;
        for (const float input : {0.0f, 0.01f, 0.1f, 0.5f, 1.0f, 2.0f, 10.0f, 100.0f}) {
            const float output = toneMapChannel(input, mode, 1.0f);
            // Monotonic; non-strict only because Reinhard/ACES saturate at
            // exactly 1.0 in float for large inputs.
            CHECK(output >= previous);
            previous = output;
        }
        CHECK(toneMapChannel(2.0f, mode, 1.0f) > toneMapChannel(1.0f, mode, 1.0f));
        CHECK(toneMapChannel(1.0f, mode, 1.0f) > toneMapChannel(0.5f, mode, 1.0f));
    }
    // Reinhard / ACES compress HDR into [0, 1]; None passes through.
    CHECK(toneMapChannel(1e6f, ToneMapping::Reinhard, 1.0f) <= 1.0f);
    CHECK(toneMapChannel(1e6f, ToneMapping::Reinhard, 1.0f) > 0.99f);
    CHECK(toneMapChannel(1e6f, ToneMapping::ACES, 1.0f) <= 1.0f);
    CHECK(toneMapChannel(1e6f, ToneMapping::ACES, 1.0f) > 0.99f);
    CHECK(near(toneMapChannel(3.0f, ToneMapping::None, 1.0f), 3.0f));
    // Known points of the documented formulas.
    CHECK(near(toneMapChannel(1.0f, ToneMapping::Reinhard, 1.0f), 0.5f, 1e-6f));
    CHECK(near(toneMapChannel(3.0f, ToneMapping::Reinhard, 1.0f), 0.75f, 1e-6f));
    CHECK(near(toneMapChannel(1.0f, ToneMapping::ACES, 1.0f), 0.8038f, 1e-3f));
    // Exposure multiplies before the curve.
    CHECK(near(toneMapChannel(0.5f, ToneMapping::None, 2.0f), 1.0f, 1e-6f));
    CHECK(near(toneMapChannel(0.5f, ToneMapping::Reinhard, 2.0f),
               toneMapChannel(1.0f, ToneMapping::Reinhard, 1.0f), 1e-6f));
    CHECK(near(toneMapChannel(5.0f, ToneMapping::ACES, 0.0f), 0.0f));
    const glm::vec3 mapped = toneMap({0.0f, 1.0f, 4.0f}, ToneMapping::Reinhard, 1.0f);
    CHECK(nearVec(mapped, {0.0f, 0.5f, 0.8f}, 1e-6f));
}

void skyAndIrradiance() {
    using namespace renderMath;
    const EnvironmentSettings env; // defaults
    // Gradient stops are exact at zenith / horizon / ground.
    CHECK(nearVec(skyColor({0.0f, 1.0f, 0.0f}, env), env.zenithColor, 1e-6f));
    CHECK(nearVec(skyColor({1.0f, 0.0f, 0.0f}, env), env.horizonColor, 1e-6f));
    CHECK(nearVec(skyColor({0.0f, 0.0f, -1.0f}, env), env.horizonColor, 1e-6f));
    CHECK(nearVec(skyColor({0.0f, -1.0f, 0.0f}, env), env.groundColor, 1e-6f));
    // Direction need not be normalized; zero falls back to zenith.
    CHECK(nearVec(skyColor({0.0f, 5.0f, 0.0f}, env), env.zenithColor, 1e-6f));
    CHECK(nearVec(skyColor({0.0f, 0.0f, 0.0f}, env), env.zenithColor, 1e-6f));
    // Between stops the colour is between them (per channel).
    const glm::vec3 midway = skyColor(glm::normalize(glm::vec3{1.0f, 1.0f, 0.0f}), env);
    CHECK(midway.b > env.zenithColor.b && midway.b < env.horizonColor.b);
    // skyIntensity scales radiance; skyEnabled does not (it only gates the
    // background pass, not the light the sky casts).
    EnvironmentSettings bright = env;
    bright.skyIntensity = 2.0f;
    CHECK(nearVec(skyColor({0.0f, 1.0f, 0.0f}, bright), env.zenithColor * 2.0f, 1e-6f));
    EnvironmentSettings hidden = env;
    hidden.skyEnabled = false;
    CHECK(nearVec(skyColor({0.0f, 1.0f, 0.0f}, hidden), env.zenithColor, 1e-6f));

    // Constant unit sky: irradiance is pi for every normal (the SH anchor).
    EnvironmentSettings constant;
    constant.zenithColor = constant.horizonColor = constant.groundColor = glm::vec3{1.0f};
    const SkySh constantSh = computeSkySh(constant);
    for (const glm::vec3 normal :
         {glm::vec3{0.0f, 1.0f, 0.0f}, glm::vec3{0.0f, -1.0f, 0.0f}, glm::vec3{1.0f, 0.0f, 0.0f},
          glm::normalize(glm::vec3{1.0f, 2.0f, 3.0f})}) {
        const glm::vec3 irradiance = evaluateSkyIrradiance(constantSh, normal);
        CHECK(nearVec(irradiance, glm::vec3{3.14159265f}, 0.05f));
    }

    // Default sky: up-facing surfaces get more ambient than down-facing,
    // everything is positive, and the L1 Y coefficient points up.
    const SkySh sh = computeSkySh(env);
    CHECK(sh.coefficients[0].x > 0.0f && sh.coefficients[0].y > 0.0f &&
          sh.coefficients[0].z > 0.0f);
    CHECK(sh.coefficients[1].y > 0.0f); // brighter above than below
    const glm::vec3 up = evaluateSkyIrradiance(sh, {0.0f, 1.0f, 0.0f});
    const glm::vec3 down = evaluateSkyIrradiance(sh, {0.0f, -1.0f, 0.0f});
    const glm::vec3 side = evaluateSkyIrradiance(sh, {1.0f, 0.0f, 0.0f});
    CHECK(up.x > 0.0f && down.x > 0.0f && side.x > 0.0f);
    CHECK(up.y > side.y && side.y > down.y);

    // Brighter sky => brighter irradiance, linearly; ambientIntensity
    // scales at evaluation time.
    const glm::vec3 brightUp = skyIrradiance(bright, {0.0f, 1.0f, 0.0f});
    CHECK(nearVec(brightUp, up * 2.0f, 1e-4f));
    CHECK(nearVec(evaluateSkyIrradiance(sh, {0.0f, 1.0f, 0.0f}, 0.5f), up * 0.5f, 1e-6f));
    EnvironmentSettings dimAmbient = env;
    dimAmbient.ambientIntensity = 0.25f;
    CHECK(nearVec(skyIrradiance(dimAmbient, {0.0f, 1.0f, 0.0f}), up * 0.25f, 1e-4f));
}

void environmentSerialization() {
    Scene scene;
    scene.environment.skyEnabled = false;
    scene.environment.zenithColor = {0.11f, 0.22f, 0.33f};
    scene.environment.horizonColor = {0.44f, 0.55f, 0.66f};
    scene.environment.groundColor = {0.07f, 0.08f, 0.09f};
    scene.environment.skyIntensity = 1.75f;
    scene.environment.ambientIntensity = 0.35f;
    scene.post.toneMapping = ToneMapping::Reinhard;
    scene.post.exposure = 1.6f;
    Light sun;
    sun.castShadow = true;
    sun.shadowMapSize = 4096;
    sun.shadowExtent = 12.5f;
    sun.shadowBias = 0.00125f;
    sun.shadowNormalBias = 0.045f;
    sun.shadowFilterRadius = 2.5f;
    scene.createLight("Sun", sun, {0.0f, 5.0f, 0.0f});
    // A point light keeps its (currently inert) shadow settings too.
    Light lamp;
    lamp.type = LightType::Point;
    lamp.castShadow = true;
    lamp.shadowMapSize = 512;
    scene.createLight("Lamp", lamp, {1.0f, 2.0f, 0.0f});

    Scene loaded = deserializeScene(serializeScene(scene));
    CHECK(!loaded.environment.skyEnabled);
    CHECK(nearVec(loaded.environment.zenithColor, {0.11f, 0.22f, 0.33f}, 1e-3f));
    CHECK(nearVec(loaded.environment.horizonColor, {0.44f, 0.55f, 0.66f}, 1e-3f));
    CHECK(nearVec(loaded.environment.groundColor, {0.07f, 0.08f, 0.09f}, 1e-3f));
    CHECK(near(loaded.environment.skyIntensity, 1.75f, 1e-3f));
    CHECK(near(loaded.environment.ambientIntensity, 0.35f, 1e-3f));
    CHECK(loaded.post.toneMapping == ToneMapping::Reinhard);
    CHECK(near(loaded.post.exposure, 1.6f, 1e-3f));
    const Entity* loadedSun = loaded.findByName("Sun");
    CHECK(loadedSun != nullptr && loadedSun->light.has_value());
    if (loadedSun && loadedSun->light) {
        const Light& l = *loadedSun->light;
        CHECK(l.castShadow);
        CHECK(l.shadowMapSize == 4096);
        CHECK(near(l.shadowExtent, 12.5f, 1e-3f));
        CHECK(near(l.shadowBias, 0.00125f, 1e-6f));
        CHECK(near(l.shadowNormalBias, 0.045f, 1e-6f));
        CHECK(near(l.shadowFilterRadius, 2.5f, 1e-3f));
    }
    const Entity* loadedLamp = loaded.findByName("Lamp");
    CHECK(loadedLamp != nullptr && loadedLamp->light.has_value());
    if (loadedLamp && loadedLamp->light) {
        CHECK(loadedLamp->light->castShadow);
        CHECK(loadedLamp->light->shadowMapSize == 512);
    }

    // Pre-M5 file (no environment/post/shadow keys) loads with defaults.
    Scene old = deserializeScene(
        "nebula-scene 1\n"
        "scene \"Old\"\n"
        "clear 0.015 0.02 0.035 1\n"
        "ambient 0.12 0.13 0.16\n"
        "fog 0.015 0.02 0.035 0.012\n"
        "camera position 0 2.7 7.6 yaw 0 pitch -12 fov 60 near 0.1 far 500\n"
        "entity \"Sun\" light directional color 1 0.95 0.85 intensity 2.6 "
        "direction -0.45 -1 -0.35\n");
    const EnvironmentSettings defaults;
    CHECK(old.environment.skyEnabled == defaults.skyEnabled);
    CHECK(nearVec(old.environment.zenithColor, defaults.zenithColor, 1e-6f));
    CHECK(nearVec(old.environment.horizonColor, defaults.horizonColor, 1e-6f));
    CHECK(nearVec(old.environment.groundColor, defaults.groundColor, 1e-6f));
    CHECK(near(old.environment.skyIntensity, defaults.skyIntensity));
    CHECK(near(old.environment.ambientIntensity, defaults.ambientIntensity));
    CHECK(old.post.toneMapping == ToneMapping::ACES);
    CHECK(near(old.post.exposure, 1.0f));
    const Entity* oldSun = old.findByName("Sun");
    CHECK(oldSun != nullptr && oldSun->light.has_value());
    if (oldSun && oldSun->light) {
        const Light lightDefaults;
        CHECK(!oldSun->light->castShadow);
        CHECK(oldSun->light->shadowMapSize == lightDefaults.shadowMapSize);
        CHECK(near(oldSun->light->shadowExtent, lightDefaults.shadowExtent));
        CHECK(near(oldSun->light->shadowBias, lightDefaults.shadowBias, 1e-9f));
        CHECK(near(oldSun->light->shadowNormalBias, lightDefaults.shadowNormalBias, 1e-9f));
        CHECK(near(oldSun->light->shadowFilterRadius, lightDefaults.shadowFilterRadius));
    }

    // Partial environment/post lines: present keys apply, missing default.
    Scene partial = deserializeScene("nebula-scene 1\n"
                                           "environment sky 0 skyIntensity 2.5\n"
                                           "post exposure 0.5\n");
    CHECK(!partial.environment.skyEnabled);
    CHECK(near(partial.environment.skyIntensity, 2.5f));
    CHECK(nearVec(partial.environment.zenithColor, defaults.zenithColor, 1e-6f));
    CHECK(partial.post.toneMapping == ToneMapping::ACES);
    CHECK(near(partial.post.exposure, 0.5f));

    // buildFrame and clone carry environment/post (edit/play isolation).
    FrameData frame;
    scene.buildFrame(frame, 1.0f, true);
    CHECK(!frame.environment.skyEnabled);
    CHECK(near(frame.environment.skyIntensity, 1.75f));
    CHECK(frame.post.toneMapping == ToneMapping::Reinhard);
    CHECK(near(frame.post.exposure, 1.6f));
    Scene copy = scene.clone();
    CHECK(near(copy.environment.ambientIntensity, 0.35f));
    CHECK(near(copy.post.exposure, 1.6f));
    copy.environment.skyIntensity = 9.0f;
    copy.post.exposure = 9.0f;
    CHECK(near(scene.environment.skyIntensity, 1.75f));
    CHECK(near(scene.post.exposure, 1.6f));
}

void environmentUndo() {
    // The editor edits scene settings by direct writes inside a transaction
    // plus noteMutation(), and light settings through Editor::setLight.
    // Snapshot undo must cover both (it copies the whole Scene).
    Scene scene;
    Light sun;
    Entity& sunEntity = scene.createLight("Sun", sun, {0.0f, 5.0f, 0.0f});
    const EntityId sunId = sunEntity.id;
    Editor editor;
    editor.scene = &scene;

    editor.beginTransaction("Edit Sky Intensity");
    scene.environment.skyIntensity = 2.5f;
    scene.post.exposure = 0.5f;
    editor.noteMutation();
    editor.endTransaction();
    CHECK(near(scene.environment.skyIntensity, 2.5f));
    CHECK(editor.undo());
    CHECK(near(scene.environment.skyIntensity, 1.0f));
    CHECK(near(scene.post.exposure, 1.0f));
    CHECK(editor.redo());
    CHECK(near(scene.environment.skyIntensity, 2.5f));
    CHECK(near(scene.post.exposure, 0.5f));

    Light edited = *scene.find(sunId)->light;
    edited.castShadow = true;
    edited.shadowMapSize = 1024;
    editor.setLight(sunId, edited);
    CHECK(scene.find(sunId)->light->castShadow);
    CHECK(editor.undo());
    CHECK(!scene.find(sunId)->light->castShadow);
    CHECK(scene.find(sunId)->light->shadowMapSize == 2048);
    CHECK(editor.redo());
    CHECK(scene.find(sunId)->light->castShadow);
    CHECK(scene.find(sunId)->light->shadowMapSize == 1024);
}


// -- glTF model importer (M6) ----------------------------------------------

std::string sampleModelPath() {
    namespace fs = std::filesystem;
    const fs::path fromFile = fs::path(__FILE__).parent_path() / ".." / ".." /
                              "assets" / "models" / "nebula-sample.gltf";
    for (const fs::path& candidate :
         {fromFile, fs::path("assets/models/nebula-sample.gltf"),
          fs::path("../assets/models/nebula-sample.gltf"),
          fs::path("../../assets/models/nebula-sample.gltf")}) {
        std::error_code ec;
        if (fs::exists(candidate, ec))
            return fs::weakly_canonical(candidate, ec).string();
    }
    return {};
}

std::filesystem::path importerTempDir() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "nebula-model-importer-tests";
    std::filesystem::create_directories(dir);
    return dir;
}

bool writeTestFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    return out.good();
}

bool writeTestFile(const std::filesystem::path& path,
                   const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return out.good();
}

template <class Fn>
bool throwsRuntimeError(Fn&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// 2x2 solid (10, 20, 30, 255) PNG, generated by tools/generate_sample_model.py.
const std::vector<std::uint8_t>& tinyPng() {
    static const std::vector<std::uint8_t> png = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x72, 0xb6, 0x0d, 0x24, 0x00, 0x00, 0x00,
        0x11, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xe0, 0x12, 0x91, 0xfb,
        0x0f, 0xc2, 0x0c, 0x30, 0x06, 0x00, 0x26, 0x8c, 0x04, 0xed, 0xdf, 0x27,
        0xd8, 0x9d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
        0x60, 0x82};
    return png;
}

// One triangle: positions (36 B), normals (36 B), UVs (24 B), uint16
// indices (6 B), padded to 104 bytes. Shared by the GLB / external-file /
// matrix tests; the JSON below describes exactly this layout.
std::vector<std::uint8_t> triangleBuffer(std::uint16_t thirdIndex = 2) {
    std::vector<std::uint8_t> bytes;
    const auto addFloats = [&bytes](std::initializer_list<float> values) {
        for (const float value : values) {
            const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
            bytes.insert(bytes.end(), raw, raw + 4);
        }
    };
    addFloats({0, 0, 0, 1, 0, 0, 0, 1, 0});       // POSITION
    addFloats({0, 0, 1, 0, 0, 1, 0, 0, 1});       // NORMAL
    addFloats({0, 0, 1, 0, 0, 1});                // TEXCOORD_0
    for (const std::uint16_t index : {std::uint16_t{0}, std::uint16_t{1}, thirdIndex}) {
        bytes.push_back(static_cast<std::uint8_t>(index & 0xff));
        bytes.push_back(static_cast<std::uint8_t>(index >> 8));
    }
    while (bytes.size() % 4 != 0) bytes.push_back(0);
    return bytes;
}

// glTF JSON for the triangle above. `bufferJson`/`imageJson` are the full
// buffer/image objects so each test can choose external, embedded or
// missing references; `nodeJson`/`extraJson` allow transform/extension
// variants.
std::string triangleGltfJson(const std::string& bufferJson,
                             const std::string& imageJson,
                             const std::string& nodeJson =
                                 R"({"name":"TriNode","mesh":0})",
                             const std::string& extraJson = "") {
    return std::string{R"({
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [)"} +
           nodeJson + R"(],
  "meshes": [{"name": "Tri", "primitives": [{
      "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
      "indices": 3, "material": 0, "mode": 4}]}],
  "materials": [{"name": "TriMat",
      "pbrMetallicRoughness": {"baseColorFactor": [0.25, 0.5, 0.75, 1],
                               "metallicFactor": 0.2, "roughnessFactor": 0.4,
                               "baseColorTexture": {"index": 0}}}],
  "textures": [{"source": 0}],
  "images": [)" +
           imageJson + R"(],
  "buffers": [)" +
           bufferJson + R"(],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 36},
    {"buffer": 0, "byteOffset": 72, "byteLength": 24},
    {"buffer": 0, "byteOffset": 96, "byteLength": 6},
    {"buffer": 0, "byteOffset": 104, "byteLength": 74}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
     "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}]
)" + extraJson + "}";
}

const Entity* childNamed(const Scene& scene, const char* name) {
    for (const Entity& entity : scene.entities())
        if (entity.name == name) return &entity;
    return nullptr;
}

bool pixelIs(const TexturePtr& texture, std::uint32_t x, std::uint32_t y, int r,
             int g, int b, int a = 255) {
    if (!texture || x >= texture->width || y >= texture->height) return false;
    const std::size_t offset =
        (static_cast<std::size_t>(y) * texture->width + x) * 4;
    return texture->pixels[offset + 0] == r && texture->pixels[offset + 1] == g &&
           texture->pixels[offset + 2] == b && texture->pixels[offset + 3] == a;
}

void materialAlphaModes() {
    Material material;
    material.albedo.a = 0.2f;
    CHECK(material.isTransparent()); // Opaque keeps the legacy alpha rule
    material.alphaMode = AlphaMode::Mask;
    CHECK(!material.isTransparent()); // Mask discards; depth-writes like opaque
    material.alphaMode = AlphaMode::Blend;
    CHECK(material.isTransparent());
    material.albedo.a = 1.0f;
    CHECK(material.isTransparent()); // Blend is transparent regardless
}

void importSampleModel() {
    const std::string path = sampleModelPath();
    CHECK(!path.empty());
    if (path.empty()) return;

    Scene scene;
    const ImportReport report = importModel(scene, path);
    CHECK(report.path == path);
    CHECK(report.warnings.empty());
    CHECK(report.entitiesCreated == 7); // root + 3 nodes + 3 primitives
    CHECK(report.meshes == 3);
    CHECK(report.materials == 3);
    // 5 images + roughness/metallic unpacked from the packed ORM image.
    CHECK(report.textures == 7);
    CHECK(scene.size() == 7);

    const Entity* root = scene.find(report.root);
    CHECK(root != nullptr && root->name == "nebula-sample");
    CHECK(root != nullptr && root->parent == kNoEntity);
    CHECK(root != nullptr && root->modelSource == path && root->modelNode == -1 &&
          root->modelPrimitive == -1);

    const Entity* sampleRoot = childNamed(scene, "SampleRoot");
    const Entity* crate = childNamed(scene, "Crate");
    const Entity* prism = childNamed(scene, "Prism");
    const Entity* cratePrim0 = childNamed(scene, "CrateMesh primitive 0");
    const Entity* cratePrim1 = childNamed(scene, "CrateMesh primitive 1");
    const Entity* prismPrim = childNamed(scene, "PrismMesh");
    CHECK(sampleRoot && crate && prism && cratePrim0 && cratePrim1 && prismPrim);
    if (!sampleRoot || !crate || !prism || !cratePrim0 || !cratePrim1 || !prismPrim)
        return;
    CHECK(sampleRoot->parent == report.root);
    CHECK(crate->parent == sampleRoot->id && prism->parent == sampleRoot->id);
    CHECK(cratePrim0->parent == crate->id && cratePrim1->parent == crate->id);
    CHECK(prismPrim->parent == prism->id);
    CHECK(nearVec(sampleRoot->transform.position, {0.0f, 0.5f, 0.0f}));
    CHECK(nearVec(crate->transform.position, {-1.0f, 0.0f, 0.0f}));
    CHECK(nearVec(prism->transform.position, {1.0f, 0.25f, 0.0f}));
    CHECK(nearVec(prism->transform.scale, {1.0f, 1.5f, 1.0f}));
    CHECK(nearVec(scene.worldPosition(cratePrim0->id), {-1.0f, 0.5f, 0.0f}));
    CHECK(crate->modelNode == 1 && crate->modelPrimitive == -1);
    CHECK(cratePrim0->modelNode == 1 && cratePrim0->modelPrimitive == 0);
    CHECK(cratePrim1->modelNode == 1 && cratePrim1->modelPrimitive == 1);
    CHECK(prismPrim->modelNode == 2 && prismPrim->modelPrimitive == 0);
    CHECK(cratePrim0->modelSource == path);

    // Crate material: factors, packed ORM unpack, normal/occlusion.
    const Material& wood = cratePrim0->material;
    CHECK(wood.name == "CrateWood");
    CHECK(near(wood.albedo.r, 0.8f) && near(wood.albedo.g, 0.6f) &&
          near(wood.albedo.b, 0.4f) && near(wood.albedo.a, 1.0f));
    CHECK(near(wood.metallic, 0.1f) && near(wood.roughness, 0.8f));
    CHECK(wood.alphaMode == AlphaMode::Opaque && !wood.doubleSided);
    CHECK(!wood.isTransparent() && !wood.baseColorAlpha);
    CHECK(wood.baseColorMap &&
          wood.baseColorMap->colorSpace == TextureColorSpace::Srgb);
    // The 2x2 quadrant image (PNG top row red/green, bottom blue/white) is
    // flipped on load, so row 0 in memory is the image bottom...
    CHECK(pixelIs(wood.baseColorMap, 0, 0, 0, 0, 255));
    CHECK(pixelIs(wood.baseColorMap, 1, 0, 255, 255, 255));
    CHECK(pixelIs(wood.baseColorMap, 0, 1, 255, 0, 0));
    CHECK(pixelIs(wood.baseColorMap, 1, 1, 0, 255, 0));
    // ...and glTF UV v is flipped (1-v), so a vertex authored at glTF
    // (0,0) -- the image's top-left -- gets Nebula UV (0,1), which samples
    // the red top-left texel. The image renders upright.
    CHECK(cratePrim0->mesh && cratePrim0->mesh->vertices.size() == 24);
    if (cratePrim0->mesh && cratePrim0->mesh->vertices.size() == 24) {
        const auto& vertices = cratePrim0->mesh->vertices;
        CHECK(near(vertices[0].uv.x, 0.0f) && near(vertices[0].uv.y, 1.0f));
        CHECK(near(vertices[1].uv.x, 1.0f) && near(vertices[1].uv.y, 1.0f));
        CHECK(near(vertices[2].uv.x, 1.0f) && near(vertices[2].uv.y, 0.0f));
        // COLOR_0 (255,128,0,255) normalized ubyte.
        CHECK(near(vertices[0].color.r, 1.0f) &&
              near(vertices[0].color.g, 128.0f / 255.0f, 1e-3f) &&
              near(vertices[0].color.b, 0.0f) && near(vertices[0].color.a, 1.0f));
        CHECK(cratePrim0->mesh->triangleCount() == 12);
    }
    // ORM packing: R=200 occlusion, G=128 roughness, B=26 metallic.
    CHECK(wood.roughnessMap && wood.metallicMap && wood.aoMap);
    CHECK(pixelIs(wood.roughnessMap, 0, 0, 128, 128, 128));
    CHECK(pixelIs(wood.metallicMap, 0, 0, 26, 26, 26));
    // aoMap is the packed image itself; the shader reads its R (=200).
    CHECK(pixelIs(wood.aoMap, 0, 0, 200, 128, 26));
    CHECK(wood.roughnessMap &&
          wood.roughnessMap->colorSpace == TextureColorSpace::Linear &&
          wood.roughnessMap->source.empty());
    CHECK(near(wood.aoStrength, 0.6f));
    CHECK(wood.normalMap && near(wood.normalScale, 0.75f));

    // Trim: emissive factor/texture + KHR_materials_emissive_strength.
    const Material& trim = cratePrim1->material;
    CHECK(trim.name == "MetalTrim");
    CHECK(near(trim.metallic, 0.9f) && near(trim.roughness, 0.35f));
    CHECK(nearVec(trim.emissive, {1.0f, 0.4f, 0.1f}));
    CHECK(near(trim.emissiveIntensity, 2.5f));
    CHECK(pixelIs(trim.emissiveMap, 0, 0, 255, 64, 0));

    // Glass: BLEND + double-sided + alpha base-colour map.
    const Material& glass = prismPrim->material;
    CHECK(glass.name == "Glass");
    CHECK(glass.alphaMode == AlphaMode::Blend && glass.doubleSided);
    CHECK(near(glass.albedo.a, 0.35f));
    CHECK(glass.baseColorAlpha && glass.isTransparent());
    CHECK(pixelIs(glass.baseColorMap, 0, 0, 180, 220, 255, 128));
    CHECK(prismPrim->mesh && prismPrim->mesh->triangleCount() == 8);
}

void importGlbEmbedded() {
    namespace fs = std::filesystem;
    const fs::path dir = importerTempDir();
    const std::string json = triangleGltfJson(
        R"({"byteLength": 178})",
        R"({"mimeType": "image/png", "bufferView": 4})");
    std::vector<std::uint8_t> bin = triangleBuffer();
    bin.insert(bin.end(), tinyPng().begin(), tinyPng().end()); // 104 + 74 = 178

    std::vector<std::uint8_t> glb;
    const auto addU32 = [&glb](std::uint32_t value) {
        for (int i = 0; i < 4; ++i)
            glb.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xff));
    };
    std::string paddedJson = json;
    while (paddedJson.size() % 4 != 0) paddedJson.push_back(' ');
    std::vector<std::uint8_t> paddedBin = bin;
    while (paddedBin.size() % 4 != 0) paddedBin.push_back(0);
    addU32(0x46546c67); // "glTF"
    addU32(2);
    addU32(static_cast<std::uint32_t>(12 + 8 + paddedJson.size() + 8 +
                                      paddedBin.size()));
    addU32(static_cast<std::uint32_t>(paddedJson.size()));
    addU32(0x4e4f534a); // "JSON"
    glb.insert(glb.end(), paddedJson.begin(), paddedJson.end());
    addU32(static_cast<std::uint32_t>(paddedBin.size()));
    addU32(0x004e4942); // "BIN\0"
    glb.insert(glb.end(), paddedBin.begin(), paddedBin.end());

    const fs::path path = dir / "embedded.glb";
    CHECK(writeTestFile(path, glb));
    Scene scene;
    const ImportReport report = importModel(scene, path.string());
    CHECK(report.entitiesCreated == 3 && report.meshes == 1 &&
          report.materials == 1 && report.textures == 1);
    CHECK(report.warnings.empty());
    const Entity* prim = childNamed(scene, "Tri");
    CHECK(prim != nullptr && prim->mesh && prim->mesh->triangleCount() == 1);
    if (prim) {
        CHECK(prim->modelNode == 0 && prim->modelPrimitive == 0);
        CHECK(near(prim->material.albedo.r, 0.25f) &&
              near(prim->material.metallic, 0.2f) &&
              near(prim->material.roughness, 0.4f));
        // Embedded image: decoded from memory, no file source.
        CHECK(prim->material.baseColorMap &&
              prim->material.baseColorMap->source.empty());
        CHECK(pixelIs(prim->material.baseColorMap, 0, 0, 10, 20, 30));
    }
    const Entity* root = scene.find(report.root);
    CHECK(root != nullptr && root->name == "embedded");
}

void importExternalFiles() {
    namespace fs = std::filesystem;
    const fs::path dir = importerTempDir();
    CHECK(writeTestFile(dir / "geometry.bin", triangleBuffer()));
    // Space in the file name, percent-encoded in the URI.
    CHECK(writeTestFile(dir / "tex ture.png", tinyPng()));
    const fs::path path = dir / "external.gltf";
    CHECK(writeTestFile(path, triangleGltfJson(
                                  R"({"uri": "geometry.bin", "byteLength": 104})",
                                  R"({"uri": "tex%20ture.png"})")));
    Scene scene;
    const ImportReport report = importModel(scene, path.string());
    CHECK(report.meshes == 1 && report.textures == 1 && report.warnings.empty());
    const Entity* prim = childNamed(scene, "Tri");
    CHECK(prim != nullptr);
    if (prim) {
        CHECK(pixelIs(prim->material.baseColorMap, 0, 0, 10, 20, 30));
        CHECK(prim->material.baseColorMap &&
              prim->material.baseColorMap->source.ends_with("tex ture.png"));
    }
}

void importMatrixNode() {
    namespace fs = std::filesystem;
    const fs::path dir = importerTempDir();
    CHECK(writeTestFile(dir / "geometry.bin", triangleBuffer()));
    CHECK(writeTestFile(dir / "tex ture.png", tinyPng()));
    // Column-major T(1,2,3) * R_y(90deg) * S(2,2,2).
    const std::string node =
        R"({"name":"MatrixNode","mesh":0,"matrix":[0,0,-2,0, 0,2,0,0, 2,0,0,0, 1,2,3,1]})";
    const fs::path path = dir / "matrix.gltf";
    CHECK(writeTestFile(path, triangleGltfJson(
                                  R"({"uri": "geometry.bin", "byteLength": 104})",
                                  R"({"uri": "tex%20ture.png"})", node)));
    Scene scene;
    importModel(scene, path.string());
    const Entity* nodeEntity = childNamed(scene, "MatrixNode");
    CHECK(nodeEntity != nullptr);
    if (nodeEntity) {
        CHECK(nearVec(nodeEntity->transform.position, {1.0f, 2.0f, 3.0f}, 1e-3f));
        CHECK(nearVec(nodeEntity->transform.scale, {2.0f, 2.0f, 2.0f}, 1e-3f));
        // Yaw +90deg turns +X toward -Z.
        CHECK(nearVec(nodeEntity->transform.rotation * glm::vec3{1.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, -1.0f}, 1e-3f));
    }
}

void importErrorsAndWarnings() {
    namespace fs = std::filesystem;
    const fs::path dir = importerTempDir();

    // Unsupported extension.
    const fs::path obj = dir / "model.obj";
    CHECK(writeTestFile(obj, "v 0 0 0\n"));
    {
        Scene scene;
        CHECK(throwsRuntimeError([&] { importModel(scene, obj.string()); }));
        CHECK(scene.size() == 0); // failed import leaves the scene untouched
    }
    // Malformed glTF.
    const fs::path broken = dir / "broken.gltf";
    CHECK(writeTestFile(broken, "{ this is not json"));
    {
        Scene scene;
        CHECK(throwsRuntimeError([&] { importModel(scene, broken.string()); }));
        CHECK(scene.size() == 0);
    }
    // Missing external buffer is fatal.
    const fs::path missingBuffer = dir / "missing-buffer.gltf";
    CHECK(writeTestFile(missingBuffer,
                        triangleGltfJson(R"({"uri": "nope.bin", "byteLength": 104})",
                                         R"({"uri": "tex%20ture.png"})")));
    {
        Scene scene;
        CHECK(throwsRuntimeError(
            [&] { importModel(scene, missingBuffer.string()); }));
        CHECK(scene.size() == 0);
    }
    // Unsupported required extension is fatal.
    const fs::path required = dir / "required.gltf";
    CHECK(writeTestFile(
        required,
        triangleGltfJson(R"({"uri": "geometry.bin", "byteLength": 104})",
                         R"({"uri": "tex%20ture.png"})",
                         R"({"name":"TriNode","mesh":0})",
                         R"(,"extensionsUsed":["KHR_draco_mesh_compression"],)"
                         R"("extensionsRequired":["KHR_draco_mesh_compression"])")));
    {
        Scene scene;
        CHECK(throwsRuntimeError([&] { importModel(scene, required.string()); }));
        CHECK(scene.size() == 0);
    }
    // Missing texture file only warns; the model still imports.
    CHECK(writeTestFile(dir / "geometry.bin", triangleBuffer()));
    const fs::path missingTexture = dir / "missing-texture.gltf";
    CHECK(writeTestFile(missingTexture,
                        triangleGltfJson(R"({"uri": "geometry.bin", "byteLength": 104})",
                                         R"({"uri": "missing.png"})")));
    {
        Scene scene;
        const ImportReport report = importModel(scene, missingTexture.string());
        CHECK(report.meshes == 1 && report.textures == 0);
        CHECK(!report.warnings.empty());
        const Entity* prim = childNamed(scene, "Tri");
        CHECK(prim != nullptr && !prim->material.baseColorMap);
    }
    // Out-of-range index: primitive skipped with a warning, no crash.
    CHECK(writeTestFile(dir / "bad-index.bin", triangleBuffer(7)));
    const fs::path badIndex = dir / "bad-index.gltf";
    CHECK(writeTestFile(badIndex,
                        triangleGltfJson(R"({"uri": "bad-index.bin", "byteLength": 104})",
                                         R"({"uri": "missing.png"})")));
    {
        Scene scene;
        const ImportReport report = importModel(scene, badIndex.string());
        CHECK(report.meshes == 0);
        CHECK(!report.warnings.empty());
    }
    // Non-triangle primitive mode: skipped with a warning.
    std::string linesJson = triangleGltfJson(
        R"({"uri": "geometry.bin", "byteLength": 104})",
        R"({"uri": "missing.png"})");
    const std::size_t modePos = linesJson.find("\"mode\": 4");
    CHECK(modePos != std::string::npos);
    if (modePos != std::string::npos) linesJson.replace(modePos, 9, "\"mode\": 1");
    const fs::path lines = dir / "lines.gltf";
    CHECK(writeTestFile(lines, linesJson));
    {
        Scene scene;
        const ImportReport report = importModel(scene, lines.string());
        CHECK(report.meshes == 0 && !report.warnings.empty());
    }
}

void importSerializationRoundTrip() {
    const std::string path = sampleModelPath();
    CHECK(!path.empty());
    if (path.empty()) return;
    Scene scene;
    importModel(scene, path);
    Scene loaded = deserializeScene(serializeScene(scene));
    CHECK(loaded.size() == scene.size());
    const Entity* root = childNamed(loaded, "nebula-sample");
    const Entity* sampleRoot = childNamed(loaded, "SampleRoot");
    const Entity* crate = childNamed(loaded, "Crate");
    const Entity* cratePrim0 = childNamed(loaded, "CrateMesh primitive 0");
    const Entity* cratePrim1 = childNamed(loaded, "CrateMesh primitive 1");
    const Entity* prismPrim = childNamed(loaded, "PrismMesh");
    CHECK(root && sampleRoot && crate && cratePrim0 && cratePrim1 && prismPrim);
    if (!root || !sampleRoot || !crate || !cratePrim0 || !cratePrim1 || !prismPrim)
        return;
    CHECK(sampleRoot->parent == root->id && crate->parent == sampleRoot->id);
    CHECK(cratePrim0->parent == crate->id && cratePrim1->parent == crate->id);
    CHECK(nearVec(crate->transform.position, {-1.0f, 0.0f, 0.0f}, 1e-3f));
    CHECK(cratePrim0->mesh && cratePrim0->mesh->triangleCount() == 12);
    CHECK(cratePrim1->mesh && cratePrim1->mesh->triangleCount() == 12);
    CHECK(prismPrim->mesh && prismPrim->mesh->triangleCount() == 8);
    CHECK(near(cratePrim0->material.roughness, 0.8f, 1e-3f));
    CHECK(near(cratePrim1->material.emissiveIntensity, 2.5f, 1e-3f));
    CHECK(prismPrim->material.alphaMode == AlphaMode::Blend);
    CHECK(prismPrim->material.doubleSided);
}

// --- M7 physics -------------------------------------------------------------
// Numerical oracles cross-checked against Perihelion's verified JS physics
// (leapfrog KDK, dt = 0.002, softening^2 = 0.0004, G = 1): circular drift
// -1.4e-9 and figure-eight -1.4e-7 over t = 40, figure-eight return error
// 0.0069 after one period, momentum at round-off. Bounds below are loose
// enough for platform variation, tight enough to catch a wrong sign, a
// stale acceleration or a half-step bug.

namespace {

physics::PhysicsWorld orbitWorld(physics::Integrator integrator) {
    physics::PhysicsWorld world;
    world.settings.gravity = {0.0, 0.0, 0.0};
    world.settings.nBodyGravity = true;
    world.settings.gravitationalConstant = 1.0;
    world.settings.softeningSquared = 0.0004;
    world.settings.integrator = integrator;
    return world;
}

physics::BodyId addOrbiter(physics::PhysicsWorld& world, double mass, physics::Vec3 position,
                           physics::Vec3 velocity) {
    physics::PhysicsComponent component;
    component.mass = mass;
    component.collide = false;
    component.allowSleep = false;
    component.initialVelocity = velocity;
    return world.addBody(component, position);
}

} // namespace

void physicsCircularOrbit() {
    const auto run = [](physics::Integrator integrator) {
        physics::PhysicsWorld world = orbitWorld(integrator);
        addOrbiter(world, 1.0, {0.0, 0.0, 0.0}, {0.0, -0.001, 0.0});
        addOrbiter(world, 0.001, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
        const physics::Diagnostics before = world.diagnostics();
        for (int i = 0; i < 20000; ++i) world.step(0.002); // t = 40
        const physics::Diagnostics after = world.diagnostics();
        return std::pair{(after.totalEnergy - before.totalEnergy) /
                             std::abs(before.totalEnergy),
                         glm::length(after.momentum - before.momentum)};
    };
    const auto [leapfrogDrift, leapfrogMomentum] =
        run(physics::Integrator::LeapfrogKdk);
    CHECK(std::abs(leapfrogDrift) < 1e-7);       // measured ~5e-9
    CHECK(leapfrogMomentum < 1e-12);             // round-off
    const auto [eulerDrift, eulerMomentum] =
        run(physics::Integrator::SemiImplicitEuler);
    CHECK(std::abs(eulerDrift) > std::abs(leapfrogDrift) * 10.0); // measured ~1000x
    CHECK(eulerMomentum < 1e-12); // pairwise forces conserve p either way
}

void physicsFigureEight() {
    physics::PhysicsWorld world = orbitWorld(physics::Integrator::LeapfrogKdk);
    const physics::Vec3 p{0.97000436, -0.24308753, 0.0};
    const physics::Vec3 v3{-0.93240737, -0.86473146, 0.0};
    addOrbiter(world, 1.0, p, -v3 * 0.5);
    addOrbiter(world, 1.0, -p, -v3 * 0.5);
    addOrbiter(world, 1.0, {0.0, 0.0, 0.0}, v3);
    const physics::Diagnostics before = world.diagnostics();
    const int periodSteps = static_cast<int>(std::round(6.32591398 / 0.002));
    for (int i = 0; i < periodSteps; ++i) world.step(0.002);
    const physics::Vec3 starts[] = {p, -p, {0.0, 0.0, 0.0}};
    double maxReturnError = 0.0;
    for (std::size_t i = 0; i < 3; ++i)
        maxReturnError =
            std::max(maxReturnError, glm::length(world.bodies()[i].position - starts[i]));
    CHECK(maxReturnError < 0.01); // measured 0.0067; JS oracle 0.0069
    for (int i = periodSteps; i < 20000; ++i) world.step(0.002); // to t = 40
    const physics::Diagnostics after = world.diagnostics();
    CHECK(std::abs((after.totalEnergy - before.totalEnergy) /
                   std::abs(before.totalEnergy)) < 1e-6); // measured -1.4e-7
    CHECK(glm::length(after.momentum - before.momentum) < 1e-12);
}

void physicsKeplerPeriod() {
    // Two-body period vs Kepler: T = 2 pi sqrt(a^3 / (G (m1 + m2))).
    physics::PhysicsWorld world = orbitWorld(physics::Integrator::LeapfrogKdk);
    world.settings.softeningSquared = 0.0;
    addOrbiter(world, 1.0, {0.0, 0.0, 0.0}, {0.0, -0.001, 0.0});
    const physics::BodyId planet =
        addOrbiter(world, 0.001, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    const double kepler = 2.0 * std::numbers::pi * std::sqrt(1.0 / 1.001);
    double previousAngle = 0.0;
    double swept = 0.0;
    double time = 0.0;
    while (swept < 2.0 * std::numbers::pi && time < 20.0) {
        world.step(0.001);
        time += 0.001;
        const physics::Vec3 pos = world.find(planet)->position;
        const double angle = std::atan2(pos.y, pos.x);
        double delta = angle - previousAngle;
        if (delta < -std::numbers::pi) delta += 2.0 * std::numbers::pi;
        if (delta > std::numbers::pi) delta -= 2.0 * std::numbers::pi;
        swept += delta;
        previousAngle = angle;
    }
    CHECK(std::abs(time - kepler) / kepler < 0.01);
}

void physicsFreeFallAndRest() {
    physics::PhysicsWorld world;
    physics::PhysicsComponent plane;
    plane.type = physics::BodyType::Static;
    plane.shape = physics::ShapeType::Plane;
    plane.friction = 0.8;
    plane.restitution = 0.2;
    world.addBody(plane, {0.0, 0.0, 0.0});
    physics::PhysicsComponent ball;
    ball.radius = 0.5;
    ball.restitution = 0.2;
    ball.friction = 0.8;
    const physics::BodyId id = world.addBody(ball, {0.0, 2.0, 0.0});
    // Free fall: after 0.5 s, y = 2 - 0.5 * 9.81 * 0.25 (leapfrog is exact
    // for constant acceleration up to the half-kick offset).
    for (int i = 0; i < 60; ++i) world.step(1.0 / 120.0);
    CHECK(std::abs(world.find(id)->position.y - (2.0 - 0.5 * 9.81 * 0.25)) < 0.02);
    for (int i = 0; i < 120 * 5; ++i) world.step(1.0 / 120.0);
    const physics::Body* resting = world.find(id);
    CHECK(std::abs(resting->position.y - 0.5) < 0.01);
    CHECK(glm::length(resting->velocity) < 0.01);
    CHECK(resting->sleeping);
}

void physicsElasticCollision() {
    physics::PhysicsWorld world;
    world.settings.gravity = {0.0, 0.0, 0.0};
    physics::PhysicsComponent ball;
    ball.radius = 0.5;
    ball.restitution = 1.0;
    ball.friction = 0.0;
    ball.allowSleep = false;
    ball.initialVelocity = {2.0, 0.0, 0.0};
    const physics::BodyId a = world.addBody(ball, {-2.0, 0.0, 0.0});
    ball.initialVelocity = {-1.0, 0.0, 0.0};
    const physics::BodyId b = world.addBody(ball, {2.0, 0.0, 0.0});
    const physics::Diagnostics before = world.diagnostics();
    for (int i = 0; i < 240; ++i) world.step(1.0 / 120.0);
    const physics::Diagnostics after = world.diagnostics();
    // Equal masses, elastic: velocities exchange.
    CHECK(std::abs(world.find(a)->velocity.x - (-1.0)) < 1e-6);
    CHECK(std::abs(world.find(b)->velocity.x - 2.0) < 1e-6);
    CHECK(glm::length(after.momentum - before.momentum) < 1e-12);
    CHECK(std::abs(after.totalEnergy - before.totalEnergy) < 1e-9);
}

void physicsRigidBoxTumble() {
    physics::PhysicsWorld world;
    physics::PhysicsComponent plane;
    plane.type = physics::BodyType::Static;
    plane.shape = physics::ShapeType::Plane;
    plane.friction = 0.7;
    plane.restitution = 0.1;
    world.addBody(plane, {0.0, 0.0, 0.0});
    physics::PhysicsComponent box;
    box.shape = physics::ShapeType::Box;
    box.halfExtents = {0.5, 0.5, 0.5};
    box.restitution = 0.1;
    box.friction = 0.7;
    box.initialAngularVelocity = {1.5, 0.4, 0.2};
    const physics::BodyId id = world.addBody(
        box, {0.0, 2.5, 0.0}, glm::angleAxis(0.6, physics::Vec3{0.0, 0.0, 1.0}));
    for (int i = 0; i < 120 * 6; ++i) world.step(1.0 / 120.0);
    const physics::Body* resting = world.find(id);
    CHECK(std::abs(resting->position.y - 0.5) < 0.02); // flat on a face
    CHECK(glm::length(resting->velocity) < 0.01);
    CHECK(glm::length(resting->angularVelocity) < 0.01);
    CHECK(resting->sleeping);
    // Inertia sanity: solid sphere/box formulas.
    physics::PhysicsComponent sphere;
    sphere.mass = 2.0;
    sphere.radius = 0.5;
    physics::PhysicsWorld inertiaWorld;
    const physics::BodyId sphereId = inertiaWorld.addBody(sphere, {0.0, 0.0, 0.0});
    CHECK(std::abs(inertiaWorld.find(sphereId)->localInertia().x - 0.2) < 1e-12);
}

void physicsDeterminismAndAdvance() {
    const auto build = [] {
        physics::PhysicsWorld world;
        physics::PhysicsComponent plane;
        plane.type = physics::BodyType::Static;
        plane.shape = physics::ShapeType::Plane;
        world.addBody(plane, {0.0, 0.0, 0.0});
        for (int i = 0; i < 12; ++i) {
            physics::PhysicsComponent ball;
            ball.radius = 0.3;
            ball.restitution = 0.5;
            ball.initialVelocity = {0.3 * (i % 3) - 0.3, 0.0, 0.2 * (i % 2)};
            world.addBody(ball, {-1.5 + 0.65 * (i % 4), 1.0 + 0.7 * (i / 4), 0.0});
        }
        return world;
    };
    physics::PhysicsWorld first = build();
    physics::PhysicsWorld second = build();
    for (int i = 0; i < 600; ++i) first.step(1.0 / 120.0);
    // Same total time through the accumulator at a different frame rate.
    second.settings.fixedDt = 1.0 / 120.0;
    for (int frame = 0; frame < 300; ++frame) second.advance(1.0 / 60.0);
    CHECK(first.diagnostics().stepCount == second.diagnostics().stepCount);
    for (std::size_t i = 0; i < first.bodies().size(); ++i) {
        CHECK(first.bodies()[i].position == second.bodies()[i].position);
        CHECK(first.bodies()[i].velocity == second.bodies()[i].velocity);
    }
    // Pause + single step + catch-up clamp.
    physics::PhysicsWorld world = build();
    world.setPaused(true);
    CHECK(world.advance(1.0) == 0);
    world.requestSingleStep();
    CHECK(world.advance(1.0) == 1);
    world.setPaused(false);
    CHECK(world.advance(10.0) <= world.settings.maxStepsPerAdvance);
}

void physicsSceneIsolation() {
    Scene scene;
    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    physics::PhysicsComponent plane;
    plane.type = physics::BodyType::Static;
    plane.shape = physics::ShapeType::Plane;
    ground.physics = plane;
    Entity& ball = scene.createPrimitive("Sphere", {0.0f, 3.0f, 0.0f});
    ball.name = "Ball";
    physics::PhysicsComponent component;
    component.radius = 0.5;
    component.restitution = 0.4;
    ball.physics = component;

    Editor editor;
    editor.scene = &scene;
    CHECK(editor.play());
    CHECK(editor.physicsBodyCount() == 2);
    for (int i = 0; i < 240; ++i) editor.stepPhysics(1.0 / 120.0);
    const Entity* runtimeBall = editor.activeScene()->findByName("Ball");
    CHECK(runtimeBall && runtimeBall->transform.position.y < 1.0f); // fell + bounced
    CHECK(editor.physicsDiagnostics().has_value());
    // Authored scene untouched by two seconds of simulation.
    CHECK(nearVec(scene.findByName("Ball")->transform.position, {0.0f, 3.0f, 0.0f}));
    CHECK(editor.stop());
    CHECK(editor.physicsBodyCount() == 0);
    CHECK(nearVec(scene.findByName("Ball")->transform.position, {0.0f, 3.0f, 0.0f}));
    // Undoable physics edits. (Save the id: undo replaces the scene, so
    // the Entity reference above would dangle.)
    const EntityId ballId = ball.id;
    editor.setPhysics(ballId, std::nullopt);
    CHECK(!scene.find(ballId)->physics.has_value());
    CHECK(editor.undo());
    CHECK(scene.find(ballId)->physics.has_value());
}

void physicsSerialization() {
    Scene scene;
    scene.physics.gravity = {0.0, 0.0, 0.0};
    scene.physics.nBodyGravity = true;
    scene.physics.gravitationalConstant = 2.5;
    scene.physics.softeningSquared = 0.001;
    scene.physics.integrator = physics::Integrator::SemiImplicitEuler;
    Entity& ball = scene.createPrimitive("Sphere", {1.0f, 2.0f, 0.0f});
    ball.name = "Ball";
    physics::PhysicsComponent component;
    component.mass = 3.5;
    component.radius = 0.25;
    component.restitution = 0.75;
    component.friction = 0.3;
    component.gravityScale = 0.5;
    component.initialVelocity = {1.0, 2.0, -3.0};
    component.initialAngularVelocity = {0.1, 0.2, 0.3};
    component.collide = false;
    ball.physics = component;
    Entity& crate = scene.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
    crate.name = "Crate";
    physics::PhysicsComponent box;
    box.shape = physics::ShapeType::Box;
    box.type = physics::BodyType::Kinematic;
    box.halfExtents = {0.4, 0.6, 0.8};
    crate.physics = box;

    Scene loaded = deserializeScene(serializeScene(scene));
    CHECK(loaded.physics.nBodyGravity);
    CHECK(std::abs(loaded.physics.gravitationalConstant - 2.5) < 1e-9);
    CHECK(loaded.physics.integrator == physics::Integrator::SemiImplicitEuler);
    const Entity* loadedBall = loaded.findByName("Ball");
    CHECK(loadedBall && loadedBall->physics.has_value());
    if (loadedBall && loadedBall->physics) {
        CHECK(std::abs(loadedBall->physics->mass - 3.5) < 1e-9);
        CHECK(std::abs(loadedBall->physics->initialVelocity.z - (-3.0)) < 1e-9);
        CHECK(!loadedBall->physics->collide);
    }
    const Entity* loadedCrate = loaded.findByName("Crate");
    CHECK(loadedCrate && loadedCrate->physics.has_value());
    if (loadedCrate && loadedCrate->physics) {
        CHECK(loadedCrate->physics->type == physics::BodyType::Kinematic);
        CHECK(std::abs(loadedCrate->physics->halfExtents.y - 0.6) < 1e-6);
    }
}



// --- M8 simulation depth ---------------------------------------------------
// Bounds below are measured values (Linux, -O2 probe harness) loosened
// for platform variation, not aspirations: pendulum period rel. error
// 6e-5, chain constraint error 4.7e-4 m, hinge limit overshoot 1.1e-3
// rad, stack top drift 2 mm / late jitter 0.009 m/s, CCD stops a
// 120 m/s sphere at the surface, cloth hang stretch 2.2e-4, soft-body
// volume ratio within [0.9998, 1.0] through impact.

namespace {

physics::BodyId addTestSphere(physics::PhysicsWorld& world, physics::Vec3 position,
                              double radius = 0.1, double mass = 1.0) {
    physics::PhysicsComponent component;
    component.radius = radius;
    component.mass = mass;
    component.allowSleep = false;
    component.restitution = 0.0;
    component.friction = 0.6;
    return world.addBody(component, position);
}

void addTestPlane(physics::PhysicsWorld& world) {
    physics::PhysicsComponent plane;
    plane.type = physics::BodyType::Static;
    plane.shape = physics::ShapeType::Plane;
    plane.friction = 0.8;
    plane.restitution = 0.0;
    world.addBody(plane, {0.0, 0.0, 0.0});
}

physics::BodyId addTestBox(physics::PhysicsWorld& world, physics::Vec3 position,
                           physics::Vec3 halfExtents, bool dynamic = true) {
    physics::PhysicsComponent component;
    component.shape = physics::ShapeType::Box;
    component.halfExtents = halfExtents;
    component.type = dynamic ? physics::BodyType::Dynamic : physics::BodyType::Static;
    component.friction = 0.8;
    component.restitution = 0.0;
    component.allowSleep = false;
    return world.addBody(component, position);
}

} // namespace

void physicsPendulumPeriod() {
    // Distance-joint rod pendulum, L = 1 m, amplitude 0.1 rad. Theory
    // includes the finite-amplitude correction (1 + theta^2/16).
    physics::PhysicsWorld world;
    const double length = 1.0;
    const double theta = 0.1;
    const physics::BodyId bob = addTestSphere(
        world, {length * std::sin(theta), -length * std::cos(theta), 0.0});
    const physics::JointId joint = world.addDistanceJoint(
        physics::kNoBody, bob, {0.0, 0.0, 0.0}, world.find(bob)->position, length);
    CHECK(joint != physics::kNoJoint);
    double previousX = world.find(bob)->position.x;
    double time = 0.0;
    double lastCrossing = -1.0;
    double period = 0.0;
    double maxError = 0.0;
    for (int i = 0; i < 240 * 10; ++i) {
        world.step(1.0 / 240.0);
        time += 1.0 / 240.0;
        const double x = world.find(bob)->position.x;
        maxError = std::max(maxError, world.findJoint(joint)->constraintError);
        if (previousX < 0.0 && x >= 0.0) { // interpolated zero crossing
            const double crossing = time - (1.0 / 240.0) * x / (x - previousX);
            if (lastCrossing > 0.0) period = crossing - lastCrossing;
            lastCrossing = crossing;
        }
        previousX = x;
    }
    const double theory =
        2.0 * std::numbers::pi * std::sqrt(length / 9.81) * (1.0 + theta * theta / 16.0);
    CHECK(period > 0.0);
    CHECK(std::abs(period - theory) / theory < 0.002); // measured 6e-5
    CHECK(maxError < 0.001);                           // measured 1.7e-5 m
}

void physicsJointConstraints() {
    // Loaded distance chain: three 2 kg bobs on rods from a fixed point.
    {
        physics::PhysicsWorld world;
        physics::BodyId previous = physics::kNoBody;
        physics::Vec3 previousPosition{0.0, 3.0, 0.0};
        std::vector<physics::JointId> joints;
        for (int i = 0; i < 3; ++i) {
            const physics::Vec3 position{0.3 * (i + 1), 3.0 - 0.95 * (i + 1), 0.0};
            const physics::BodyId bob = addTestSphere(world, position, 0.1, 2.0);
            joints.push_back(
                world.addDistanceJoint(previous, bob, previousPosition, position));
            previous = bob;
            previousPosition = position;
        }
        double maxError = 0.0;
        for (int i = 0; i < 120 * 5; ++i) {
            world.step(1.0 / 120.0);
            for (const physics::JointId joint : joints)
                maxError = std::max(maxError, world.findJoint(joint)->constraintError);
        }
        CHECK(maxError < 0.002); // measured 4.7e-4 m
        CHECK(world.diagnostics().jointCount == 3);
        CHECK(world.diagnostics().maxConstraintError < 0.002);
        CHECK(world.diagnostics().solverIterationsUsed ==
              world.settings.jointIterations);
    }
    // Ball-socket dumbbell in zero gravity: separation preserved.
    {
        physics::PhysicsWorld world;
        world.settings.gravity = {0.0, 0.0, 0.0};
        const physics::BodyId a = addTestSphere(world, {-0.5, 0.0, 0.0});
        const physics::BodyId b = addTestSphere(world, {0.5, 0.0, 0.0});
        world.find(a)->velocity = {0.0, 1.0, 0.0};
        world.find(b)->velocity = {0.0, -1.0, 0.0};
        const physics::JointId joint =
            world.addBallSocketJoint(a, b, {0.0, 0.0, 0.0});
        double maxError = 0.0;
        for (int i = 0; i < 120 * 4; ++i) {
            world.step(1.0 / 120.0);
            maxError = std::max(maxError, world.findJoint(joint)->constraintError);
        }
        CHECK(maxError < 0.01); // measured 3.3e-3 m at 2 rad/s spin
        CHECK(std::abs(glm::length(world.find(b)->position -
                                   world.find(a)->position) -
                       1.0) < 0.01);
    }
    // Hinge with angle limits: arm falls and rests on the -0.6 rad stop.
    {
        physics::PhysicsWorld world;
        const physics::BodyId arm =
            addTestBox(world, {0.5, 0.0, 0.0}, {0.5, 0.05, 0.05});
        const physics::JointId joint = world.addHingeJoint(
            physics::kNoBody, arm, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, -0.6, 0.6);
        double minAngle = 1e9;
        double maxAngle = -1e9;
        for (int i = 0; i < 120 * 4; ++i) {
            world.step(1.0 / 120.0);
            const double angle = world.findJoint(joint)->angle;
            minAngle = std::min(minAngle, angle);
            maxAngle = std::max(maxAngle, angle);
        }
        CHECK(minAngle > -0.61); // measured overshoot 1.1e-3 rad
        CHECK(maxAngle < 0.01);
        CHECK(std::abs(world.findJoint(joint)->angle - (-0.6)) < 0.01);
    }
    // Hinge angle wrap (M10): the reported angle is continuous across
    // +-pi. A limit beyond pi must engage, and an unlimited hinge must
    // count revolutions instead of jumping +pi -> -pi.
    {
        physics::PhysicsWorld world;
        world.settings.gravity = {0.0, 0.0, 0.0};
        const physics::BodyId arm =
            addTestBox(world, {0.5, 0.0, 0.0}, {0.5, 0.05, 0.05});
        const physics::JointId joint = world.addHingeJoint(
            physics::kNoBody, arm, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, -3.5, 3.5);
        // Consistent hinge spin: centre velocity = omega x offset.
        world.find(arm)->angularVelocity = {0.0, 0.0, 3.0};
        world.find(arm)->velocity = {0.0, 1.5, 0.0};
        double previous = 0.0;
        double maxJump = 0.0;
        double maxAngle = -1e9;
        for (int i = 0; i < 120 * 4; ++i) {
            world.step(1.0 / 120.0);
            const double angle = world.findJoint(joint)->angle;
            maxJump = std::max(maxJump, std::abs(angle - previous));
            maxAngle = std::max(maxAngle, angle);
            previous = angle;
        }
        // Before the fix the angle wrapped at pi, never reached the 3.5
        // stop, and jumped by ~2pi in one step.
        CHECK(maxJump < 0.1);
        CHECK(maxAngle < 3.51);
        CHECK(std::abs(world.findJoint(joint)->angle - 3.5) < 0.02);
    }
    {
        physics::PhysicsWorld world;
        world.settings.gravity = {0.0, 0.0, 0.0};
        const physics::BodyId arm =
            addTestBox(world, {0.5, 0.0, 0.0}, {0.5, 0.05, 0.05});
        const physics::JointId joint = world.addHingeJoint(
            physics::kNoBody, arm, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
        world.find(arm)->angularVelocity = {0.0, 0.0, 3.0};
        world.find(arm)->velocity = {0.0, 1.5, 0.0};
        for (int i = 0; i < 120 * 5; ++i) world.step(1.0 / 120.0);
        // 3 rad/s * 5 s = 15 rad if nothing bleeds the spin.
        CHECK(world.findJoint(joint)->angle > 14.0);
        CHECK(world.findJoint(joint)->angle < 15.1);
    }
    // Prismatic slider: off-axis velocity is removed, limit stops travel.
    {
        physics::PhysicsWorld world;
        world.settings.gravity = {0.0, 0.0, 0.0};
        const physics::BodyId slider =
            addTestBox(world, {0.0, 0.0, 0.0}, {0.2, 0.2, 0.2});
        world.find(slider)->velocity = {1.0, 0.5, 0.0};
        const physics::JointId joint = world.addPrismaticJoint(
            physics::kNoBody, slider, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, -0.5, 0.5);
        double maxTranslation = -1e9;
        double maxY = 0.0;
        for (int i = 0; i < 240; ++i) {
            world.step(1.0 / 120.0);
            maxTranslation =
                std::max(maxTranslation, world.findJoint(joint)->translation);
            maxY = std::max(maxY, std::abs(world.find(slider)->position.y));
        }
        CHECK(maxTranslation < 0.51); // measured exactly 0.5
        CHECK(maxY < 0.01);           // measured 8e-4 m
        CHECK(std::abs(world.findJoint(joint)->translation - 0.5) < 0.01);
    }
    // Spring-damper hang: equilibrium stretch mg/k, and breakable joint.
    {
        physics::PhysicsWorld world;
        const physics::BodyId bob = addTestSphere(world, {0.0, -1.0, 0.0});
        world.addSpringJoint(physics::kNoBody, bob, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0},
                             100.0, 2.0, 1.0);
        for (int i = 0; i < 120 * 6; ++i) world.step(1.0 / 120.0);
        CHECK(std::abs(world.find(bob)->position.y - (-(1.0 + 9.81 / 100.0))) <
              0.005); // measured exact to 1e-5
    }
    {
        physics::PhysicsWorld world;
        const physics::BodyId bob = addTestSphere(world, {0.0, -1.0, 0.0}, 0.1, 10.0);
        const physics::JointId joint = world.addDistanceJoint(
            physics::kNoBody, bob, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, 1.0);
        world.findJoint(joint)->definition.breakForce = 10.0; // weight is 98 N
        for (int i = 0; i < 120; ++i) world.step(1.0 / 120.0);
        CHECK(world.findJoint(joint)->broken);
        CHECK(world.find(bob)->position.y < -2.0); // fell after breaking
        CHECK(world.diagnostics().brokenJointCount == 1);
    }
}

void physicsStackStability() {
    // Tower of five 1 m boxes, alternating 2 cm offsets, sleeping
    // disabled so the solver itself is measured. Warm starting is load-
    // bearing here: with it off the same tower topples (measured).
    physics::PhysicsWorld world;
    addTestPlane(world);
    std::vector<physics::BodyId> boxes;
    for (int i = 0; i < 5; ++i)
        boxes.push_back(addTestBox(world,
                                   {(i % 2 ? 0.02 : -0.02), 0.5 + i * 1.001, 0.0},
                                   {0.5, 0.5, 0.5}));
    const physics::Vec3 topStart = world.find(boxes.back())->position;
    double maxSpeedLate = 0.0;
    for (int i = 0; i < 120 * 6; ++i) {
        world.step(1.0 / 120.0);
        if (i > 120 * 5)
            for (const physics::BodyId box : boxes)
                maxSpeedLate =
                    std::max(maxSpeedLate, glm::length(world.find(box)->velocity));
    }
    const physics::Vec3 top = world.find(boxes.back())->position;
    CHECK(std::abs(top.x - topStart.x) < 0.05); // measured 0.002 m
    CHECK(std::abs(top.z) < 0.05);              // measured 0.002 m
    CHECK(std::abs(top.y - 4.5) < 0.05);        // measured 4.494 (slop)
    CHECK(maxSpeedLate < 0.05);                 // measured 0.009 m/s jitter
    // Face-face box manifold: 4 clipped points per interface.
    physics::PhysicsWorld manifoldWorld;
    manifoldWorld.settings.gravity = {0.0, 0.0, 0.0};
    addTestBox(manifoldWorld, {0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}, false);
    addTestBox(manifoldWorld, {0.02, 0.995, 0.01}, {0.5, 0.5, 0.5});
    manifoldWorld.step(1.0 / 120.0);
    CHECK(manifoldWorld.diagnostics().contactCount >= 4);
}

void physicsCcdNoTunnel() {
    // 120 m/s at dt = 1/120 is 1 m/step: ten thin-box thicknesses.
    {
        physics::PhysicsWorld world;
        world.settings.gravity = {0.0, 0.0, 0.0};
        addTestBox(world, {0.0, 0.0, 0.0}, {0.05, 2.0, 2.0}, false);
        const physics::BodyId sphere = addTestSphere(world, {-2.0, 0.0, 0.0});
        world.find(sphere)->velocity = {120.0, 0.0, 0.0};
        double maxX = -1e9;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0 / 120.0);
            maxX = std::max(maxX, world.find(sphere)->position.x);
        }
        CHECK(maxX < -0.1); // stopped at the face (measured -0.1495)
        CHECK(std::abs(world.find(sphere)->velocity.x) < 0.01);
    }
    {
        physics::PhysicsWorld world;
        addTestPlane(world);
        const physics::BodyId sphere = addTestSphere(world, {0.0, 2.0, 0.0});
        world.find(sphere)->velocity = {0.0, -120.0, 0.0};
        double minY = 1e9;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0 / 120.0);
            minY = std::min(minY, world.find(sphere)->position.y);
        }
        CHECK(minY > 0.05); // never below the surface (measured 0.099)
        CHECK(std::abs(world.find(sphere)->position.y - 0.1) < 0.01);
    }
    // Capsule resting on a plane and lying across a box.
    {
        physics::PhysicsWorld world;
        addTestPlane(world);
        physics::PhysicsComponent capsule;
        capsule.shape = physics::ShapeType::Capsule;
        capsule.radius = 0.25;
        capsule.capsuleHalfHeight = 0.5;
        capsule.friction = 0.8;
        capsule.restitution = 0.0;
        const physics::BodyId id = world.addBody(capsule, {0.0, 1.5, 0.0});
        for (int i = 0; i < 120 * 4; ++i) world.step(1.0 / 120.0);
        CHECK(std::abs(world.find(id)->position.y - 0.75) < 0.01);
        CHECK(world.find(id)->sleeping);
    }
}

void physicsCloth() {
    // Hanging sheet, top row pinned: stretch bound + pin immobility.
    physics::PhysicsWorld world;
    physics::ClothDefinition definition;
    definition.columns = 11;
    definition.rows = 11;
    definition.spacing = 0.1;
    definition.origin = {-0.5, 2.0, 0.0};
    definition.pinTopRow = true;
    const physics::ClothId cloth = world.addCloth(definition);
    const physics::Vec3 pinStart = world.findCloth(cloth)->positions()[0];
    for (int i = 0; i < 120 * 3; ++i) world.step(1.0 / 120.0);
    const physics::ClothStats stats = world.findCloth(cloth)->stats();
    CHECK(stats.maxStretch < 0.01);  // measured 2.2e-4
    CHECK(stats.meanStretch < 0.01); // measured 3.5e-5
    CHECK(world.findCloth(cloth)->positions()[0] == pinStart); // exact
    CHECK(stats.maxSpeed < 0.01);    // settled
    CHECK(world.diagnostics().cloth.size() == 1);
    // Mesh data for dynamic rendering: indices/uvs/normals line up.
    CHECK(world.findCloth(cloth)->indices().size() == 10u * 10u * 6u);
    CHECK(world.findCloth(cloth)->uvs().size() == 121u);
    CHECK(world.findCloth(cloth)->normals().size() == 121u);
    // Wind deflects the hanging sheet downwind.
    world.findCloth(cloth)->setWind({0.0, 0.0, 5.0});
    for (int i = 0; i < 120 * 2; ++i) world.step(1.0 / 120.0);
    double maxZ = 0.0;
    for (const physics::Vec3& position : world.findCloth(cloth)->positions())
        maxZ = std::max(maxZ, position.z);
    CHECK(maxZ > 0.05); // measured 0.198 m
    CHECK(world.findCloth(cloth)->stats().maxStretch < 0.01);

    // Drape over a static sphere: no particle inside the sphere.
    physics::PhysicsWorld drapeWorld;
    addTestPlane(drapeWorld);
    physics::PhysicsComponent sphere;
    sphere.type = physics::BodyType::Static;
    sphere.radius = 0.5;
    drapeWorld.addBody(sphere, {0.0, 0.5, 0.0});
    physics::ClothDefinition drape;
    drape.columns = 15;
    drape.rows = 15;
    drape.spacing = 0.1;
    drape.origin = {-0.7, 1.6, -0.7};
    drape.down = {0.0, 0.0, 1.0};
    const physics::ClothId drapeCloth = drapeWorld.addCloth(drape);
    for (int i = 0; i < 120 * 3; ++i) drapeWorld.step(1.0 / 120.0);
    double minDistance = 1e9;
    for (const physics::Vec3& position : drapeWorld.findCloth(drapeCloth)->positions())
        minDistance = std::min(
            minDistance, glm::length(position - physics::Vec3{0.0, 0.5, 0.0}));
    CHECK(minDistance > 0.5); // radius + thickness = 0.51, measured 0.532
    CHECK(drapeWorld.findCloth(drapeCloth)->stats().maxStretch < 0.1);
}

void physicsSoftBody() {
    // Jelly cube dropped 0.7 m onto a plane: volume preservation through
    // impact, rebound, and settled rest height.
    physics::PhysicsWorld world;
    addTestPlane(world);
    physics::SoftBodyDefinition definition;
    definition.center = {0.0, 1.2, 0.0};
    definition.size = {1.0, 1.0, 1.0};
    definition.resolution = 4;
    const physics::SoftBodyId soft = world.addSoftBody(definition);
    double minRatio = 1e9;
    double maxRatio = 0.0;
    bool contacted = false;
    double reboundY = 0.0;
    for (int i = 0; i < 120 * 6; ++i) {
        world.step(1.0 / 120.0);
        const physics::SoftBodyStats stats = world.findSoftBody(soft)->stats();
        minRatio = std::min(minRatio, stats.volumeRatio);
        maxRatio = std::max(maxRatio, stats.volumeRatio);
        if (stats.centroid.y < 0.55) contacted = true;
        if (contacted) reboundY = std::max(reboundY, stats.centroid.y);
    }
    const physics::SoftBodyStats stats = world.findSoftBody(soft)->stats();
    CHECK(minRatio > 0.95);  // measured 0.9998
    CHECK(maxRatio < 1.05);  // measured 1.0
    CHECK(std::abs(stats.volumeRatio - 1.0) < 0.01);
    CHECK(reboundY > 0.55);  // measured 0.598: it bounces, then settles
    CHECK(std::abs(stats.centroid.y - 0.52) < 0.05); // half size + thickness
    CHECK(stats.maxSpeed < 0.01);
    CHECK(world.diagnostics().softBodies.size() == 1);
    // Surface mesh data: closed cube triangulation over the lattice.
    CHECK(world.findSoftBody(soft)->indices().size() == 6u * 3u * 3u * 6u);
    CHECK(world.findSoftBody(soft)->normals().size() == 64u);
}

void physicsM8Determinism() {
    const auto build = [] {
        physics::PhysicsWorld world;
        addTestPlane(world);
        const physics::BodyId bob = addTestSphere(world, {0.5, 2.0, 0.0});
        world.addDistanceJoint(physics::kNoBody, bob, {0.0, 3.0, 0.0},
                               {0.5, 2.0, 0.0});
        physics::ClothDefinition cloth;
        cloth.pinTopRow = true;
        cloth.origin = {-0.5, 2.0, 1.0};
        world.addCloth(cloth);
        physics::SoftBodyDefinition soft;
        soft.center = {1.5, 1.0, 0.0};
        world.addSoftBody(soft);
        return world;
    };
    physics::PhysicsWorld first = build();
    physics::PhysicsWorld second = build();
    for (int i = 0; i < 240; ++i) {
        first.step(1.0 / 120.0);
        second.step(1.0 / 120.0);
    }
    CHECK(first.bodies()[1].position == second.bodies()[1].position);
    CHECK(first.cloths()[0].positions() == second.cloths()[0].positions());
    CHECK(first.softBodies()[0].positions() == second.softBodies()[0].positions());
}

} // namespace

void physicsM8SceneIsolation() {
    Scene scene;
    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    physics::PhysicsComponent plane;
    plane.type = physics::BodyType::Static;
    plane.shape = physics::ShapeType::Plane;
    ground.physics = plane;
    // Pendulum bob hanging from a world anchor by a ball-socket joint.
    Entity& bob = scene.createPrimitive("Sphere", {1.2f, 2.6f, 0.0f});
    bob.name = "Bob";
    physics::PhysicsComponent bobBody;
    bobBody.radius = 0.25;
    bobBody.mass = 2.0;
    bobBody.allowSleep = false;
    bob.physics = bobBody;
    physics::JointComponent joint;
    joint.type = physics::JointType::BallSocket;
    joint.target = ""; // world frame
    joint.anchor = {-1.2, 1.4, 0.0}; // local offset reaching the anchor point
    joint.targetAnchor = {0.0, 4.0, 0.0};
    bob.joints.push_back(joint);
    // Cloth flag, top row pinned, wind blowing.
    Entity& flag = scene.create("Flag");
    flag.transform.position = {-2.0f, 3.0f, 0.0f};
    physics::ClothComponent cloth;
    cloth.definition.columns = 9;
    cloth.definition.rows = 7;
    cloth.definition.spacing = 0.12;
    cloth.definition.pinTopRow = true;
    cloth.definition.windVelocity = {0.0, 0.0, 4.0};
    flag.cloth = cloth;
    flag.mesh = physics::makeClothPreviewMesh(cloth);
    const std::uint64_t authoredMeshId = flag.mesh->id();
    const glm::vec3 authoredVertex = flag.mesh->vertices.back().position;
    // Soft jelly cube.
    Entity& jelly = scene.create("Jelly");
    jelly.transform.position = {2.2f, 1.6f, 0.0f};
    physics::SoftBodyComponent soft;
    soft.definition.size = {0.8, 0.8, 0.8};
    soft.definition.resolution = 4;
    jelly.softBody = soft;
    jelly.mesh = physics::makeSoftBodyPreviewMesh(soft);

    Editor editor;
    editor.scene = &scene;
    CHECK(editor.play());
    for (int i = 0; i < 240; ++i) editor.stepPhysics(1.0 / 120.0);
    const auto diagnostics = editor.physicsDiagnostics();
    CHECK(diagnostics.has_value());
    if (diagnostics) {
        CHECK(diagnostics->jointCount == 1);
        CHECK(diagnostics->cloth.size() == 1);
        CHECK(diagnostics->softBodies.size() == 1);
        CHECK(diagnostics->maxConstraintError < 0.01);
        if (!diagnostics->softBodies.empty())
            CHECK(diagnostics->softBodies[0].volumeRatio > 0.8);
    }
    Scene* runtime = editor.activeScene();
    const Entity* runtimeBob = runtime->findByName("Bob");
    CHECK(runtimeBob != nullptr);
    if (runtimeBob) {
        // Still on its 2.03 m tether from the anchor, and it swung.
        const float distance =
            glm::length(runtimeBob->transform.position - glm::vec3{0.0f, 4.0f, 0.0f});
        CHECK(std::abs(distance - std::sqrt(1.2f * 1.2f + 1.4f * 1.4f)) < 0.05f);
    }
    const Entity* runtimeFlag = runtime->findByName("Flag");
    CHECK(runtimeFlag && runtimeFlag->mesh);
    if (runtimeFlag && runtimeFlag->mesh) {
        CHECK(runtimeFlag->mesh->vertices.size() == 63u);
        // Dynamic mesh: world-space vertices, version bumped by stepping,
        // and the free corner blew downwind (+Z) from its authored place.
        CHECK(runtimeFlag->mesh->version() > 1);
        CHECK(runtimeFlag->mesh->vertices.back().position.z > 0.05f);
        CHECK(runtimeFlag->mesh->id() != authoredMeshId); // snapshot clone
    }
    const Entity* runtimeJelly = runtime->findByName("Jelly");
    CHECK(runtimeJelly && runtimeJelly->mesh);
    if (runtimeJelly && runtimeJelly->mesh)
        CHECK(runtimeJelly->mesh->vertices.size() == 64u);
    // Authored scene untouched: transforms, preview mesh, components.
    CHECK(nearVec(scene.findByName("Bob")->transform.position, {1.2f, 2.6f, 0.0f}));
    CHECK(scene.findByName("Flag")->mesh->id() == authoredMeshId);
    CHECK(nearVec(scene.findByName("Flag")->mesh->vertices.back().position,
                  authoredVertex));
    CHECK(scene.findByName("Bob")->joints.size() == 1);
    CHECK(editor.stop());
    CHECK(nearVec(scene.findByName("Bob")->transform.position, {1.2f, 2.6f, 0.0f}));

    // Undoable joint/cloth/soft edits through the Editor setters.
    const EntityId bobId = scene.findByName("Bob")->id;
    editor.setJoints(bobId, {});
    CHECK(scene.find(bobId)->joints.empty());
    CHECK(editor.undo());
    CHECK(scene.find(bobId)->joints.size() == 1);
    const EntityId flagId = scene.findByName("Flag")->id;
    editor.setCloth(flagId, std::nullopt);
    CHECK(!scene.find(flagId)->cloth.has_value());
    CHECK(editor.undo());
    CHECK(scene.find(flagId)->cloth.has_value());
    CHECK(scene.find(flagId)->mesh != nullptr); // preview restored by undo
}

void physicsM8Serialization() {
    Scene scene;
    scene.physics.solverIterations = 20;
    scene.physics.contactMargin = 0.01;
    scene.physics.enableCcd = false;
    Entity& frame = scene.createPrimitive("Cube", {0.0f, 2.0f, 0.0f});
    frame.name = "Frame";
    physics::PhysicsComponent frameBody;
    frameBody.type = physics::BodyType::Static;
    frameBody.shape = physics::ShapeType::Box;
    frame.physics = frameBody;
    Entity& door = scene.createPrimitive("Cube", {0.6f, 2.0f, 0.0f});
    door.name = "Door";
    physics::PhysicsComponent doorBody;
    doorBody.shape = physics::ShapeType::Capsule;
    doorBody.capsuleHalfHeight = 0.7;
    doorBody.ccd = false;
    door.physics = doorBody;
    physics::JointComponent hinge;
    hinge.type = physics::JointType::Hinge;
    hinge.target = "Frame";
    hinge.anchor = {-0.6, 0.0, 0.0};
    hinge.targetAnchor = {0.0, 0.0, 0.0};
    hinge.axis = {0.0, 1.0, 0.0};
    hinge.targetAxis = {0.0, 1.0, 0.0};
    hinge.enableLimits = true;
    hinge.minLimit = -0.5;
    hinge.maxLimit = 1.2;
    hinge.breakForce = 500.0;
    door.joints.push_back(hinge);
    physics::JointComponent spring;
    spring.type = physics::JointType::Spring;
    spring.target = "";
    spring.targetAnchor = {0.0, 5.0, 0.0};
    spring.stiffness = 42.0;
    spring.damping = 0.7;
    spring.restLength = 1.5;
    door.joints.push_back(spring);
    Entity& flag = scene.create("Flag");
    flag.transform.position = {-2.0f, 3.0f, 0.0f};
    flag.material.doubleSided = true;
    physics::ClothComponent cloth;
    cloth.definition.columns = 12;
    cloth.definition.rows = 8;
    cloth.definition.spacing = 0.09;
    cloth.definition.windVelocity = {1.0, 0.0, 3.0};
    cloth.definition.pinnedIndices = {0, 12, 24};
    flag.cloth = cloth;
    flag.mesh = physics::makeClothPreviewMesh(cloth);
    Entity& jelly = scene.create("Jelly");
    jelly.transform.position = {2.0f, 1.5f, 0.0f};
    physics::SoftBodyComponent soft;
    soft.definition.resolution = 5;
    soft.definition.size = {0.9, 0.7, 0.9};
    soft.definition.compliance = 4e-6;
    soft.definition.initialVelocity = {0.5, 0.0, 0.0};
    jelly.softBody = soft;
    jelly.mesh = physics::makeSoftBodyPreviewMesh(soft);

    const std::string text = serializeScene(scene);
    // New keys are appended after the physics keys (older builds stop at
    // the first unknown key and keep everything before it).
    CHECK(text.find("physics dynamic capsule") < text.find("joint hinge"));
    Scene loaded = deserializeScene(text);
    CHECK(loaded.physics.solverIterations == 20);
    CHECK(!loaded.physics.enableCcd);
    CHECK(std::abs(loaded.physics.contactMargin - 0.01) < 1e-9);
    const Entity* loadedDoor = loaded.findByName("Door");
    CHECK(loadedDoor && loadedDoor->physics.has_value());
    if (loadedDoor && loadedDoor->physics) {
        CHECK(loadedDoor->physics->shape == physics::ShapeType::Capsule);
        CHECK(std::abs(loadedDoor->physics->capsuleHalfHeight - 0.7) < 1e-9);
        CHECK(!loadedDoor->physics->ccd);
    }
    CHECK(loadedDoor && loadedDoor->joints.size() == 2);
    if (loadedDoor && loadedDoor->joints.size() == 2) {
        const physics::JointComponent& loadedHinge = loadedDoor->joints[0];
        CHECK(loadedHinge.type == physics::JointType::Hinge);
        CHECK(loadedHinge.target == "Frame");
        CHECK(loadedHinge.enableLimits);
        CHECK(std::abs(loadedHinge.minLimit - (-0.5)) < 1e-9);
        CHECK(std::abs(loadedHinge.maxLimit - 1.2) < 1e-9);
        CHECK(std::abs(loadedHinge.breakForce - 500.0) < 1e-6);
        CHECK(std::abs(loadedHinge.anchor.x - (-0.6)) < 1e-6); // vec3 keys parse as float
        const physics::JointComponent& loadedSpring = loadedDoor->joints[1];
        CHECK(loadedSpring.type == physics::JointType::Spring);
        CHECK(loadedSpring.target.empty());
        CHECK(std::abs(loadedSpring.stiffness - 42.0) < 1e-9);
        CHECK(std::abs(loadedSpring.restLength - 1.5) < 1e-9);
    }
    const Entity* loadedFlag = loaded.findByName("Flag");
    CHECK(loadedFlag && loadedFlag->cloth.has_value());
    CHECK(loadedFlag && loadedFlag->mesh != nullptr); // preview regenerated
    if (loadedFlag && loadedFlag->cloth) {
        CHECK(loadedFlag->cloth->definition.columns == 12);
        CHECK(loadedFlag->cloth->definition.pinnedIndices.size() == 3);
        CHECK(std::abs(loadedFlag->cloth->definition.windVelocity.z - 3.0) < 1e-9);
    }
    const Entity* loadedJelly = loaded.findByName("Jelly");
    CHECK(loadedJelly && loadedJelly->softBody.has_value());
    CHECK(loadedJelly && loadedJelly->mesh != nullptr);
    if (loadedJelly && loadedJelly->softBody) {
        CHECK(loadedJelly->softBody->definition.resolution == 5);
        CHECK(std::abs(loadedJelly->softBody->definition.compliance - 4e-6) < 1e-12);
        CHECK(std::abs(loadedJelly->softBody->definition.size.y - 0.7) < 1e-6);
    }
    // The loaded scene actually builds joints/cloth/soft at Play.
    Scene runtime = loaded.clone();
    physics::ScenePhysics bridge(runtime);
    CHECK(bridge.jointCount() == 2);
    CHECK(bridge.world().cloths().size() == 1);
    CHECK(bridge.world().softBodies().size() == 1);
    for (int i = 0; i < 60; ++i) bridge.step(runtime, 1.0 / 120.0);
    CHECK(bridge.world().diagnostics().jointCount == 2);
}

void particleConfigValidation() {
    ParticleComponent good;
    CHECK(!good.validationError().has_value());
    CHECK(good.estimatedAlive() > 0.0f);
    CHECK(good.autoCullingRadius() > 1.0f);
    // Rate-limited steady state: rate * lifetime, capped by capacity.
    ParticleComponent rated;
    rated.maxParticles = 100000;
    rated.emissionRate = 1000.0f;
    rated.lifetime = 2.0f;
    CHECK(near(rated.estimatedAlive(), 2000.0f));
    rated.emissionRate = 0.0f; // initial fill only
    CHECK(near(rated.estimatedAlive(), 100000.0f));
    // Every broken field is reported, and sanitized() repairs it.
    ParticleComponent bad;
    bad.maxParticles = 0;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().maxParticles == 1);
    bad = ParticleComponent{};
    bad.lifetime = -1.0f;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().lifetime > 0.0f);
    bad = ParticleComponent{};
    bad.direction = {0.0f, 0.0f, 0.0f};
    CHECK(bad.validationError().has_value());
    CHECK(nearVec(bad.sanitized().direction, {0.0f, 1.0f, 0.0f}));
    bad = ParticleComponent{};
    bad.startColor = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 2.0f};
    CHECK(bad.validationError().has_value());
    const ParticleComponent repaired = bad.sanitized();
    CHECK(std::isfinite(repaired.startColor.r));
    CHECK(repaired.startColor.a <= 1.0f);
    bad = ParticleComponent{};
    bad.restitution = 4.0f;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().restitution == 1.0f);
    // Workgroup arithmetic the dispatch sizing relies on.
    CHECK(particleWorkgroupCount(0, 256) == 0);
    CHECK(particleWorkgroupCount(1, 256) == 1);
    CHECK(particleWorkgroupCount(256, 256) == 1);
    CHECK(particleWorkgroupCount(257, 256) == 2);
    CHECK(particleWorkgroupCount(120000, 256) == 469);
    CHECK(particleWorkgroupCount(100, 0) == 0);
}

void instancingPacking() {
    InstancingComponent field;
    field.columns = 10;
    field.rows = 8;
    field.layers = 2;
    field.spacing = 2.0f;
    field.jitter = 0.0f;
    field.rotationJitterDegrees = 0.0f;
    field.scaleMin = field.scaleMax = 1.0f;
    CHECK(!field.validationError().has_value());
    CHECK(field.instanceCount() == 160);
    const std::vector<InstanceData> instances =
        generateInstances(field, glm::mat4{1.0f});
    CHECK(instances.size() == 160);
    // No jitter/rotation/scale: first instance sits at the grid corner,
    // centred field: x from -(10-1)/2*2 = -9, z from -(8-1)/2*2 = -7.
    CHECK(nearVec(glm::vec3{instances.front().model[3]}, {-9.0f, 0.0f, -7.0f}));
    CHECK(nearVec(glm::vec3{instances.back().model[3]}, {9.0f, 2.0f, 7.0f}));
    // Deterministic: same recipe, same field, bit for bit.
    InstancingComponent jittered;
    jittered.columns = 16;
    jittered.rows = 16;
    const auto first = generateInstances(jittered, glm::mat4{1.0f});
    const auto second = generateInstances(jittered, glm::mat4{1.0f});
    CHECK(first.size() == second.size());
    bool identical = true;
    for (std::size_t i = 0; i < first.size(); ++i)
        identical = identical && first[i].model == second[i].model &&
                    first[i].color == second[i].color;
    CHECK(identical);
    // A different seed is a different field.
    jittered.seed += 1;
    const auto reseeded = generateInstances(jittered, glm::mat4{1.0f});
    CHECK(reseeded.front().model != first.front().model);
    // Colours stay inside the A-B segment (per channel, alpha included).
    for (const InstanceData& instance : first) {
        for (int channel = 0; channel < 4; ++channel) {
            const float low = std::min(jittered.colorA[channel], jittered.colorB[channel]);
            const float high = std::max(jittered.colorA[channel], jittered.colorB[channel]);
            CHECK(instance.color[channel] >= low - 1e-6f &&
                  instance.color[channel] <= high + 1e-6f);
        }
    }
    // Base matrix composes: translating the field translates instances.
    const glm::mat4 moved = glm::translate(glm::mat4{1.0f}, glm::vec3{100.0f, 0.0f, 0.0f});
    const auto shifted = generateInstances(field, moved);
    CHECK(nearVec(glm::vec3{shifted.front().model[3]}, {91.0f, 0.0f, -7.0f}));
    // Validation + sanitized clamps, including the total-count cap.
    InstancingComponent bad;
    bad.columns = 0;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().columns == 1);
    bad = InstancingComponent{};
    bad.columns = bad.rows = bad.layers = 512;
    CHECK(bad.instanceCount() <= 262144);
    bad = InstancingComponent{};
    bad.scaleMin = 2.0f;
    bad.scaleMax = 1.0f;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().scaleMax >= bad.sanitized().scaleMin);
    CHECK(field.boundsRadius(0.5f) > 9.0f);
}

void particleAndInstancingSerialization() {
    Scene scene;
    Entity& emitter = scene.create("Fountain");
    emitter.transform.position = {1.0f, 0.5f, -2.0f};
    ParticleComponent particles;
    particles.maxParticles = 120000;
    particles.emissionRate = 30000.0f;
    particles.lifetime = 2.5f;
    particles.shape = EmitterShape::Cone;
    particles.coneAngleDegrees = 14.0f;
    particles.speed = 9.5f;
    particles.attractorOffset = {0.0f, 4.0f, 0.0f};
    particles.attractorStrength = 25.0f;
    particles.repulsorStrength = 3.0f;
    particles.sphereOffset = {2.0f, 1.0f, 0.0f};
    particles.sphereRadius = 0.75f;
    particles.startColor = {2.0f, 1.2f, 0.4f, 1.0f};
    particles.endColor = {0.8f, 0.2f, 0.1f, 0.0f};
    particles.blendMode = ParticleBlendMode::Alpha;
    particles.looping = false;
    particles.worldSpace = false;
    particles.seed = 42;
    emitter.particles = particles;
    Entity& field = scene.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
    field.name = "Crate Field";
    InstancingComponent instancing;
    instancing.columns = 48;
    instancing.rows = 40;
    instancing.layers = 2;
    instancing.spacing = 1.35f;
    instancing.seed = 99;
    instancing.castShadow = false;
    field.instancing = instancing;

    Scene loaded = deserializeScene(serializeScene(scene));
    const Entity* loadedEmitter = loaded.findByName("Fountain");
    CHECK(loadedEmitter && loadedEmitter->particles.has_value());
    if (loadedEmitter && loadedEmitter->particles) {
        const ParticleComponent& p = *loadedEmitter->particles;
        CHECK(p.maxParticles == 120000);
        CHECK(near(p.emissionRate, 30000.0f, 1.0f));
        CHECK(near(p.lifetime, 2.5f));
        CHECK(p.shape == EmitterShape::Cone);
        CHECK(near(p.coneAngleDegrees, 14.0f));
        CHECK(near(p.speed, 9.5f));
        CHECK(near(p.attractorStrength, 25.0f));
        CHECK(near(p.repulsorStrength, 3.0f));
        CHECK(near(p.sphereRadius, 0.75f));
        CHECK(near(p.startColor.r, 2.0f));
        CHECK(p.blendMode == ParticleBlendMode::Alpha);
        CHECK(!p.looping);
        CHECK(!p.worldSpace);
        CHECK(p.seed == 42);
        CHECK(!p.validationError().has_value());
    }
    const Entity* loadedField = loaded.findByName("Crate Field");
    CHECK(loadedField && loadedField->instancing.has_value());
    CHECK(loadedField && loadedField->mesh != nullptr); // mesh name kept
    if (loadedField && loadedField->instancing) {
        CHECK(loadedField->instancing->columns == 48);
        CHECK(loadedField->instancing->rows == 40);
        CHECK(loadedField->instancing->layers == 2);
        CHECK(near(loadedField->instancing->spacing, 1.35f));
        CHECK(loadedField->instancing->seed == 99);
        CHECK(!loadedField->instancing->castShadow);
        CHECK(loadedField->instancing->instanceCount() == 48u * 40u * 2u);
    }
    // The loaded scene builds particle + instanced frame items, and the
    // instanced entity does not also emit a single draw.
    FrameData frame;
    loaded.buildFrame(frame, 16.0f / 9.0f, false, kNoEntity, 1.0f / 60.0f, 1.0f);
    CHECK(frame.particleSystems.size() == 1);
    CHECK(frame.instancedItems.size() == 1);
    if (!frame.instancedItems.empty())
        CHECK(frame.instancedItems.front().instances.size() == 48u * 40u * 2u);
    CHECK(frame.items.empty());
    CHECK(near(frame.deltaTime, 1.0f / 60.0f));
}

void particleEditorUndo() {
    Scene scene;
    const EntityId id = scene.create("Emitter").id; // id, not a reference:
    // undo restores a scene snapshot and would dangle a reference
    Editor editor;
    editor.scene = &scene;
    ParticleComponent particles;
    particles.maxParticles = 5000;
    editor.setParticles(id, particles);
    CHECK(scene.find(id)->particles.has_value());
    InstancingComponent instancing;
    instancing.columns = 4;
    editor.setInstancing(id, instancing);
    CHECK(scene.find(id)->instancing.has_value());
    CHECK(editor.undo()); // instancing edit
    CHECK(!scene.find(id)->instancing.has_value());
    CHECK(scene.find(id)->particles.has_value());
    CHECK(editor.undo()); // particle edit
    CHECK(!scene.find(id)->particles.has_value());
    CHECK(editor.redo());
    CHECK(scene.find(id)->particles.has_value());
    CHECK(scene.find(id)->particles->maxParticles == 5000);
    // Refused while playing, like every authored mutation.
    CHECK(editor.play());
    editor.setParticles(id, std::nullopt);
    CHECK(scene.find(id)->particles.has_value());
    CHECK(editor.stop());
}

void nbodyConfigAndInitialState() {
    NBodyComponent good;
    CHECK(!good.validationError().has_value());
    NBodyComponent bad;
    bad.bodyCount = 0;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().bodyCount == 1);
    bad = NBodyComponent{};
    bad.substeps = 0;
    CHECK(bad.validationError().has_value());
    CHECK(bad.sanitized().substeps == 1);

    NBodyComponent disc;
    disc.bodyCount = 4096;
    disc.discRadius = 7.0f;
    disc.centralMass = 260.0f;
    const std::vector<NBodyState> state = generateNBodyInitialState(disc);
    CHECK(state.size() == 4096);
    // Deterministic, inside the disc, orbiting tangentially at roughly
    // circular speed around the central mass.
    const std::vector<NBodyState> again = generateNBodyInitialState(disc);
    bool identical = true;
    for (std::size_t i = 0; i < state.size(); ++i)
        identical = identical &&
                    state[i].positionRadiusNorm == again[i].positionRadiusNorm &&
                    state[i].velocityMass == again[i].velocityMass;
    CHECK(identical);
    for (const NBodyState& body : state) {
        const glm::vec3 position{body.positionRadiusNorm};
        const glm::vec3 velocity{body.velocityMass};
        const float radius = glm::length(glm::vec2{position.x, position.z});
        CHECK(radius <= disc.discRadius + 1e-4f);
        CHECK(std::abs(position.y) <= disc.discThickness + 1e-4f);
        CHECK(body.positionRadiusNorm.w >= 0.0f && body.positionRadiusNorm.w <= 1.0f);
        CHECK(near(body.velocityMass.w, disc.bodyMass));
        if (radius > 1.0f) {
            // Tangential: velocity perpendicular to the radius vector
            // (small vertical jitter allowed), speed near sqrt(GM/r).
            const glm::vec3 radial = glm::normalize(glm::vec3{position.x, 0.0f, position.z});
            const glm::vec3 planarVelocity{velocity.x, 0.0f, velocity.z};
            CHECK(std::abs(glm::dot(radial, glm::normalize(planarVelocity))) < 0.05f);
            const float circular = std::sqrt(disc.gravitationalConstant *
                                             disc.centralMass / radius);
            const float speed = glm::length(planarVelocity);
            CHECK(speed > circular * 0.85f && speed < circular * 1.15f);
        }
    }
    // Serialization round trip through a scene.
    Scene scene;
    Entity& galaxy = scene.create("Galaxy");
    galaxy.nbody = disc;
    Scene loaded = deserializeScene(serializeScene(scene));
    const Entity* loadedGalaxy = loaded.findByName("Galaxy");
    CHECK(loadedGalaxy && loadedGalaxy->nbody.has_value());
    if (loadedGalaxy && loadedGalaxy->nbody) {
        CHECK(loadedGalaxy->nbody->bodyCount == 4096);
        CHECK(near(loadedGalaxy->nbody->centralMass, 260.0f, 0.1f));
        CHECK(loadedGalaxy->nbody->seed == disc.seed);
    }
    FrameData frame;
    loaded.buildFrame(frame, 1.0f, false);
    CHECK(frame.nbodySystems.size() == 1);
}

void validationToggleParsing() {
    // Accepted spellings, case/whitespace-insensitive.
    for (const auto* value : {"1", "true", "TRUE", " on ", "Yes"}) {
        CHECK(parseValidationToggle(value) == std::optional<bool>{true});
    }
    for (const auto* value : {"0", "false", "FALSE", " off ", "No"}) {
        CHECK(parseValidationToggle(value) == std::optional<bool>{false});
    }
    // Anything else is unparseable, never silently true/false.
    for (const auto* value : {"", "2", "enabled", "tru", "-1"}) {
        CHECK(parseValidationToggle(value) == std::nullopt);
    }
    // Precedence: command line > environment > build default.
    CHECK(resolveValidation(true, false, false));
    CHECK(!resolveValidation(false, true, true));
    CHECK(resolveValidation(std::nullopt, true, false));
    CHECK(!resolveValidation(std::nullopt, false, true));
    CHECK(resolveValidation(std::nullopt, std::nullopt, true));
    CHECK(!resolveValidation(std::nullopt, std::nullopt, false));
}

int main() {
    transformBasics();
    cameraBasics();
    primitiveGeometry();
    sceneHierarchy();
    lightsReachFrame();
    frustumCulling();
    editorOperations();
    editPlayIsolation();
    serializationRoundTrip();
    textureBasics();
    materialTextureSerialization();
    logHistory();
    gizmoMaths();
    undoRedo();
    gizmoDragSession();
    shadowCameraFit();
    spotAndPointShadowCameras();
    shadowSlotSelection();
    postSettingsValidation();
    postSettingsSerializationAndUndo();
    toneMappingCurves();
    skyAndIrradiance();
    environmentSerialization();
    environmentUndo();
    materialAlphaModes();
    importSampleModel();
    importGlbEmbedded();
    importExternalFiles();
    importMatrixNode();
    importErrorsAndWarnings();
    importSerializationRoundTrip();
    physicsCircularOrbit();
    physicsFigureEight();
    physicsKeplerPeriod();
    physicsFreeFallAndRest();
    physicsElasticCollision();
    physicsRigidBoxTumble();
    physicsDeterminismAndAdvance();
    physicsSceneIsolation();
    physicsSerialization();
    physicsPendulumPeriod();
    physicsJointConstraints();
    physicsStackStability();
    physicsCcdNoTunnel();
    physicsCloth();
    physicsSoftBody();
    physicsM8Determinism();
    physicsM8SceneIsolation();
    physicsM8Serialization();
    particleConfigValidation();
    instancingPacking();
    particleAndInstancingSerialization();
    particleEditorUndo();
    nbodyConfigAndInitialState();
    validationToggleParsing();
    std::cout << (failures == 0 ? "All engine tests passed\n" : "Engine tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
