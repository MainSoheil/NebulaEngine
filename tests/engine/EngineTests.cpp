// Tests for scene, camera, meshes, editor logic and serialization.
// Everything here runs without a window or GPU.
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/editor/Gizmo.hpp"
#include "nebula/renderer/Frustum.hpp"
#include "nebula/renderer/RenderMath.hpp"
#include "nebula/renderer/Texture.hpp"
#include "nebula/scene/Scene.hpp"
#include "nebula/scene/SceneSerializer.hpp"

#include <cmath>
#include <iostream>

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

} // namespace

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
    toneMappingCurves();
    skyAndIrradiance();
    environmentSerialization();
    environmentUndo();
    std::cout << (failures == 0 ? "All engine tests passed\n" : "Engine tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
