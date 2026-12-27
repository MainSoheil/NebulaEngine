// Tests for scene, camera, meshes, editor logic and serialization.
// Everything here runs without a window or GPU.
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/renderer/Frustum.hpp"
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

    editor.snapStep = 0.5f;
    editor.setSelectedPosition({1.24f, 0.0f, 0.0f});
    CHECK(near(cube.transform.position.x, 1.0f));
    editor.snapStep = 0.0f;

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

void logHistory() {
    log::clearHistory();
    log::info("hello {}", 42);
    log::warn("careful");
    const auto entries = log::history();
    CHECK(entries.size() == 2);
    CHECK(entries[0].message == "hello 42");
    CHECK(log::countAtLeast(log::Level::Warning) == 1);
    log::clearHistory();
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
    logHistory();
    std::cout << (failures == 0 ? "All engine tests passed\n" : "Engine tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
