// Nebula sandbox: a demo scene plus the keyboard/mouse editor front-end.
// The editor logic itself lives in nebula/editor/Editor.hpp and is shared with
// the future ImGui panels; this file only translates input into editor calls.

#include "nebula/assets/ModelImporter.hpp"
#include "nebula/core/Application.hpp"
#include "nebula/core/Experiment.hpp"
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Texture.hpp"
#include "nebula/scene/Scene.hpp"
#include "nebula/scene/SceneSerializer.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numbers>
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
    ground.material.normalMap = makeBumpNormalTexture("Ground Bumps", 256, 8.0f, 0.6f);
    ground.material.uvScale = {30.0f, 30.0f};
    ground.material.normalScale = 0.35f;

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

class SandboxExperiment final : public Experiment {
public:
    Application* app = nullptr;
    Scene scene = makeDemoScene();
    Editor editor;
    std::string screenshotAtStart;
    // Post override (4 cycles tone mapping, Shift+Left/Right exposure, or
    // --exposure/--tonemap). Applied over the scene's own post settings
    // only once the user touches it, so a loaded scene file keeps its
    // authored exposure until then.
    bool postOverridden = false;
    ToneMapping toneMapping = ToneMapping::ACES;
    float exposure = 1.0f;

    SandboxExperiment() { editor.scene = &scene; }

    void fixedUpdate(double dt) override {
        // Simulation only ever touches the runtime snapshot. In edit mode
        // nothing moves, so the authored scene cannot drift by being viewed.
        if (!editor.inRuntime()) return;
        time_ += dt;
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

        if (!screenshotAtStart.empty() && app) {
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
        editor.activeScene()->buildFrame(frame, aspect, editing, editor.selected);
        frame.wireframe = editor.wireframe;
        if (postOverridden) {
            frame.post.toneMapping = toneMapping;
            frame.post.exposure = exposure;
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
    bool wasLooking_ = false;
    bool wasLeftDown_ = false;
    bool dragging_ = false;
    float dragDistance_ = 0.0f;
    MeshPtr axes_;
};

} // namespace

int main(int argc, char** argv) {
    // Declared outside the try block: validation errors during shutdown count too.
    std::atomic<std::uint32_t> validationErrors{0};
    try {
        ApplicationConfig config;
        config.renderer.validationErrors = &validationErrors;
        std::string scenePath;
        std::string modelPath;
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
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument = argv[i];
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
            } else if (argument == "--exposure") {
                ok = std::from_chars(value.data(), value.data() + value.size(), exposure).ec ==
                     std::errc{};
                postOverridden = ok;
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
                           "[--exposure X] [--tonemap aces|reinhard|none]\n",
                           stderr);
                return 1;
            }
            ++i;
        }

        {
            Application application{config};
            SandboxExperiment experiment;
            experiment.app = &application;
            experiment.screenshotAtStart = screenshotPath;
            experiment.postOverridden = postOverridden;
            experiment.toneMapping = toneMapping;
            experiment.exposure = exposure;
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

    if (const auto count = validationErrors.load(); count != 0) {
        log::error("{} Vulkan validation error(s)", count);
        return 2;
    }
    log::info("Clean shutdown");
    return 0;
}
