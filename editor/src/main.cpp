// Nebula visual editor (M4): Dear ImGui panels over the tested editor logic.
//
// Division of labour, per ADR 0002: nebula::Editor owns every mutation
// (selection, hierarchy, undo, gizmo maths, edit/play isolation) and this
// file only translates ImGui widgets and viewport input into Editor calls.
// EditorUi owns the ImGui SDL3/Vulkan backends and the offscreen viewport
// image; here we build the dockspace and panels between its beginFrame()
// and render() calls, and hand it the scene FrameData to draw.
//
// Panels: Hierarchy | Viewport | Inspector, with Console / Profiler /
// Assets tabbed along the bottom. Every panel is an ordinary ImGui window,
// so all of them can be docked, tabbed or floated freely.

#include "nebula/core/FixedTimestep.hpp"
#include "nebula/core/Log.hpp"
#include "nebula/editor/Editor.hpp"
#include "nebula/editor/EditorUi.hpp"
#include "nebula/editor/Gizmo.hpp"
#include "nebula/platform/Input.hpp"
#include "nebula/platform/Window.hpp"
#include "nebula/renderer/Environment.hpp"
#include "nebula/renderer/Renderer.hpp"
#include "nebula/renderer/Texture.hpp"
#include "nebula/renderer/Validation.hpp"
#include "nebula/scene/Scene.hpp"
#include "nebula/scene/SceneSerializer.hpp"

#include <imgui.h>
#include <imgui_internal.h> // DockBuilder: the default panel layout

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cfloat>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using namespace nebula;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

constexpr std::array<const char*, 7> kPrimitiveNames{"Plane", "Cube",  "Sphere", "Cylinder",
                                                     "Cone",  "Grid",  "Axes"};

// The six material texture slots, in inspector order. Colour space is decided
// by role (ADR 0004): base colour and emissive are sRGB, the data maps are
// linear. Loading a file into a slot must pass this space to the loader.
struct TextureSlot {
    const char* label;
    TexturePtr Material::*member;
    TextureColorSpace space;
};
constexpr std::array<TextureSlot, 6> kTextureSlots{{
    {"Base Color", &Material::baseColorMap, TextureColorSpace::Srgb},
    {"Normal", &Material::normalMap, TextureColorSpace::Linear},
    {"Roughness", &Material::roughnessMap, TextureColorSpace::Linear},
    {"Metallic", &Material::metallicMap, TextureColorSpace::Linear},
    {"Ambient Occlusion", &Material::aoMap, TextureColorSpace::Linear},
    {"Emissive", &Material::emissiveMap, TextureColorSpace::Srgb},
}};

const char* lightTypeName(LightType type) {
    switch (type) {
    case LightType::Directional: return "Directional";
    case LightType::Point: return "Point";
    case LightType::Spot: return "Spot";
    }
    return "Unknown";
}

const char* toneMappingName(ToneMapping mode) {
    switch (mode) {
    case ToneMapping::None: return "None";
    case ToneMapping::Reinhard: return "Reinhard";
    case ToneMapping::ACES: return "ACES";
    }
    return "Unknown";
}

const char* alphaModeName(AlphaMode mode) {
    switch (mode) {
    case AlphaMode::Opaque: return "Opaque";
    case AlphaMode::Mask: return "Mask";
    case AlphaMode::Blend: return "Blend";
    }
    return "Unknown";
}

std::string formatBytes(std::size_t bytes) {
    if (bytes < 1024) return std::format("{} B", bytes);
    if (bytes < 1024 * 1024) return std::format("{:.1f} KiB", static_cast<double>(bytes) / 1024.0);
    return std::format("{:.2f} MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
}

std::string lowerExtension(const fs::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

bool nameContains(const std::string& name, std::string_view needle) {
    return name.find(needle) != std::string::npos;
}

// Tooltip for the widget just drawn. AllowWhenDisabled so greyed-out controls
// can still explain why they are greyed out.
void tooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", text);
}

// A button that stays highlighted while its mode is active (gizmo mode etc.).
bool toggleButton(const char* label, bool active, const ImVec2& size = ImVec2{0.0f, 0.0f}) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.20f, 0.45f, 0.75f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{0.25f, 0.52f, 0.85f, 1.0f});
    }
    const bool clicked = ImGui::Button(label, size);
    if (active) ImGui::PopStyleColor(2);
    return clicked;
}

void copyToBuffer(std::span<char> buffer, const std::string& text) {
    const std::size_t count = std::min(buffer.size() - 1, text.size());
    std::memcpy(buffer.data(), text.data(), count);
    buffer[count] = '\0';
}

// Built-in fallback scene, used when no examples/demo.nebula is found. It
// mirrors the sandbox demo's cast (ground, primitives, sun, orbiting lamp,
// orbit pivot) at a smaller scale, so Play visibly does something.
Scene makeBuiltInDemoScene() {
    Scene scene;
    scene.name = "Editor Demo";
    scene.camera.transform.position = {0.0f, 2.7f, 7.6f};
    scene.camera.lookAt({0.0f, 0.8f, 0.0f});
    scene.fogDensity = 0.012f;

    Entity& ground = scene.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
    ground.name = "Ground";
    ground.transform.scale = {90.0f, 1.0f, 90.0f};
    ground.material.albedo = {0.55f, 0.58f, 0.65f, 1.0f};
    ground.material.roughness = 0.95f;
    ground.material.baseColorMap = makeCheckerTexture(
        "Ground Checker", 256, 2, {0.16f, 0.17f, 0.21f, 1.0f}, {0.23f, 0.25f, 0.30f, 1.0f},
        TextureColorSpace::Srgb);
    ground.material.uvScale = {45.0f, 45.0f};

    Entity& grid = scene.createPrimitive("Grid", {0.0f, 0.01f, 0.0f});
    grid.material.unlit = true;
    grid.editorOnly = true;

    Entity& cube = scene.createPrimitive("Cube", {-1.6f, 0.5f, 0.0f});
    cube.name = "Cube";
    cube.material.albedo = {0.75f, 0.25f, 0.18f, 1.0f};
    cube.material.roughness = 0.45f;

    Entity& sphere = scene.createPrimitive("Sphere", {0.0f, 0.5f, 0.0f});
    sphere.name = "Metal Sphere";
    sphere.material.albedo = {0.85f, 0.87f, 0.90f, 1.0f};
    sphere.material.metallic = 1.0f;
    sphere.material.roughness = 0.25f;

    Entity& cone = scene.createPrimitive("Cone", {1.6f, 0.5f, 0.0f});
    cone.material.albedo = {0.20f, 0.65f, 0.35f, 1.0f};

    // Parent-child demo: the small sphere orbits because its parent rotates
    // while playing (see simulate()).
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
    sun.intensity = 2.6f;
    sun.direction = glm::normalize(glm::vec3{-0.45f, -1.0f, -0.35f});
    sun.castShadow = true; // M5: editor demo shows directional shadows
    sun.shadowExtent = 8.0f;
    scene.createLight("Sun", sun, {0.0f, 8.0f, 0.0f});

    Light lamp;
    lamp.type = LightType::Point;
    lamp.color = {1.0f, 0.55f, 0.25f};
    lamp.intensity = 18.0f;
    lamp.range = 14.0f;
    scene.createLight("Orbiting Lamp", lamp, {3.5f, 2.2f, 0.0f});
    return scene;
}

// ---------------------------------------------------------------------------
// The editor application: scene + Editor logic + panel state
// ---------------------------------------------------------------------------

class EditorApp {
public:
    EditorApp(Window& window, Renderer& renderer, EditorUi& ui)
        : window_(window), renderer_(renderer), ui_(ui) {
        editor_.scene = &scene_;
        copyToBuffer(scenePath_, "assets/scenes/editor-scene.nebula");
        copyToBuffer(assetRoot_, "assets");
        copyToBuffer(importPath_, "");
        axesMesh_ = makeAxes(1.0f);
    }

    // Load the startup scene: an explicit --scene path (failure is fatal,
    // like the sandbox), else examples/demo.nebula next to the working
    // directory or two levels above the executable (build/debug/bin layout),
    // else the built-in demo above.
    void loadInitialScene(const std::string& scenePath, const fs::path& exeDir) {
        if (!scenePath.empty()) {
            scene_ = loadScene(scenePath); // throws: caller reports and exits
            editor_.scene = &scene_;
            setStatus(std::format("Loaded '{}' from {}", scene_.name, scenePath));
            log::info("Editor: loaded scene '{}' ({} entities) from {}", scene_.name,
                      scene_.size(), scenePath);
            return;
        }
        const std::array<fs::path, 2> candidates{fs::path{"examples/demo.nebula"},
                                                 exeDir / ".." / ".." / "examples" / "demo.nebula"};
        for (const fs::path& candidate : candidates) {
            std::error_code ec;
            if (!fs::is_regular_file(candidate, ec)) continue;
            try {
                scene_ = loadScene(candidate.string());
                editor_.scene = &scene_;
                setStatus(std::format("Loaded '{}' from {}", scene_.name, candidate.string()));
                log::info("Editor: loaded scene '{}' ({} entities) from {}", scene_.name,
                          scene_.size(), candidate.string());
                return;
            } catch (const std::exception& e) {
                log::warn("Editor: could not load {} ({}); using the built-in demo scene",
                          candidate.string(), e.what());
            }
        }
        scene_ = makeBuiltInDemoScene();
        editor_.scene = &scene_;
        setStatus("Built-in demo scene (no examples/demo.nebula found)");
        log::info("Editor: using the built-in demo scene ({} entities)", scene_.size());
    }

    void setScreenshot(std::string path, int maxFrames) {
        screenshotPath_ = std::move(path);
        // Capture near the end of a bounded run so the dock layout and the
        // viewport target have settled; frame 30 for an open-ended run.
        screenshotFrame_ = maxFrames > 0 ? std::max(0, maxFrames - 2) : 30;
    }

    // One editor frame: simulate (play mode), build the UI, draw scene + UI.
    void frame(const Input& input, double frameSeconds, int frameIndex) {
        cpuFrameMs_ = static_cast<float>(frameSeconds * 1000.0);
        pushHistory(frameMsHistory_, cpuFrameMs_);
        pushHistory(drawCallHistory_,
                    static_cast<float>(renderer_.stats().drawCalls));

        simulate(frameSeconds);

        if (!screenshotPath_.empty() && frameIndex == screenshotFrame_) {
            ui_.requestScreenshot(screenshotPath_);
            log::info("Editor: screenshot requested -> {}", screenshotPath_);
        }

        ui_.beginFrame();
        if (!styleApplied_) {
            applyStyle();
            styleApplied_ = true;
        }
        drawMenuBar();
        drawToolbar();
        drawDockspaceAndPanels(input, frameSeconds);
        drawRenamePopup();
        drawStatusBar();
        handleShortcuts(input);

        // Build the scene frame after the panels: camera moves, gizmo drags
        // and inspector edits from this frame are visible immediately.
        // Particle clock (M9): particles preview live in edit mode and
        // keep simulating in play; paused freezes them (dt = 0).
        const float particleDt = editor_.isPaused()
                                     ? 0.0f
                                     : static_cast<float>(frameSeconds);
        particleElapsed_ += particleDt;
        FrameData frameData;
        const bool editing = editor_.runtime == RuntimeState::Editing;
        editor_.activeScene()->buildFrame(frameData, viewportAspect_, editing,
                                          editor_.selected, particleDt,
                                          static_cast<float>(particleElapsed_));
        frameData.wireframe = editor_.wireframe;
        if (!editor_.showGrid) {
            std::erase_if(frameData.items, [](const DrawItem& item) {
                return item.mesh && item.mesh->name == "Grid";
            });
        }
        // Axes marker on the selection, like the sandbox. The visual gizmo
        // overlay is drawn in the viewport panel; this marker stays visible
        // even when the overlay handles are edge-on. Scaled by camera
        // distance through the model matrix, so the mesh itself is cached.
        if (editing && editor_.selected != kNoEntity) {
            if (scene_.find(editor_.selected)) {
                const glm::vec3 target = scene_.worldPosition(editor_.selected);
                const float distance =
                    glm::length(scene_.camera.transform.position - target);
                const float scale = std::clamp(distance * 0.18f, 0.35f, 4.0f);
                DrawItem marker;
                marker.mesh = axesMesh_;
                marker.model = glm::translate(glm::mat4{1.0f}, target) *
                               glm::scale(glm::mat4{1.0f}, glm::vec3{scale});
                marker.material.unlit = true;
                frameData.items.push_back(std::move(marker));
            }
        }
        lastVisibleItems_ = frameData.items.size();
        lastLightCount_ = frameData.lights.size();
        ui_.render(frameData);
    }

private:
    // --- status / transactions ---------------------------------------------
    void setStatus(std::string text, bool error = false) {
        status_ = std::move(text);
        statusIsError_ = error;
    }

    // Inspector drags wrap in one undo transaction: begin on widget
    // activation, apply through Editor setters while it changes, end on
    // deactivation. The owner string stops one widget ending another's
    // transaction. Call editBegin() right after the widget and before the
    // setter, so the recorded pre-state is still the original value.
    void editBegin(const std::string& owner, const std::string& action) {
        if (ImGui::IsItemActivated() && !transactionOpen_) {
            editor_.beginTransaction(action);
            transactionOpen_ = true;
            transactionOwner_ = owner;
        }
    }
    void editEnd(const std::string& owner) {
        if (transactionOpen_ && transactionOwner_ == owner &&
            (ImGui::IsItemDeactivatedAfterEdit() || ImGui::IsItemDeactivated())) {
            editor_.endTransaction();
            transactionOpen_ = false;
            transactionOwner_.clear();
        }
    }
    // One-shot edits (checkbox, combo, button): a single undo entry.
    void instantEdit(const std::string& action, const std::function<void()>& apply) {
        flushTransaction();
        editor_.beginTransaction(action);
        apply();
        editor_.endTransaction();
    }
    void flushTransaction() {
        if (transactionOpen_) {
            editor_.endTransaction();
            transactionOpen_ = false;
            transactionOwner_.clear();
        }
    }

    // --- transport / simulation ---------------------------------------------
    void play() {
        flushTransaction();
        if (editor_.play()) {
            timestep_.reset();
            simTime_ = 0.0;
            captureLampOrbits();
            setStatus("Playing: simulation runs on a snapshot; the authored scene is untouched");
        }
    }
    void pause() {
        if (editor_.pause()) setStatus("Paused: Step advances one fixed step");
    }
    void resume() {
        if (editor_.resume()) setStatus("Playing");
    }
    void stop() {
        flushTransaction();
        if (editor_.stop()) setStatus("Stopped: authored scene restored");
    }
    void stepOnce() {
        // The fixed timestep is asked for the step in simulate(), through
        // the Editor flag, so UI and simulation stay in one place.
        editor_.requestStep();
        setStatus("Stepped one fixed update");
    }

    struct LampOrbit {
        EntityId id = kNoEntity;
        float radius = 3.5f;
        float height = 2.2f;
        double phase = 0.0;
    };
    std::vector<LampOrbit> lampOrbits_;

    void captureLampOrbits() {
        lampOrbits_.clear();
        Scene* active = editor_.activeScene();
        if (!active) return;
        for (const Entity& entity : active->entities()) {
            if (!nameContains(entity.name, "Lamp")) continue;
            LampOrbit orbit;
            orbit.id = entity.id;
            const glm::vec3 p = entity.transform.position;
            orbit.radius = std::max(0.5f, std::sqrt(p.x * p.x + p.z * p.z));
            orbit.height = p.y;
            orbit.phase = std::atan2(static_cast<double>(p.z), static_cast<double>(p.x));
            lampOrbits_.push_back(orbit);
        }
    }

    // Play-mode animation, mirroring the sandbox: entities named *Pivot*
    // rotate, entities named *Lamp* orbit the origin. Only the runtime
    // snapshot is ever touched; with no such entities nothing moves, but
    // play still snapshots and isolates the authored scene.
    void simulate(double frameSeconds) {
        if (!editor_.inRuntime()) return;
        timestep_.setPaused(!editor_.isPlaying());
        if (editor_.consumeStepRequest()) timestep_.requestSingleStep();
        const double clamped = std::min(frameSeconds, 0.25);
        const int steps = timestep_.advance(
            std::chrono::duration_cast<FixedTimestep::Duration>(
                std::chrono::duration<double>{clamped}));
        Scene* active = editor_.activeScene();
        if (!active) return;
        for (int i = 0; i < steps; ++i) {
            const double dt = timestep_.stepSeconds();
            simTime_ += dt;
            // M7: step the runtime physics world (built at Play from the
            // snapshot's physics components) and write transforms back
            // into the snapshot. Authored scene is never touched.
            editor_.stepPhysics(dt);
            for (const Entity& entity : active->entities()) {
                if (!nameContains(entity.name, "Pivot")) continue;
                Entity* pivot = active->find(entity.id);
                const glm::quat turn = glm::angleAxis(static_cast<float>(dt * 0.9),
                                                      glm::vec3{0.0f, 1.0f, 0.0f});
                pivot->transform.rotation = glm::normalize(turn * pivot->transform.rotation);
            }
            for (const LampOrbit& orbit : lampOrbits_) {
                if (Entity* lamp = active->find(orbit.id)) {
                    const double angle = orbit.phase + simTime_ * 0.6;
                    lamp->transform.position = {
                        static_cast<float>(std::cos(angle) * orbit.radius), orbit.height,
                        static_cast<float>(std::sin(angle) * orbit.radius)};
                }
            }
        }
    }

    // --- scene file actions ---------------------------------------------------
    void saveSceneToField() {
        flushTransaction();
        const std::string path = scenePath_.data();
        if (path.empty()) {
            setStatus("Save failed: the scene path is empty", true);
            return;
        }
        std::error_code ec;
        const fs::path parent = fs::path{path}.parent_path();
        if (!parent.empty()) fs::create_directories(parent, ec);
        if (ec) {
            log::error("Editor: cannot create folder {}: {}", parent.string(), ec.message());
            setStatus(std::format("Save failed: cannot create {}", parent.string()), true);
            return;
        }
        // Always the authored scene, even while playing: the runtime
        // snapshot must never be written to disk as if it were authored.
        if (saveScene(scene_, path)) {
            log::info("Editor: saved authored scene '{}' to {}", scene_.name, path);
            setStatus(std::format("Saved authored scene to {}", path));
        } else {
            log::error("Editor: failed to save scene to {}", path);
            setStatus(std::format("Save failed: {}", path), true);
        }
    }

    void loadSceneFromField() { loadSceneFromPath(scenePath_.data()); }

    void loadSceneFromPath(const std::string& path) {
        if (path.empty()) {
            setStatus("Load failed: the scene path is empty", true);
            return;
        }
        flushTransaction();
        stop(); // loading replaces the authored scene; end play first
        try {
            Scene loaded = loadScene(path);
            scene_ = std::move(loaded);
            editor_.scene = &scene_;
            editor_.selected = kNoEntity;
            editor_.clearHistory();
            nameBufferOwner_ = kNoEntity;
            textureBufferOwner_ = kNoEntity;
            simTime_ = 0.0;
            log::info("Editor: loaded scene '{}' ({} entities) from {}", scene_.name,
                      scene_.size(), path);
            setStatus(std::format("Loaded '{}' from {}", scene_.name, path));
        } catch (const std::exception& e) {
            log::error("Editor: failed to load {}: {}", path, e.what());
            setStatus(std::format("Load failed: {}", e.what()), true);
        }
    }

    // --- creation helpers -----------------------------------------------------
    // Create through the Editor (undo + selection), then apply the flags the
    // generic create cannot know about, all inside one transaction.
    void createPrimitive(const std::string& primitive, EntityId parent = kNoEntity) {
        instantEdit("Create " + primitive, [&] {
            Entity* entity = editor_.createPrimitive(primitive);
            if (!entity) return;
            if (primitive == "Grid" || primitive == "Axes") {
                entity->editorOnly = true;
                entity->material.unlit = true;
                editor_.noteMutation();
            }
            if (parent != kNoEntity && editor_.reparent(entity->id, parent)) {
                Transform transform = entity->transform;
                transform.position = {0.0f, 1.2f, 0.0f}; // above the parent
                editor_.setTransform(entity->id, transform);
            }
            setStatus(std::format("Created {} '{}'", primitive, entity->name));
        });
    }
    void createLightOfType(LightType type, EntityId parent = kNoEntity) {
        instantEdit(std::string{"Create "} + lightTypeName(type) + " Light", [&] {
            Entity* entity = editor_.createLight(type);
            if (!entity) return;
            if (parent != kNoEntity && editor_.reparent(entity->id, parent)) {
                Transform transform = entity->transform;
                transform.position = {0.0f, 2.0f, 0.0f};
                editor_.setTransform(entity->id, transform);
            }
            setStatus(std::format("Created {} light '{}'", lightTypeName(type), entity->name));
        });
    }
    void createEmpty(EntityId parent = kNoEntity) {
        instantEdit("Create Entity", [&] {
            Entity* entity = editor_.createEntity("Entity", parent);
            if (entity) setStatus(std::format("Created entity '{}'", entity->name));
        });
    }
    // Place a glTF/GLB model into the scene (asset browser "Place in
    // Scene" and the import-path "Import Model" button share this). The
    // model goes under the selected entity when one is selected, else at
    // the scene root (origin); Editor::importModel owns the undo entry,
    // rollback on failure, and selecting the imported root. Importer
    // warnings are already in the Console log; the status line carries the
    // counts plus the first warning so they are not missed.
    void placeModel(const std::string& path) {
        if (path.empty()) {
            setStatus("Model import failed: enter a model path first", true);
            return;
        }
        if (editor_.inRuntime()) {
            setStatus("Model import failed: stop play mode to edit the scene", true);
            return;
        }
        flushTransaction();
        const Entity* parentEntity = editor_.selectedEntity();
        const EntityId parent = parentEntity ? parentEntity->id : kNoEntity;
        const std::string parentName = parentEntity ? parentEntity->name : std::string{};
        const std::optional<ImportReport> report = editor_.importModel(path, parent);
        if (!report) {
            setStatus(std::format("Model import failed: {} (see Console)", path), true);
            return;
        }
        const std::string fileName = fs::path{path}.filename().string();
        std::string status = std::format(
            "Placed model '{}'{}: {} entities, {} meshes, {} materials, {} textures",
            fileName.empty() ? path : fileName,
            parent == kNoEntity ? std::string{" at scene root"}
                                : std::format(" under '{}'", parentName),
            report->entitiesCreated, report->meshes, report->materials, report->textures);
        if (!report->warnings.empty()) {
            status += std::format("; {} warning(s), first: {}", report->warnings.size(),
                                  report->warnings.front());
            if (report->warnings.size() > 1) status += " (see Console for all)";
        }
        setStatus(status);
    }
    void duplicateEntity(EntityId id) {
        if (id == kNoEntity) return;
        const Entity* source = scene_.find(id);
        const std::string name = source ? source->name : std::string{"entity"};
        if (editor_.duplicateEntity(id)) setStatus(std::format("Duplicated '{}'", name));
    }
    void deleteEntity(EntityId id) {
        if (id == kNoEntity) return;
        const Entity* source = scene_.find(id);
        const std::string name = source ? source->name : std::string{"entity"};
        if (editor_.deleteEntity(id)) setStatus(std::format("Deleted '{}' (undo available)", name));
    }
    void undo() {
        flushTransaction();
        const std::string label = editor_.undoLabel();
        if (editor_.undo()) setStatus(label.empty() ? "Undid edit" : "Undid: " + label);
    }
    void redo() {
        flushTransaction();
        const std::string label = editor_.redoLabel();
        if (editor_.redo()) setStatus(label.empty() ? "Redid edit" : "Redid: " + label);
    }

    static void pushHistory(std::array<float, 120>& history, float value) {
        std::move(history.begin() + 1, history.end(), history.begin());
        history.back() = value;
    }

    // --- style ----------------------------------------------------------------
    void applyStyle() {
        ImGui::StyleColorsDark();
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 4.0f;
        style.FrameRounding = 3.0f;
        style.GrabRounding = 3.0f;
        style.ScrollbarRounding = 3.0f;
        style.TabRounding = 3.0f;
        style.WindowPadding = ImVec2{8.0f, 8.0f};
        style.FramePadding = ImVec2{6.0f, 4.0f};
        style.ItemSpacing = ImVec2{6.0f, 5.0f};
        const ImVec4 accent{0.30f, 0.60f, 0.95f, 1.0f};
        ImVec4* colors = style.Colors;
        colors[ImGuiCol_CheckMark] = accent;
        colors[ImGuiCol_SliderGrab] = accent;
        colors[ImGuiCol_SliderGrabActive] = ImVec4{0.45f, 0.72f, 1.0f, 1.0f};
        colors[ImGuiCol_ButtonHovered] = ImVec4{0.22f, 0.42f, 0.68f, 1.0f};
        colors[ImGuiCol_ButtonActive] = ImVec4{0.28f, 0.52f, 0.82f, 1.0f};
        colors[ImGuiCol_HeaderHovered] = ImVec4{0.22f, 0.42f, 0.68f, 0.80f};
        colors[ImGuiCol_HeaderActive] = ImVec4{0.28f, 0.52f, 0.82f, 1.0f};
        colors[ImGuiCol_TabHovered] = ImVec4{0.22f, 0.42f, 0.68f, 1.0f};
        colors[ImGuiCol_TabSelected] = ImVec4{0.16f, 0.32f, 0.55f, 1.0f};
        colors[ImGuiCol_DockingPreview] = ImVec4{0.30f, 0.60f, 0.95f, 0.45f};
        colors[ImGuiCol_SeparatorHovered] = accent;
        colors[ImGuiCol_SeparatorActive] = accent;
        colors[ImGuiCol_ResizeGripHovered] = accent;
    }

    // --- menu bar ---------------------------------------------------------------
    void drawCreateMenuItems(EntityId parent) {
        const bool runtime = editor_.inRuntime();
        ImGui::BeginDisabled(runtime);
        for (const char* primitive : kPrimitiveNames) {
            if (ImGui::MenuItem(primitive)) createPrimitive(primitive, parent);
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Directional Light")) createLightOfType(LightType::Directional, parent);
        if (ImGui::MenuItem("Point Light")) createLightOfType(LightType::Point, parent);
        if (ImGui::MenuItem("Spot Light")) createLightOfType(LightType::Spot, parent);
        ImGui::Separator();
        if (ImGui::MenuItem("Empty Entity")) createEmpty(parent);
        ImGui::EndDisabled();
        if (runtime) ImGui::TextDisabled("Stop play mode to create entities");
    }

    void drawMenuBar() {
        if (!ImGui::BeginMainMenuBar()) return;
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Save Scene", "Ctrl+S")) saveSceneToField();
            if (ImGui::MenuItem("Load Scene")) loadSceneFromField();
            ImGui::TextDisabled("Path is in the toolbar below");
            ImGui::Separator();
            if (ImGui::MenuItem("Quit")) window_.requestClose();
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Edit")) {
            const std::string undoLabel =
                editor_.canUndo() ? "Undo " + editor_.undoLabel() : "Undo";
            const std::string redoLabel =
                editor_.canRedo() ? "Redo " + editor_.redoLabel() : "Redo";
            if (ImGui::MenuItem(undoLabel.c_str(), "Ctrl+Z", false, editor_.canUndo())) undo();
            if (ImGui::MenuItem(redoLabel.c_str(), "Ctrl+Y", false, editor_.canRedo())) redo();
            ImGui::Separator();
            const bool hasSelection = editor_.selected != kNoEntity && !editor_.inRuntime();
            if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, hasSelection))
                duplicateEntity(editor_.selected);
            if (ImGui::MenuItem("Delete", "Del", false, hasSelection))
                deleteEntity(editor_.selected);
            if (ImGui::MenuItem("Deselect", "Esc", false, editor_.selected != kNoEntity))
                editor_.selected = kNoEntity;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Create")) {
            drawCreateMenuItems(kNoEntity);
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("View")) {
            ImGui::MenuItem("Grid", "G", &editor_.showGrid);
            ImGui::MenuItem("Wireframe", "F1", &editor_.wireframe);
            ImGui::Separator();
            ImGui::MenuItem("Hierarchy", nullptr, &showHierarchy_);
            ImGui::MenuItem("Viewport", nullptr, &showViewport_);
            ImGui::MenuItem("Inspector", nullptr, &showInspector_);
            ImGui::MenuItem("Console", nullptr, &showConsole_);
            ImGui::MenuItem("Profiler", nullptr, &showProfiler_);
            ImGui::MenuItem("Assets", nullptr, &showAssets_);
            ImGui::Separator();
            if (ImGui::MenuItem("Reset Layout")) {
                resetLayout_ = true;
                showHierarchy_ = showViewport_ = showInspector_ = true;
                showConsole_ = showProfiler_ = showAssets_ = true;
                setStatus("Panel layout reset to the default arrangement");
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Help")) {
            if (ImGui::MenuItem("Controls")) showControls_ = true;
            ImGui::EndMenu();
        }
        // Runtime state, right-aligned in the menu bar.
        const char* state = editor_.isPlaying()  ? "PLAYING"
                            : editor_.isPaused() ? "PAUSED"
                                                 : "EDITING";
        const ImVec4 stateColor = editor_.isPlaying()  ? ImVec4{0.45f, 0.95f, 0.55f, 1.0f}
                                  : editor_.isPaused() ? ImVec4{0.98f, 0.80f, 0.35f, 1.0f}
                                                       : ImVec4{0.65f, 0.75f, 0.90f, 1.0f};
        const float textWidth = ImGui::CalcTextSize(state).x;
        ImGui::SetCursorPosX(ImGui::GetWindowWidth() - textWidth - 12.0f);
        ImGui::TextColored(stateColor, "%s", state);
        ImGui::EndMainMenuBar();

        if (showControls_) {
            ImGui::OpenPopup("Nebula Editor Controls");
            showControls_ = false;
        }
        if (ImGui::BeginPopupModal("Nebula Editor Controls", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(
                "Viewport\n"
                "  Hold Right Mouse   look around (WASD + Q/E move, Shift fast)\n"
                "  Mouse wheel        dolly\n"
                "  Left click         select entity (empty space deselects)\n"
                "  Drag gizmo handle  move / rotate / scale the selection\n"
                "  1 / 2 / 3          translate / rotate / scale gizmo\n"
                "  F                  focus camera on selection\n"
                "  G / F1             grid / wireframe\n"
                "  P                  play / pause / resume\n"
                "\n"
                "Editing\n"
                "  Ctrl+Z / Ctrl+Y    undo / redo\n"
                "  Ctrl+D             duplicate selection\n"
                "  Delete             delete selection (with children)\n"
                "  F2                 rename selection\n"
                "  Ctrl+S             save scene (toolbar path; load via File/toolbar)\n"
                "  Esc                deselect\n"
                "\n"
                "Hierarchy: drag an entity onto another to reparent it;\n"
                "drag it onto the empty area to move it to the root.\n"
                "Panels can be docked, tabbed and floated; View > Reset\n"
                "Layout restores the default arrangement.");
            ImGui::Separator();
            if (ImGui::Button("Close", ImVec2{120.0f, 0.0f})) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
    }

    // --- toolbar ------------------------------------------------------------------
    static constexpr float kToolbarHeight = 66.0f;
    static constexpr float kStatusHeight = 26.0f;

    void drawToolbar() {
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(ImVec2{viewport->WorkSize.x, kToolbarHeight});
        constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                                           ImGuiWindowFlags_NoDocking |
                                           ImGuiWindowFlags_NoBringToFrontOnFocus |
                                           ImGuiWindowFlags_NoNavFocus;
        ImGui::Begin("Toolbar", nullptr, flags);

        // Row 1: transport + scene file.
        const bool editing = editor_.runtime == RuntimeState::Editing;
        ImGui::BeginDisabled(!editing);
        if (ImGui::Button("Play")) play();
        ImGui::EndDisabled();
        tooltip("Snapshot the authored scene and simulate the copy");
        ImGui::SameLine();
        ImGui::BeginDisabled(!editor_.isPlaying());
        if (ImGui::Button("Pause")) pause();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!editor_.isPaused());
        if (ImGui::Button("Resume")) resume();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!editor_.isPaused());
        if (ImGui::Button("Step")) stepOnce();
        ImGui::EndDisabled();
        tooltip("Advance the paused simulation by one fixed step");
        ImGui::SameLine();
        ImGui::BeginDisabled(editing);
        if (ImGui::Button("Stop")) stop();
        ImGui::EndDisabled();
        tooltip("Discard the runtime snapshot and restore the authored scene");
        ImGui::SameLine();
        ImGui::BeginDisabled(editing);
        if (ImGui::Button("Reset (Authored)")) stop();
        ImGui::EndDisabled();
        tooltip("Reset = stop play and restore the authored scene exactly as authored.\n"
                "Press Play again to restart the simulation from that state.");

        ImGui::SameLine(0.0f, 18.0f);
        if (ImGui::Button("Save")) saveSceneToField();
        tooltip("Save the authored scene to the path on the right (Ctrl+S)");
        ImGui::SameLine();
        if (ImGui::Button("Load")) loadSceneFromField();
        tooltip("Load a scene from the path on the right.\n"
                "Stops play mode and clears undo history.");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(320.0f);
        ImGui::InputText("##ScenePath", scenePath_.data(), scenePath_.size());
        tooltip("Scene file path (.nebula), relative to the working directory");

        // Row 2: gizmo mode / space / snapping / view toggles.
        if (toggleButton("Translate (1)", editor_.gizmoMode == GizmoMode::Translate))
            editor_.gizmoMode = GizmoMode::Translate;
        ImGui::SameLine();
        if (toggleButton("Rotate (2)", editor_.gizmoMode == GizmoMode::Rotate))
            editor_.gizmoMode = GizmoMode::Rotate;
        ImGui::SameLine();
        if (toggleButton("Scale (3)", editor_.gizmoMode == GizmoMode::Scale))
            editor_.gizmoMode = GizmoMode::Scale;
        ImGui::SameLine(0.0f, 14.0f);
        if (toggleButton("World", editor_.gizmoSpace == GizmoSpace::World))
            editor_.gizmoSpace = GizmoSpace::World;
        tooltip("Gizmo handles align with the world axes");
        ImGui::SameLine();
        if (toggleButton("Local", editor_.gizmoSpace == GizmoSpace::Local))
            editor_.gizmoSpace = GizmoSpace::Local;
        tooltip("Gizmo handles align with the selected entity's rotation");
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::Checkbox("Snap", &editor_.snapEnabled);
        tooltip("Snap gizmo drags (and inspector positions) to the step on the right");
        ImGui::SameLine();
        // One snap field, showing the step for the current gizmo mode.
        float* snapValue = editor_.gizmoMode == GizmoMode::Translate ? &editor_.snapStep
                           : editor_.gizmoMode == GizmoMode::Rotate  ? &editor_.rotationSnapDegrees
                                                                     : &editor_.scaleSnapStep;
        const char* snapLabel = editor_.gizmoMode == GizmoMode::Translate ? "m"
                                : editor_.gizmoMode == GizmoMode::Rotate  ? "deg"
                                                                          : "x";
        ImGui::SetNextItemWidth(84.0f);
        if (ImGui::DragFloat("##SnapStep", snapValue, 0.01f, 0.001f, 100.0f, "%.3f"))
            *snapValue = std::max(0.001f, *snapValue);
        ImGui::SameLine();
        ImGui::TextDisabled("%s", snapLabel);
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::Checkbox("Grid", &editor_.showGrid);
        ImGui::SameLine();
        ImGui::Checkbox("Wireframe", &editor_.wireframe);
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::BeginDisabled(editor_.selected == kNoEntity);
        if (ImGui::Button("Focus (F)")) focusOnSelected();
        ImGui::EndDisabled();

        ImGui::End();
    }

    void focusOnSelected() {
        if (editor_.selected == kNoEntity) return;
        if (editor_.runtime == RuntimeState::Editing) {
            editor_.focusCameraOnSelected();
            return;
        }
        // While playing the authored camera must not move; aim the runtime
        // camera instead, keeping its current viewing direction.
        Scene* active = editor_.activeScene();
        const Entity* entity = active ? active->find(editor_.selected) : nullptr;
        if (!entity) return;
        const glm::vec3 target = active->worldPosition(editor_.selected);
        float distance = 6.0f;
        if (entity->mesh) distance = std::clamp(entity->mesh->bounds().radius() * 4.0f, 2.0f, 30.0f);
        Camera& camera = active->camera;
        camera.transform.position = target - camera.transform.forward() * distance;
        camera.lookAt(target);
    }

    // --- dockspace + panels ---------------------------------------------------------
    void drawDockspaceAndPanels(const Input& input, double frameSeconds) {
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        const ImVec2 hostPos{viewport->WorkPos.x, viewport->WorkPos.y + kToolbarHeight};
        const ImVec2 hostSize{viewport->WorkSize.x,
                              std::max(50.0f, viewport->WorkSize.y - kToolbarHeight - kStatusHeight)};
        ImGui::SetNextWindowPos(hostPos);
        ImGui::SetNextWindowSize(hostSize);
        constexpr ImGuiWindowFlags hostFlags =
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
            ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
            ImGuiWindowFlags_NoDocking;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0.0f, 0.0f});
        ImGui::Begin("DockHost", nullptr, hostFlags);
        ImGui::PopStyleVar();
        const ImGuiID dockspaceId = ImGui::GetID("NebulaDockspace");
        // Build the default layout on first run (no saved node) or on demand.
        // If imgui.ini already holds a layout, DockBuilderGetNode finds it
        // and the user's arrangement is left alone.
        if (resetLayout_ || ImGui::DockBuilderGetNode(dockspaceId) == nullptr) {
            buildDefaultLayout(dockspaceId, hostSize);
            resetLayout_ = false;
        }
        ImGui::DockSpace(dockspaceId, hostSize, ImGuiDockNodeFlags_None);
        ImGui::End();

        if (showHierarchy_) drawHierarchyPanel();
        if (showViewport_) drawViewportPanel(input, frameSeconds);
        if (showInspector_) drawInspectorPanel();
        if (showConsole_) drawConsolePanel();
        if (showProfiler_) drawProfilerPanel();
        if (showAssets_) drawAssetsPanel();
    }

    void buildDefaultLayout(ImGuiID dockspaceId, ImVec2 hostSize) {
        if (ImGui::DockBuilderGetNode(dockspaceId) != nullptr)
            ImGui::DockBuilderRemoveNode(dockspaceId);
        ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspaceId, hostSize);
        ImGuiID center = dockspaceId;
        ImGuiID left = 0;
        ImGuiID right = 0;
        ImGuiID bottom = 0;
        ImGui::DockBuilderSplitNode(center, ImGuiDir_Left, 0.19f, &left, &center);
        ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.26f, &right, &center);
        ImGui::DockBuilderSplitNode(center, ImGuiDir_Down, 0.30f, &bottom, &center);
        ImGui::DockBuilderDockWindow("Hierarchy", left);
        ImGui::DockBuilderDockWindow("Inspector", right);
        ImGui::DockBuilderDockWindow("Viewport", center);
        ImGui::DockBuilderDockWindow("Console", bottom);
        ImGui::DockBuilderDockWindow("Profiler", bottom);
        ImGui::DockBuilderDockWindow("Assets", bottom);
        ImGui::DockBuilderFinish(dockspaceId);
    }

    void drawStatusBar() {
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2{viewport->WorkPos.x,
                                       viewport->WorkPos.y + viewport->WorkSize.y - kStatusHeight});
        ImGui::SetNextWindowSize(ImVec2{viewport->WorkSize.x, kStatusHeight});
        constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                                           ImGuiWindowFlags_NoDocking |
                                           ImGuiWindowFlags_NoBringToFrontOnFocus |
                                           ImGuiWindowFlags_NoNavFocus;
        ImGui::Begin("StatusBar", nullptr, flags);
        if (statusIsError_)
            ImGui::TextColored(ImVec4{1.0f, 0.45f, 0.40f, 1.0f}, "%s", status_.c_str());
        else
            ImGui::TextUnformatted(status_.c_str());
        const std::string right = std::format("Scene '{}'  |  {} entities  |  {:.0f} FPS",
                                              scene_.name, scene_.size(),
                                              static_cast<double>(ImGui::GetIO().Framerate));
        ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::CalcTextSize(right.c_str()).x - 12.0f);
        ImGui::TextDisabled("%s", right.c_str());
        ImGui::End();
    }

    // Global shortcuts. Typing in a text field must never trigger them:
    // WantTextInput covers text editing, IsAnyItemActive covers an ongoing
    // slider/drag edit. Camera keys live in the viewport panel, which knows
    // whether the viewport is hovered/focused.
    void handleShortcuts(const Input& input) {
        const ImGuiIO& io = ImGui::GetIO();
        const bool typing = io.WantTextInput || ImGui::IsAnyItemActive();
        if (typing || looking_ || gizmoDragging_) return;
        if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) return;
        const bool ctrl = input.isDown(Key::Control);
        if (ctrl && input.wasPressed(Key::Z)) {
            if (input.isDown(Key::Shift)) redo();
            else undo();
        }
        if (ctrl && input.wasPressed(Key::Y)) redo();
        if (ctrl && input.wasPressed(Key::D)) duplicateEntity(editor_.selected);
        if (ctrl && input.wasPressed(Key::S)) saveSceneToField();
        // Ctrl+O has no engine Key; Load is on the toolbar / File menu.
        if (input.wasPressed(Key::Delete) && !editor_.inRuntime())
            deleteEntity(editor_.selected);
        if (input.wasPressed(Key::F2) && editor_.selected != kNoEntity && !editor_.inRuntime())
            requestRename(editor_.selected);
        if (input.wasPressed(Key::Escape)) editor_.selected = kNoEntity;
    }

    // --- viewport panel ---------------------------------------------------------------
    // The scene image comes from EditorUi's offscreen target. UV choice: the
    // renderer draws with a negative-height Vulkan viewport, which flips Y
    // into the framebuffer, so the top of the scene lands in row 0 of the
    // image. Sampling that image in ImGui with the default UVs (v=0 at the
    // top of the quad, and Vulkan v=0 is the first row in memory) therefore
    // shows the scene upright. If a smoke screenshot ever shows it upside
    // down, flip to uv0=(0,1), uv1=(1,0) here.
    void drawViewportPanel(const Input& input, double frameSeconds) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0.0f, 0.0f});
        const bool open = ImGui::Begin("Viewport", &showViewport_,
                                       ImGuiWindowFlags_NoScrollbar |
                                           ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();
        if (!open) {
            ImGui::End();
            return;
        }
        const ImVec2 imagePos = ImGui::GetCursorScreenPos();
        const ImVec2 imageSize = ImGui::GetContentRegionAvail();
        viewportRectMin_ = imagePos;
        viewportRectSize_ = imageSize;
        if (imageSize.x > 1.0f && imageSize.y > 1.0f) {
            viewportAspect_ = imageSize.x / imageSize.y;
            // Report the panel size in pixels; EditorUi resizes its
            // offscreen target for the next frame.
            const float scale = ui_.displayScale();
            ui_.setViewportExtent(Extent{
                static_cast<std::uint32_t>(std::max(1.0f, std::round(imageSize.x * scale))),
                static_cast<std::uint32_t>(std::max(1.0f, std::round(imageSize.y * scale)))});
        }

        const std::uint64_t textureId = ui_.viewportTextureId();
        if (textureId != 0 && imageSize.x > 1.0f && imageSize.y > 1.0f) {
            ImGui::Image((ImTextureID)textureId, imageSize); // default UVs: see above
        } else {
            ImGui::Dummy(imageSize);
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const char* text = "Viewport initialising...";
            const ImVec2 textSize = ImGui::CalcTextSize(text);
            draw->AddText(ImVec2{imagePos.x + (imageSize.x - textSize.x) * 0.5f,
                                 imagePos.y + (imageSize.y - textSize.y) * 0.5f},
                          ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
        }

        const bool windowHovered = ImGui::IsWindowHovered();
        const bool windowFocused = ImGui::IsWindowFocused();
        const ImVec2 mouse = ImGui::GetMousePos();
        const bool mouseInImage = mouse.x >= imagePos.x && mouse.y >= imagePos.y &&
                                  mouse.x < imagePos.x + imageSize.x &&
                                  mouse.y < imagePos.y + imageSize.y;
        viewportHovered_ = windowHovered && mouseInImage;
        viewportFocused_ = windowFocused;

        updateViewportInput(input, frameSeconds, mouse);
        drawGizmoOverlay(mouse);
        drawViewportOverlay(imagePos, imageSize);
        ImGui::End();
    }

    void drawViewportOverlay(ImVec2 imagePos, ImVec2 imageSize) {
        ImDrawList* draw = ImGui::GetWindowDrawList();
        const Extent extent = ui_.viewportExtent();
        const char* state = editor_.isPlaying()  ? "PLAYING"
                            : editor_.isPaused() ? "PAUSED"
                                                 : "EDITING";
        std::string line = std::format("{}  |  {} x {}  |  {} draw calls", state, extent.width,
                                       extent.height, renderer_.stats().drawCalls);
        if (const Entity* selected = editor_.activeScene()->find(editor_.selected))
            line += std::format("  |  selected: {}", selected->name);
        if (editor_.inRuntime()) line += "  |  gizmo hidden while playing";
        const ImVec2 textSize = ImGui::CalcTextSize(line.c_str());
        const ImVec2 boxMin{imagePos.x + 8.0f, imagePos.y + 8.0f};
        draw->AddRectFilled(boxMin, ImVec2{boxMin.x + textSize.x + 12.0f,
                                           boxMin.y + textSize.y + 8.0f},
                            IM_COL32(10, 12, 18, 170), 4.0f);
        draw->AddText(ImVec2{boxMin.x + 6.0f, boxMin.y + 4.0f}, IM_COL32(220, 230, 245, 255),
                      line.c_str());
        const char* hint = "RMB look + WASD/QE  |  wheel dolly  |  click select  |  "
                           "1/2/3 gizmo  |  F focus  |  P play/pause";
        const ImVec2 hintSize = ImGui::CalcTextSize(hint);
        if (hintSize.x + 24.0f < imageSize.x) {
            const ImVec2 hintPos{imagePos.x + 8.0f,
                                 imagePos.y + imageSize.y - hintSize.y - 8.0f};
            draw->AddRectFilled(ImVec2{hintPos.x - 6.0f, hintPos.y - 4.0f},
                                ImVec2{hintPos.x + hintSize.x + 6.0f,
                                       hintPos.y + hintSize.y + 4.0f},
                                IM_COL32(10, 12, 18, 140), 4.0f);
            draw->AddText(hintPos, IM_COL32(170, 185, 205, 255), hint);
        }
    }

    // Camera, picking and gizmo-drag input. Everything here is gated on the
    // viewport being hovered/focused (or a look/drag already in progress),
    // and on ImGui not capturing the keyboard for a text field, so typing in
    // the inspector can never move the camera.
    void updateViewportInput(const Input& input, double frameSeconds, ImVec2 mouse) {
        Scene* active = editor_.activeScene();
        if (!active) return;
        Camera& camera = active->camera;
        const bool typing = ImGui::GetIO().WantTextInput;
        const float dt = static_cast<float>(frameSeconds);

        // --- gizmo drag (started in drawGizmoOverlay's hit test below) ---
        if (gizmoDragging_) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                editor_.applyGizmoDrag(
                    glm::vec2{mouse.x - gizmoDragStart_.x, mouse.y - gizmoDragStart_.y},
                    camera.transform.right(), camera.transform.up(), gizmoDragWorldPerPixel_);
            } else {
                editor_.endGizmoDrag();
                gizmoDragging_ = false;
                if (const Entity* entity = scene_.find(editor_.selected))
                    setStatus(std::format("Moved '{}' to ({:.2f}, {:.2f}, {:.2f})", entity->name,
                                          entity->transform.position.x,
                                          entity->transform.position.y,
                                          entity->transform.position.z));
            }
            return; // no camera/pick while dragging a handle
        }

        // --- right-mouse look ---
        if (!looking_ && viewportHovered_ && !typing &&
            ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            looking_ = true;
            window_.setRelativeMouse(true);
        }
        if (looking_) {
            if (input.wasPressed(Key::Escape) || !input.mouseDown(MouseButton::Right)) {
                looking_ = false;
                window_.setRelativeMouse(false);
            } else {
                camera.rotate(-input.mouseDeltaX() * 0.12f, -input.mouseDeltaY() * 0.12f);
            }
        }

        // --- movement keys: while looking, or while the viewport is focused ---
        if (!typing && (looking_ || viewportFocused_)) {
            const float speed = (input.isDown(Key::Shift) ? 14.0f : 4.5f) * dt;
            glm::vec3 move{0.0f};
            if (input.isDown(Key::W)) move.z -= 1.0f;
            if (input.isDown(Key::S) && !input.isDown(Key::Control)) move.z += 1.0f;
            if (input.isDown(Key::A)) move.x -= 1.0f;
            if (input.isDown(Key::D) && !input.isDown(Key::Control)) move.x += 1.0f;
            if (input.isDown(Key::E)) move.y += 1.0f;
            if (input.isDown(Key::Q)) move.y -= 1.0f;
            if (glm::length(move) > 0.0f) camera.moveLocal(glm::normalize(move) * speed);
        }
        if (viewportHovered_ && !looking_ && input.wheelDelta() != 0.0f)
            camera.moveLocal({0.0f, 0.0f, -input.wheelDelta() * 0.6f});

        // --- viewport shortcuts ---
        if (!typing && (viewportHovered_ || viewportFocused_) && !looking_) {
            if (input.wasPressed(Key::Num1)) editor_.gizmoMode = GizmoMode::Translate;
            if (input.wasPressed(Key::Num2)) editor_.gizmoMode = GizmoMode::Rotate;
            if (input.wasPressed(Key::Num3)) editor_.gizmoMode = GizmoMode::Scale;
            if (input.wasPressed(Key::F)) focusOnSelected();
            if (input.wasPressed(Key::G)) editor_.showGrid = !editor_.showGrid;
            if (input.wasPressed(Key::F1)) editor_.wireframe = !editor_.wireframe;
            if (input.wasPressed(Key::P)) {
                if (editor_.runtime == RuntimeState::Editing) play();
                else if (editor_.isPlaying()) pause();
                else resume();
            }
        }

        // --- click picking: press records, release picks if it was a click ---
        if (viewportHovered_ && !looking_ && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            pickCandidate_ = true;
            pickPressPos_ = mouse;
            // A press on a gizmo handle starts a drag instead of a pick;
            // drawGizmoOverlay runs after this and may claim the press.
            pickPressOnGizmo_ = false;
        }
        if (pickCandidate_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            pickCandidate_ = false;
            const float moved = std::abs(mouse.x - pickPressPos_.x) +
                                std::abs(mouse.y - pickPressPos_.y);
            if (!pickPressOnGizmo_ && !looking_ && moved < 5.0f && viewportHovered_ &&
                       viewportRectSize_.x > 1.0f && viewportRectSize_.y > 1.0f) {
                const glm::vec2 ndc{
                    (mouse.x - viewportRectMin_.x) / viewportRectSize_.x * 2.0f - 1.0f,
                    1.0f - (mouse.y - viewportRectMin_.y) / viewportRectSize_.y * 2.0f};
                if (editor_.pickAndSelect(ndc, viewportAspect_)) {
                    if (const Entity* entity = active->find(editor_.selected))
                        setStatus(std::format("Selected '{}'", entity->name));
                } else {
                    editor_.selected = kNoEntity;
                    setStatus("Selection cleared");
                }
            }
        }
    }

    // Project a world point into viewport-panel points. False when behind
    // the camera. The projection matrix has no Y flip (the renderer flips
    // in the viewport), so NDC +Y up maps to panel Y down here.
    bool projectToViewport(glm::vec3 world, ImVec2& out) const {
        const Scene* active = editor_.activeScene();
        if (!active || viewportRectSize_.x <= 1.0f || viewportRectSize_.y <= 1.0f) return false;
        const glm::mat4 viewProjection =
            active->camera.projectionMatrix(viewportAspect_) * active->camera.viewMatrix();
        const glm::vec4 clip = viewProjection * glm::vec4{world, 1.0f};
        if (clip.w <= 0.0001f) return false;
        const glm::vec3 ndc = glm::vec3{clip} / clip.w;
        out = ImVec2{viewportRectMin_.x + (ndc.x * 0.5f + 0.5f) * viewportRectSize_.x,
                     viewportRectMin_.y + (0.5f - ndc.y * 0.5f) * viewportRectSize_.y};
        return true;
    }

    glm::quat worldRotation(const Scene& scene, EntityId id) const {
        const glm::mat4 world = scene.worldMatrix(id);
        glm::mat3 rotation{world};
        // Strip scale so the quaternion is a pure rotation.
        for (int column = 0; column < 3; ++column) {
            const float length = glm::length(rotation[column]);
            if (length > 0.0001f) rotation[column] /= length;
        }
        return glm::normalize(glm::quat_cast(rotation));
    }

    // Visual gizmo: axis handles projected to panel points and drawn with
    // the window draw list. Translate/scale are lines with end handles,
    // rotate is three projected rings. Hit-testing uses gizmo::hitTestAxis
    // for the line handles and point-to-segment distance for the rings.
    // Dragging feeds the total mouse delta to the Editor session API, so
    // snapping lands on exact values. Hidden while playing/paused: the
    // authored scene must not change mid-simulation (the Editor would
    // refuse the drag anyway; hiding the handles says so honestly).
    void drawGizmoOverlay(ImVec2 mouse) {
        gizmoHoverAxis_ = GizmoAxis::None;
        if (editor_.runtime != RuntimeState::Editing || editor_.selected == kNoEntity) return;
        const Entity* entity = scene_.find(editor_.selected);
        if (!entity) return;
        const glm::vec3 originWorld = scene_.worldPosition(editor_.selected);
        ImVec2 origin;
        if (!projectToViewport(originWorld, origin)) return;

        const Camera& camera = scene_.camera;
        const float distance = std::max(0.1f, glm::length(camera.transform.position - originWorld));
        const float halfFovTan =
            std::tan(glm::radians(camera.fovYDegrees) * 0.5f);
        // Handle length ~16% of the viewport height at the entity's depth,
        // so the gizmo keeps a constant screen size at any distance.
        const float gizmoLength = 2.0f * distance * halfFovTan * 0.16f;
        gizmoWorldPerPixel_ =
            viewportRectSize_.y > 1.0f
                ? 2.0f * distance * halfFovTan / viewportRectSize_.y
                : 0.01f;

        const glm::quat rotation = worldRotation(scene_, editor_.selected);
        constexpr std::array<GizmoAxis, 3> axes{GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z};
        constexpr std::array<ImU32, 3> axisColors{IM_COL32(235, 70, 60, 255),
                                                  IM_COL32(80, 205, 90, 255),
                                                  IM_COL32(70, 130, 245, 255)};
        constexpr std::array<const char*, 3> axisLabels{"X", "Y", "Z"};
        std::array<ImVec2, 3> ends{};
        std::array<glm::vec3, 3> directions{};
        for (std::size_t i = 0; i < 3; ++i) {
            directions[i] = gizmo::axisDirection(axes[i], rotation, editor_.gizmoSpace);
            if (!projectToViewport(originWorld + directions[i] * gizmoLength, ends[i]))
                ends[i] = origin;
        }

        // --- hit test ---
        if (viewportHovered_ && !looking_) {
            if (editor_.gizmoMode == GizmoMode::Rotate) {
                float best = 9.0f; // pixels
                for (std::size_t i = 0; i < 3; ++i) {
                    const float d = ringDistance(mouse, originWorld, directions[i], gizmoLength);
                    if (d < best) {
                        best = d;
                        gizmoHoverAxis_ = axes[i];
                    }
                }
            } else {
                const std::array<glm::vec2, 3> glmEnds{
                    glm::vec2{ends[0].x, ends[0].y}, glm::vec2{ends[1].x, ends[1].y},
                    glm::vec2{ends[2].x, ends[2].y}};
                gizmoHoverAxis_ = gizmo::hitTestAxis(glm::vec2{mouse.x, mouse.y},
                                                     glm::vec2{origin.x, origin.y}, glmEnds, 9.0f);
            }
        }
        const GizmoAxis activeAxis = gizmoDragging_ ? gizmoDragAxis_ : gizmoHoverAxis_;

        // --- start a drag on press ---
        if (!gizmoDragging_ && viewportHovered_ && !looking_ &&
            gizmoHoverAxis_ != GizmoAxis::None &&
            ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (editor_.beginGizmoDrag(gizmoHoverAxis_)) {
                gizmoDragging_ = true;
                gizmoDragAxis_ = gizmoHoverAxis_;
                editor_.gizmoAxis = gizmoHoverAxis_;
                gizmoDragStart_ = mouse;
                gizmoDragWorldPerPixel_ = gizmoWorldPerPixel_;
                pickCandidate_ = false; // this press is a drag, not a pick
                pickPressOnGizmo_ = true;
            }
        }

        // --- draw ---
        ImDrawList* draw = ImGui::GetWindowDrawList();
        for (std::size_t i = 0; i < 3; ++i) {
            const bool highlighted = axes[i] == activeAxis;
            const ImU32 color = highlighted ? IM_COL32(255, 230, 120, 255) : axisColors[i];
            const float thickness = highlighted ? 3.5f : 2.5f;
            if (editor_.gizmoMode == GizmoMode::Rotate) {
                drawRing(draw, originWorld, directions[i], gizmoLength, color, thickness);
                // Small tick at the axis end so the ring's axis is identifiable.
                draw->AddLine(origin, ends[i], color, 1.0f);
            } else {
                draw->AddLine(origin, ends[i], color, thickness);
                if (editor_.gizmoMode == GizmoMode::Scale) {
                    const float half = highlighted ? 6.0f : 5.0f;
                    draw->AddRectFilled(ImVec2{ends[i].x - half, ends[i].y - half},
                                        ImVec2{ends[i].x + half, ends[i].y + half}, color, 1.0f);
                } else {
                    draw->AddCircleFilled(ends[i], highlighted ? 6.0f : 5.0f, color);
                }
            }
            draw->AddText(ImVec2{ends[i].x + 7.0f, ends[i].y - 7.0f}, color, axisLabels[i]);
        }
        draw->AddCircleFilled(origin, 4.0f, IM_COL32(240, 240, 240, 255));
        if (gizmoDragging_) {
            const char* mode = editor_.gizmoMode == GizmoMode::Translate ? "Translate"
                               : editor_.gizmoMode == GizmoMode::Rotate  ? "Rotate"
                                                                         : "Scale";
            const std::string text = std::format(
                "{} {} ({}{})", mode,
                axisLabels[static_cast<std::size_t>(
                    gizmoDragAxis_ == GizmoAxis::X ? 0 : gizmoDragAxis_ == GizmoAxis::Y ? 1 : 2)],
                editor_.gizmoSpace == GizmoSpace::Local ? "local" : "world",
                editor_.gizmoMode == GizmoMode::Translate ? "" : ", drag horizontally");
            draw->AddText(ImVec2{origin.x + 12.0f, origin.y + 12.0f},
                          IM_COL32(255, 230, 120, 255), text.c_str());
        }
    }

    // Ring points for one rotate handle: a circle in the plane perpendicular
    // to the axis, projected to panel points. Segments behind the camera are
    // dropped by the caller checking the projected point count.
    std::vector<ImVec2> ringPoints(glm::vec3 originWorld, glm::vec3 axis, float radius) const {
        const glm::vec3 helper =
            std::abs(axis.y) < 0.9f ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
        const glm::vec3 u = glm::normalize(glm::cross(axis, helper));
        const glm::vec3 v = glm::cross(axis, u);
        std::vector<ImVec2> points;
        points.reserve(49);
        for (int i = 0; i <= 48; ++i) {
            const float angle = static_cast<float>(i) / 48.0f * 2.0f *
                                static_cast<float>(std::numbers::pi);
            const glm::vec3 world =
                originWorld + (u * std::cos(angle) + v * std::sin(angle)) * radius;
            ImVec2 point;
            if (!projectToViewport(world, point)) return {};
            points.push_back(point);
        }
        return points;
    }

    float ringDistance(ImVec2 mouse, glm::vec3 originWorld, glm::vec3 axis, float radius) const {
        const std::vector<ImVec2> points = ringPoints(originWorld, axis, radius);
        float best = 1.0e9f;
        for (std::size_t i = 1; i < points.size(); ++i) {
            best = std::min(best, gizmo::distancePointToSegment(
                                      glm::vec2{mouse.x, mouse.y},
                                      glm::vec2{points[i - 1].x, points[i - 1].y},
                                      glm::vec2{points[i].x, points[i].y}));
        }
        return best;
    }

    void drawRing(ImDrawList* draw, glm::vec3 originWorld, glm::vec3 axis, float radius,
                  ImU32 color, float thickness) const {
        const std::vector<ImVec2> points = ringPoints(originWorld, axis, radius);
        if (points.size() < 2) return;
        draw->AddPolyline(points.data(), static_cast<int>(points.size()), color,
                          ImDrawFlags_None, thickness);
    }

    // --- hierarchy panel --------------------------------------------------------------
    // Shows the active scene: the runtime snapshot while playing (read-only),
    // the authored scene while editing. Mutations are deferred to the end of
    // the panel (pendingAction_) because deleting/duplicating mid-tree-walk
    // would invalidate the iteration.
    enum class HierarchyAction {
        None,
        Delete,
        Duplicate,
        Rename,
        CreateChildPrimitive,
        CreateChildLight,
        CreateChildEmpty,
        Reparent,
    };
    struct PendingHierarchyAction {
        HierarchyAction kind = HierarchyAction::None;
        EntityId id = kNoEntity;
        EntityId parent = kNoEntity;
        std::string param;
        LightType lightType = LightType::Point;
    };
    PendingHierarchyAction pendingAction_;

    void requestRename(EntityId id) {
        const Entity* entity = scene_.find(id);
        if (!entity) return;
        renameTarget_ = id;
        copyToBuffer(renameBuffer_, entity->name);
        renamePopupRequested_ = true;
    }

    void drawHierarchyPanel() {
        if (!ImGui::Begin("Hierarchy", &showHierarchy_)) {
            ImGui::End();
            return;
        }
        const bool runtime = editor_.inRuntime();
        if (runtime)
            ImGui::TextColored(ImVec4{0.98f, 0.80f, 0.35f, 1.0f},
                               "Runtime scene (read-only while playing)");
        ImGui::BeginDisabled(runtime);
        if (ImGui::SmallButton("+ Cube")) createPrimitive("Cube");
        ImGui::SameLine();
        if (ImGui::SmallButton("+ Sphere")) createPrimitive("Sphere");
        ImGui::SameLine();
        if (ImGui::SmallButton("+ Light")) createLightOfType(LightType::Point);
        ImGui::SameLine();
        if (ImGui::SmallButton("+ Empty")) createEmpty();
        ImGui::EndDisabled();
        ImGui::Separator();

        Scene* active = editor_.activeScene();
        if (active) {
            // Roots: no parent, or a parent id that no longer exists.
            std::vector<EntityId> roots;
            for (const Entity& entity : active->entities()) {
                if (entity.parent == kNoEntity || !active->find(entity.parent))
                    roots.push_back(entity.id);
            }
            for (const EntityId id : roots) drawEntityNode(*active, id, runtime);
            if (roots.empty()) ImGui::TextDisabled("Scene is empty. Create something above.");

            // Empty area below the tree: click deselects, drop unparents.
            const ImVec2 remaining = ImGui::GetContentRegionAvail();
            {
                const float zoneHeight = std::max(remaining.y, 26.0f);
                const ImVec2 zonePos = ImGui::GetCursorScreenPos();
                ImGui::InvisibleButton("##HierarchyEmpty",
                                       ImVec2{std::max(remaining.x, 10.0f), zoneHeight});
                ImDrawList* draw = ImGui::GetWindowDrawList();
                const char* zoneText = "Drop here to move to scene root";
                const ImVec2 zoneTextSize = ImGui::CalcTextSize(zoneText);
                draw->AddText(ImVec2{zonePos.x + 6.0f,
                                     zonePos.y + (zoneHeight > 40.0f ? 4.0f : (zoneHeight - zoneTextSize.y) * 0.5f)},
                              ImGui::GetColorU32(ImGuiCol_TextDisabled), zoneText);
                if (ImGui::IsItemClicked()) editor_.selected = kNoEntity;
                if (!runtime && ImGui::BeginDragDropTarget()) {
                    if (const ImGuiPayload* payload =
                            ImGui::AcceptDragDropPayload("NEBULA_ENTITY")) {
                        const EntityId dragged =
                            *static_cast<const EntityId*>(payload->Data);
                        pendingAction_ = {HierarchyAction::Reparent, dragged, kNoEntity, {},
                                          LightType::Point};
                    }
                    ImGui::EndDragDropTarget();
                }
            }
        }
        ImGui::End();

        executePendingHierarchyAction();
    }

    void drawEntityNode(Scene& scene, EntityId id, bool runtime) {
        const Entity* entity = scene.find(id);
        if (!entity) return;
        std::vector<EntityId> children;
        for (const Entity& candidate : scene.entities())
            if (candidate.parent == id) children.push_back(candidate.id);

        ImGui::PushID(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(id)));
        // Visibility toggle (authored scene only; disabled while playing).
        ImGui::BeginDisabled(runtime);
        if (ImGui::SmallButton(entity->visible ? "Hide" : "Show")) {
            const bool visible = !entity->visible;
            instantEdit(visible ? "Show Entity" : "Hide Entity",
                        [&] { editor_.setVisible(id, visible); });
        }
        ImGui::EndDisabled();
        tooltip(entity->visible ? "Hide this entity" : "Show this entity");
        ImGui::SameLine();

        std::string label = entity->name;
        if (entity->mesh) label += "  [" + entity->mesh->name + "]";
        if (entity->light)
            label += std::format("  [{} Light]", lightTypeName(entity->light->type));
        if (entity->editorOnly) label += "  [editor]";
        if (!entity->visible) label += "  (hidden)";

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow |
                                   ImGuiTreeNodeFlags_SpanAvailWidth |
                                   ImGuiTreeNodeFlags_DefaultOpen;
        if (children.empty()) flags |= ImGuiTreeNodeFlags_Leaf;
        if (editor_.selected == id) flags |= ImGuiTreeNodeFlags_Selected;
        const bool nodeOpen = ImGui::TreeNodeEx(label.c_str(), flags);
        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) editor_.selected = id;

        // Drag to reparent. The payload is just the entity id.
        if (!runtime && ImGui::BeginDragDropSource(ImGuiDragDropFlags_None)) {
            ImGui::SetDragDropPayload("NEBULA_ENTITY", &id, sizeof(id));
            ImGui::Text("Move '%s'", entity->name.c_str());
            ImGui::EndDragDropSource();
        }
        if (!runtime && ImGui::BeginDragDropTarget()) {
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload("NEBULA_ENTITY")) {
                const EntityId dragged = *static_cast<const EntityId*>(payload->Data);
                if (dragged != id)
                    pendingAction_ = {HierarchyAction::Reparent, dragged, id, {},
                                      LightType::Point};
            }
            ImGui::EndDragDropTarget();
        }

        if (ImGui::BeginPopupContextItem()) {
            editor_.selected = id;
            ImGui::BeginDisabled(runtime);
            if (ImGui::MenuItem("Rename", "F2"))
                pendingAction_ = {HierarchyAction::Rename, id, kNoEntity, {}, LightType::Point};
            if (ImGui::MenuItem("Duplicate", "Ctrl+D"))
                pendingAction_ = {HierarchyAction::Duplicate, id, kNoEntity, {},
                                  LightType::Point};
            if (ImGui::MenuItem("Delete", "Del"))
                pendingAction_ = {HierarchyAction::Delete, id, kNoEntity, {}, LightType::Point};
            ImGui::Separator();
            if (ImGui::BeginMenu("Create Child")) {
                for (const char* primitive : kPrimitiveNames) {
                    if (ImGui::MenuItem(primitive))
                        pendingAction_ = {HierarchyAction::CreateChildPrimitive, id, kNoEntity,
                                          primitive, LightType::Point};
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Point Light"))
                    pendingAction_ = {HierarchyAction::CreateChildLight, id, kNoEntity, {},
                                      LightType::Point};
                if (ImGui::MenuItem("Spot Light"))
                    pendingAction_ = {HierarchyAction::CreateChildLight, id, kNoEntity, {},
                                      LightType::Spot};
                if (ImGui::MenuItem("Empty Entity"))
                    pendingAction_ = {HierarchyAction::CreateChildEmpty, id, kNoEntity, {},
                                      LightType::Point};
                ImGui::EndMenu();
            }
            ImGui::EndDisabled();
            if (runtime) ImGui::TextDisabled("Stop play mode to edit the hierarchy");
            ImGui::EndPopup();
        }

        if (nodeOpen) {
            for (const EntityId child : children) drawEntityNode(scene, child, runtime);
            ImGui::TreePop();
        }
        ImGui::PopID();
    }

    void executePendingHierarchyAction() {
        const PendingHierarchyAction action = pendingAction_;
        pendingAction_ = {};
        switch (action.kind) {
        case HierarchyAction::None: break;
        case HierarchyAction::Delete: deleteEntity(action.id); break;
        case HierarchyAction::Duplicate: duplicateEntity(action.id); break;
        case HierarchyAction::Rename: requestRename(action.id); break;
        case HierarchyAction::CreateChildPrimitive:
            createPrimitive(action.param, action.id);
            break;
        case HierarchyAction::CreateChildLight:
            createLightOfType(action.lightType, action.id);
            break;
        case HierarchyAction::CreateChildEmpty: createEmpty(action.id); break;
        case HierarchyAction::Reparent: {
            const Entity* entity = scene_.find(action.id);
            const std::string name = entity ? entity->name : std::string{"entity"};
            bool ok = false;
            instantEdit("Reparent " + name, [&] { ok = editor_.reparent(action.id, action.parent); });
            if (ok) {
                const Entity* parent = scene_.find(action.parent);
                setStatus(parent ? std::format("Moved '{}' under '{}'", name, parent->name)
                                 : std::format("Moved '{}' to the scene root", name));
            } else {
                setStatus(std::format("Cannot move '{}' there (it would create a cycle)", name),
                          true);
            }
            break;
        }
        }
    }

    void drawRenamePopup() {
        if (renamePopupRequested_) {
            ImGui::OpenPopup("Rename Entity");
            renamePopupRequested_ = false;
        }
        if (ImGui::BeginPopupModal("Rename Entity", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::SetNextItemWidth(280.0f);
            const bool entered = ImGui::InputText("##Rename", renameBuffer_.data(),
                                                  renameBuffer_.size(),
                                                  ImGuiInputTextFlags_EnterReturnsTrue);
            const bool confirm = entered || ImGui::Button("Rename", ImVec2{110.0f, 0.0f});
            ImGui::SameLine();
            const bool cancel = ImGui::Button("Cancel", ImVec2{110.0f, 0.0f});
            if (confirm) {
                const std::string name = renameBuffer_.data();
                if (!name.empty()) {
                    instantEdit("Rename Entity",
                                [&] { (void)editor_.renameEntity(renameTarget_, name); });
                    setStatus(std::format("Renamed entity to '{}'", name));
                }
                ImGui::CloseCurrentPopup();
            } else if (cancel) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }

    // --- inspector panel ----------------------------------------------------------------
    // Field helpers: one pattern for every continuous edit. The widget runs,
    // editBegin() opens an undo transaction on activation (before the setter
    // runs, so the pre-state is original), the setter applies while the
    // value changes, editEnd() closes the transaction on deactivation.
    template <typename Apply>
    void dragVec3Field(const char* label, glm::vec3 value, float speed,
                       const std::string& action, Apply&& apply) {
        const bool changed = ImGui::DragFloat3(label, &value.x, speed, 0.0f, 0.0f, "%.3f");
        editBegin(label, action);
        if (changed) apply(value);
        editEnd(label);
    }
    template <typename Apply>
    void dragVec2Field(const char* label, glm::vec2 value, float speed,
                       const std::string& action, Apply&& apply) {
        const bool changed = ImGui::DragFloat2(label, &value.x, speed, 0.0f, 0.0f, "%.3f");
        editBegin(label, action);
        if (changed) apply(value);
        editEnd(label);
    }
    template <typename Apply>
    void dragFloatField(const char* label, float value, float speed, float min, float max,
                        const std::string& action, Apply&& apply) {
        const bool changed = ImGui::DragFloat(label, &value, speed, min, max, "%.3f");
        editBegin(label, action);
        if (changed) apply(value);
        editEnd(label);
    }
    template <typename Apply>
    void dragIntField(const char* label, int value, float speed, int min, int max,
                      const std::string& action, Apply&& apply) {
        const bool changed = ImGui::DragInt(label, &value, speed, min, max);
        editBegin(label, action);
        if (changed) apply(value);
        editEnd(label);
    }
    template <typename Apply>
    void sliderField(const char* label, float value, float min, float max,
                     const std::string& action, Apply&& apply) {
        const bool changed = ImGui::SliderFloat(label, &value, min, max, "%.3f");
        editBegin(label, action);
        if (changed) apply(value);
        editEnd(label);
    }
    // Engine colours are linear; ImGui colour pickers display sRGB. Convert
    // on the way in and out so the picker shows the colour that is rendered
    // and the stored value stays linear (alpha is not colour, never converted).
    static float linearToSrgb(float value) {
        value = std::max(value, 0.0f);
        return value <= 0.0031308f ? value * 12.92f
                                   : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
    }
    static float srgbToLinear(float value) {
        value = std::max(value, 0.0f);
        return value <= 0.04045f ? value / 12.92f
                                 : std::pow((value + 0.055f) / 1.055f, 2.4f);
    }
    template <typename Apply>
    void color3Field(const char* label, glm::vec3 value, const std::string& action,
                     Apply&& apply) {
        glm::vec3 srgb{linearToSrgb(value.x), linearToSrgb(value.y), linearToSrgb(value.z)};
        const bool changed = ImGui::ColorEdit3(label, &srgb.x);
        editBegin(label, action);
        if (changed)
            apply(glm::vec3{srgbToLinear(srgb.x), srgbToLinear(srgb.y), srgbToLinear(srgb.z)});
        editEnd(label);
    }
    template <typename Apply>
    void color4Field(const char* label, glm::vec4 value, const std::string& action,
                     Apply&& apply) {
        glm::vec4 srgb{linearToSrgb(value.x), linearToSrgb(value.y), linearToSrgb(value.z),
                       value.w};
        const bool changed = ImGui::ColorEdit4(label, &srgb.x);
        editBegin(label, action);
        if (changed)
            apply(glm::vec4{srgbToLinear(srgb.x), srgbToLinear(srgb.y), srgbToLinear(srgb.z),
                            srgb.w});
        editEnd(label);
    }

    static bool textureHasAlpha(const TexturePtr& texture) {
        if (!texture) return false;
        for (std::size_t i = 3; i < texture->pixels.size(); i += 4)
            if (texture->pixels[i] < 250) return true;
        return false;
    }

    void drawInspectorPanel() {
        if (!ImGui::Begin("Inspector", &showInspector_)) {
            ImGui::End();
            return;
        }
        const EntityId id = editor_.selected;
        Scene* active = editor_.activeScene();
        const Entity* display = (active && id != kNoEntity) ? active->find(id) : nullptr;
        if (!display) {
            ImGui::TextDisabled("Nothing selected.");
            ImGui::TextWrapped("Click an entity in the viewport or hierarchy to inspect it. "
                               "Scene-wide settings are below.");
            ImGui::Separator();
            drawSceneSettings();
            ImGui::End();
            return;
        }
        const bool runtime = editor_.inRuntime();
        if (runtime)
            ImGui::TextColored(ImVec4{0.98f, 0.80f, 0.35f, 1.0f},
                               "Playing: showing runtime values, editing disabled. "
                               "Stop to edit the authored scene.");
        // All edits below target the authored scene through Editor setters;
        // while playing the whole panel is disabled (and the Editor would
        // refuse the mutations anyway).
        ImGui::BeginDisabled(runtime);

        // Name + visibility.
        if (nameBufferOwner_ != id ||
            (!nameFieldWasActive_ && display->name != nameBuffer_.data())) {
            copyToBuffer(nameBuffer_, display->name);
            nameBufferOwner_ = id;
        }
        ImGui::SetNextItemWidth(-1.0f);
        const bool nameEntered = ImGui::InputText("##EntityName", nameBuffer_.data(),
                                                  nameBuffer_.size(),
                                                  ImGuiInputTextFlags_EnterReturnsTrue);
        const bool nameDeactivated = ImGui::IsItemDeactivatedAfterEdit();
        nameFieldWasActive_ = ImGui::IsItemActive();
        if ((nameEntered || nameDeactivated) && !runtime) {
            const std::string name = nameBuffer_.data();
            if (!name.empty() && name != display->name) {
                instantEdit("Rename Entity", [&] { (void)editor_.renameEntity(id, name); });
                setStatus(std::format("Renamed entity to '{}'", name));
            } else {
                nameBufferOwner_ = kNoEntity; // resync (empty name rejected)
            }
        }
        bool visible = display->visible;
        if (ImGui::Checkbox("Visible", &visible))
            instantEdit(visible ? "Show Entity" : "Hide Entity",
                        [&] { editor_.setVisible(id, visible); });
        ImGui::SameLine();
        bool editorOnly = display->editorOnly;
        if (ImGui::Checkbox("Editor Only", &editorOnly)) {
            instantEdit(editorOnly ? "Mark Editor Only" : "Unmark Editor Only", [&] {
                if (Entity* entity = scene_.find(id)) {
                    entity->editorOnly = editorOnly;
                    editor_.noteMutation();
                }
            });
        }
        tooltip("Editor-only entities (grid, axes) are hidden while playing");
        ImGui::TextDisabled("Entity #%llu", static_cast<unsigned long long>(id));
        if (display->parent != kNoEntity) {
            const Entity* parent = active->find(display->parent);
            const glm::vec3 world = active->worldPosition(id);
            ImGui::TextDisabled("Parent: %s  |  world (%.2f, %.2f, %.2f)",
                                parent ? parent->name.c_str() : "(missing)", world.x, world.y,
                                world.z);
        }
        ImGui::EndDisabled(); // Focus is view-only and stays available in play mode
        ImGui::BeginDisabled(runtime);
        if (ImGui::SmallButton("Duplicate")) duplicateEntity(id);
        ImGui::SameLine();
        const bool deleteClicked = ImGui::SmallButton("Delete");
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::SmallButton("Focus")) focusOnSelected();
        if (deleteClicked) {
            deleteEntity(id);
            ImGui::End(); // `display` dangles now; stop drawing this panel
            return;
        }
        ImGui::BeginDisabled(runtime);

        // Apply helpers: copy the authored component, mutate, hand back to
        // the Editor setter. Re-fetched by id every time, so no stale
        // pointers survive undo/load/delete.
        auto applyTransform = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity) return;
            Transform transform = entity->transform;
            mutate(transform);
            editor_.setTransform(id, transform);
        };
        auto applyMaterial = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity) return;
            Material material = entity->material;
            mutate(material);
            editor_.setMaterial(id, material);
        };
        auto applyPhysics = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->physics) return;
            physics::PhysicsComponent component = *entity->physics;
            mutate(component);
            editor_.setPhysics(id, component);
        };
        auto applyJoints = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity) return;
            std::vector<physics::JointComponent> joints = entity->joints;
            mutate(joints);
            editor_.setJoints(id, std::move(joints));
        };
        auto applyCloth = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->cloth) return;
            physics::ClothComponent component = *entity->cloth;
            mutate(component);
            editor_.setCloth(id, component);
        };
        auto applySoft = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->softBody) return;
            physics::SoftBodyComponent component = *entity->softBody;
            mutate(component);
            editor_.setSoftBody(id, component);
        };
        auto applyParticles = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->particles) return;
            ParticleComponent component = *entity->particles;
            mutate(component);
            editor_.setParticles(id, component);
        };
        auto applyInstancing = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->instancing) return;
            InstancingComponent component = *entity->instancing;
            mutate(component);
            editor_.setInstancing(id, component);
        };
        auto applyNBody = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->nbody) return;
            NBodyComponent component = *entity->nbody;
            mutate(component);
            editor_.setNBody(id, component);
        };
        auto applyLight = [&](auto&& mutate) {
            const Entity* entity = scene_.find(id);
            if (!entity || !entity->light) return;
            Light light = *entity->light;
            mutate(light);
            editor_.setLight(id, light);
        };

        if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
            dragVec3Field("Position", display->transform.position, 0.05f,
                          "Move " + display->name, [&](glm::vec3 value) {
                              if (editor_.snapEnabled) {
                                  value = {gizmo::snapValue(value.x, editor_.snapStep),
                                           gizmo::snapValue(value.y, editor_.snapStep),
                                           gizmo::snapValue(value.z, editor_.snapStep)};
                              }
                              applyTransform(
                                  [&](Transform& t) { t.position = value; });
                          });
            if (editor_.snapEnabled)
                ImGui::TextDisabled("Snapping position to %.3f m", editor_.snapStep);
            dragVec3Field("Rotation (deg)", display->transform.eulerDegrees(), 0.5f,
                          "Rotate " + display->name, [&](glm::vec3 value) {
                              applyTransform(
                                  [&](Transform& t) { t.setEulerDegrees(value); });
                          });
            dragVec3Field("Scale", display->transform.scale, 0.01f, "Scale " + display->name,
                          [&](glm::vec3 value) {
                              applyTransform([&](Transform& t) {
                                  t.scale = glm::max(value, glm::vec3{0.001f});
                              });
                          });
        }

        if (ImGui::CollapsingHeader("Mesh", ImGuiTreeNodeFlags_DefaultOpen)) {
            const std::string preview =
                display->mesh ? display->mesh->name : std::string{"None"};
            if (ImGui::BeginCombo("Mesh", preview.c_str())) {
                if (ImGui::Selectable("None", !display->mesh)) {
                    instantEdit("Clear Mesh", [&] { editor_.setMesh(id, nullptr); });
                    setStatus(std::format("'{}' mesh cleared", display->name));
                }
                for (const char* primitive : kPrimitiveNames) {
                    const bool isCurrent = display->mesh && display->mesh->name == primitive;
                    if (ImGui::Selectable(primitive, isCurrent)) {
                        instantEdit(std::string{"Set Mesh "} + primitive,
                                    [&] { editor_.setMesh(id, makePrimitive(primitive)); });
                        setStatus(std::format("'{}' mesh set to {}", display->name, primitive));
                    }
                }
                ImGui::EndCombo();
            }
            tooltip("Replacing a custom or imported mesh with a primitive discards that "
                    "geometry (undo brings it back). Import models from Assets > Models "
                    "(Place in Scene) or the Import Model button.");
            if (display->mesh) {
                const Bounds bounds = display->mesh->bounds();
                ImGui::TextDisabled("%zu vertices, %zu triangles, %s",
                                    display->mesh->vertices.size(),
                                    display->mesh->triangleCount(),
                                    display->mesh->topology == Topology::LineList
                                        ? "line list"
                                        : "triangle list");
                ImGui::TextDisabled("Bounds min (%.2f, %.2f, %.2f) max (%.2f, %.2f, %.2f)",
                                    bounds.min.x, bounds.min.y, bounds.min.z, bounds.max.x,
                                    bounds.max.y, bounds.max.z);
            } else {
                ImGui::TextDisabled("No mesh: this entity draws nothing (group or light).");
            }
            if (!display->modelSource.empty()) {
                // Imported entity: scene files reference the model and
                // re-import it on load; material edits below are saved as
                // overrides on top of the imported material.
                ImGui::TextWrapped("Model: %s (node %d, primitive %d)",
                                   display->modelSource.c_str(), display->modelNode,
                                   display->modelPrimitive);
            }
        }

        if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
            const Material& material = display->material;
            ImGui::TextDisabled("Colours are stored linear; pickers show sRGB.");
            const char* materialSuffix = material.alphaMode == AlphaMode::Mask
                                             ? "  (alpha mask)"
                                             : material.isTransparent() ? "  (transparent)" : "";
            ImGui::TextDisabled("Material '%s'%s", material.name.c_str(), materialSuffix);
            color4Field("Albedo", material.albedo, "Edit Albedo", [&](glm::vec4 value) {
                applyMaterial([&](Material& m) { m.albedo = value; });
            });
            sliderField("Roughness", material.roughness, 0.0f, 1.0f, "Edit Roughness",
                        [&](float value) {
                            applyMaterial([&](Material& m) { m.roughness = value; });
                        });
            sliderField("Metallic", material.metallic, 0.0f, 1.0f, "Edit Metallic",
                        [&](float value) {
                            applyMaterial([&](Material& m) { m.metallic = value; });
                        });
            color3Field("Emissive", material.emissive, "Edit Emissive", [&](glm::vec3 value) {
                applyMaterial([&](Material& m) { m.emissive = value; });
            });
            dragFloatField("Emissive Intensity", material.emissiveIntensity, 0.05f, 0.0f, 20.0f,
                           "Edit Emissive Intensity", [&](float value) {
                               applyMaterial(
                                   [&](Material& m) { m.emissiveIntensity = value; });
                           });
            // Alpha mode (glTF alphaMode): Opaque ignores alpha except for
            // the legacy rule below, Mask discards fragments under the
            // cutoff (cut-out foliage; depth-writes, no sorting), Blend is
            // classic sorted transparency.
            if (ImGui::BeginCombo("Alpha Mode", alphaModeName(material.alphaMode))) {
                for (const AlphaMode mode :
                     {AlphaMode::Opaque, AlphaMode::Mask, AlphaMode::Blend}) {
                    if (ImGui::Selectable(alphaModeName(mode), material.alphaMode == mode)) {
                        instantEdit(std::string{"Set Alpha Mode "} + alphaModeName(mode),
                                    [&] {
                                        applyMaterial(
                                            [&](Material& m) { m.alphaMode = mode; });
                                    });
                    }
                }
                ImGui::EndCombo();
            }
            tooltip("Opaque: alpha ignored (unless Base Color Alpha / albedo alpha make it "
                    "transparent). Mask: discard fragments below Alpha Cutoff. "
                    "Blend: transparent, sorted back-to-front.");
            if (material.alphaMode == AlphaMode::Mask) {
                sliderField("Alpha Cutoff", material.alphaCutoff, 0.0f, 1.0f,
                            "Edit Alpha Cutoff", [&](float value) {
                                applyMaterial([&](Material& m) { m.alphaCutoff = value; });
                            });
                tooltip("Fragments with base-colour alpha below this are discarded");
            }
            bool doubleSided = material.doubleSided;
            if (ImGui::Checkbox("Double Sided", &doubleSided))
                instantEdit(doubleSided ? "Set Double Sided" : "Set Single Sided", [&] {
                    applyMaterial([&](Material& m) { m.doubleSided = doubleSided; });
                });
            tooltip("Render back faces too (foliage, cloth, thin shells); "
                    "back-face normals flip so they light correctly");
            bool unlit = material.unlit;
            if (ImGui::Checkbox("Unlit", &unlit))
                instantEdit(unlit ? "Set Unlit" : "Set Lit",
                            [&] { applyMaterial([&](Material& m) { m.unlit = unlit; }); });
            tooltip("Unlit materials ignore lights (editor helpers, debug drawing)");
            ImGui::SameLine();
            bool baseAlpha = material.baseColorAlpha;
            if (ImGui::Checkbox("Base Color Alpha", &baseAlpha))
                instantEdit("Toggle Base Color Alpha", [&] {
                    applyMaterial([&](Material& m) { m.baseColorAlpha = baseAlpha; });
                });
            tooltip("Legacy Opaque-mode rule: treat the base colour map's alpha as "
                    "transparency. Mask and Blend always use the alpha. Auto-detected "
                    "when a map is loaded; override here if needed.");
            dragVec2Field("UV Scale", material.uvScale, 0.05f, "Edit UV Scale",
                          [&](glm::vec2 value) {
                              applyMaterial([&](Material& m) { m.uvScale = value; });
                          });
            sliderField("Normal Scale", material.normalScale, 0.0f, 2.0f, "Edit Normal Scale",
                        [&](float value) {
                            applyMaterial([&](Material& m) { m.normalScale = value; });
                        });
            sliderField("AO Strength", material.aoStrength, 0.0f, 1.0f, "Edit AO Strength",
                        [&](float value) {
                            applyMaterial([&](Material& m) { m.aoStrength = value; });
                        });

            ImGui::Separator();
            ImGui::TextUnformatted("Texture Maps");
            if (textureBufferOwner_ != id) {
                textureBufferOwner_ = id;
                for (std::size_t i = 0; i < kTextureSlots.size(); ++i) {
                    const TexturePtr& texture = material.*kTextureSlots[i].member;
                    const std::string source =
                        texture && !texture->source.starts_with("procedural:")
                            ? texture->source
                            : std::string{};
                    copyToBuffer(texturePathBuffers_[i], source);
                }
            }
            for (std::size_t i = 0; i < kTextureSlots.size(); ++i) {
                drawTextureSlot(id, i, material, applyMaterial);
            }
        }

        if (ImGui::CollapsingHeader("Light", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->light) {
                const Light& light = *display->light;
                if (ImGui::BeginCombo("Type", lightTypeName(light.type))) {
                    for (const LightType type :
                         {LightType::Directional, LightType::Point, LightType::Spot}) {
                        if (ImGui::Selectable(lightTypeName(type), light.type == type)) {
                            instantEdit("Change Light Type",
                                        [&] { applyLight([&](Light& l) { l.type = type; }); });
                        }
                    }
                    ImGui::EndCombo();
                }
                color3Field("Light Color", light.color, "Edit Light Color",
                            [&](glm::vec3 value) {
                                applyLight([&](Light& l) { l.color = value; });
                            });
                dragFloatField("Intensity", light.intensity, 0.1f, 0.0f, 500.0f,
                               "Edit Light Intensity",
                               [&](float value) {
                                   applyLight([&](Light& l) { l.intensity = value; });
                               });
                ImGui::BeginDisabled(light.type == LightType::Directional);
                dragFloatField("Range (m)", light.range, 0.1f, 0.1f, 500.0f,
                               "Edit Light Range",
                               [&](float value) {
                                   applyLight([&](Light& l) { l.range = value; });
                               });
                ImGui::EndDisabled();
                if (light.type == LightType::Directional)
                    ImGui::TextDisabled("Range does not apply to directional lights.");

                // Direction: raw while dragging, normalised on release so
                // the stored direction is always a unit vector.
                glm::vec3 direction = light.direction;
                const bool directionChanged =
                    ImGui::DragFloat3("Direction", &direction.x, 0.01f, 0.0f, 0.0f, "%.3f");
                editBegin("Direction", "Edit Light Direction");
                if (directionChanged)
                    applyLight([&](Light& l) { l.direction = direction; });
                if (ImGui::IsItemDeactivatedAfterEdit() && glm::length(direction) > 0.0001f) {
                    const glm::vec3 unit = glm::normalize(direction);
                    applyLight([&](Light& l) { l.direction = unit; });
                }
                editEnd("Direction");
                tooltip("Direction the light travels. Rotating the entity also aims it.");

                ImGui::BeginDisabled(light.type != LightType::Spot);
                sliderField("Inner Angle (deg)", light.innerAngleDegrees, 1.0f, 89.0f,
                            "Edit Spot Inner Angle", [&](float value) {
                                applyLight([&](Light& l) {
                                    l.innerAngleDegrees = std::min(value, l.outerAngleDegrees);
                                });
                            });
                sliderField("Outer Angle (deg)", light.outerAngleDegrees, 1.0f, 89.0f,
                            "Edit Spot Outer Angle", [&](float value) {
                                applyLight([&](Light& l) {
                                    l.outerAngleDegrees = std::max(value, l.innerAngleDegrees);
                                });
                            });
                ImGui::EndDisabled();
                if (light.type != LightType::Spot)
                    ImGui::TextDisabled("Cone angles apply to spot lights only.");

                bool castShadow = light.castShadow;
                if (ImGui::Checkbox("Cast Shadow", &castShadow)) {
                    instantEdit(castShadow ? "Enable Cast Shadow" : "Disable Cast Shadow",
                                [&] { applyLight([&](Light& l) { l.castShadow = castShadow; }); });
                }
                tooltip("Shadow-casting lights render depth maps (directional M5, "
                        "spot + point cube M10). Caps per frame: 1 directional, "
                        "4 spot, 2 point -- the first casters in scene order win "
                        "the slots, later ones are lit but unshadowed.");
                {
                    // Shadow-map tuning for every light type, shown whether
                    // or not casting is on, so settings can be prepared first;
                    // they take effect when Cast Shadow is enabled.
                    const std::string mapPreview =
                        std::format("{} x {}", light.shadowMapSize, light.shadowMapSize);
                    if (ImGui::BeginCombo("Shadow Map Size", mapPreview.c_str())) {
                        for (const int size : {512, 1024, 2048, 4096}) {
                            const std::string label = std::format("{} x {}", size, size);
                            if (ImGui::Selectable(label.c_str(), light.shadowMapSize == size)) {
                                instantEdit("Edit Shadow Map Size", [&] {
                                    applyLight([&](Light& l) { l.shadowMapSize = size; });
                                });
                            }
                        }
                        ImGui::EndCombo();
                    }
                    tooltip("Shadow map resolution. Larger is sharper and costs more "
                            "GPU time and memory.");
                    if (light.type == LightType::Directional) {
                    dragFloatField("Shadow Extent (m)", light.shadowExtent, 0.1f, 0.0f, 500.0f,
                                   "Edit Shadow Extent", [&](float value) {
                                       applyLight(
                                           [&](Light& l) { l.shadowExtent = value; });
                                   });
                    if (light.shadowExtent <= 0.0f)
                        ImGui::TextDisabled("Extent 0: auto-fit the scene bounds.");
                    else
                        ImGui::TextDisabled("Ortho half-extent around the scene centre; "
                                            "smaller is sharper, outside is unshadowed.");
                    } else {
                        ImGui::TextDisabled(light.type == LightType::Spot
                                                ? "Spot shadow camera follows position, "
                                                  "direction, cone and range."
                                                : "Point shadow is a six-face cube map "
                                                  "following position and range.");
                    }
                    // Bias values are far below the %.3f the shared field
                    // helpers print, so these two drags spell out their
                    // format. Same transaction pattern as dragFloatField.
                    float shadowBias = light.shadowBias;
                    const bool biasChanged = ImGui::DragFloat(
                        "Shadow Bias", &shadowBias, 0.00005f, 0.0f, 0.05f, "%.5f");
                    editBegin("Shadow Bias", "Edit Shadow Bias");
                    if (biasChanged)
                        applyLight([&](Light& l) { l.shadowBias = shadowBias; });
                    editEnd("Shadow Bias");
                    tooltip("Depth bias against shadow acne (stripes on lit surfaces). "
                            "Too much detaches shadows from their casters.");
                    float shadowNormalBias = light.shadowNormalBias;
                    const bool normalBiasChanged = ImGui::DragFloat(
                        "Shadow Normal Bias (m)", &shadowNormalBias, 0.002f, 0.0f, 1.0f,
                        "%.4f");
                    editBegin("Shadow Normal Bias (m)", "Edit Shadow Normal Bias");
                    if (normalBiasChanged)
                        applyLight(
                            [&](Light& l) { l.shadowNormalBias = shadowNormalBias; });
                    editEnd("Shadow Normal Bias (m)");
                    tooltip("Offsets the shadow sample along the surface normal, in "
                            "metres. The usual first fix for acne on angled surfaces.");
                    sliderField("Shadow Filter Radius (texels)", light.shadowFilterRadius,
                                0.0f, 4.0f, "Edit Shadow Filter Radius", [&](float value) {
                                    applyLight([&](Light& l) {
                                        l.shadowFilterRadius = value;
                                    });
                                });
                    tooltip("PCF softening radius in shadow-map texels. 0 is a hard "
                            "edge; larger is softer and blurrier.");
                }
                if (ImGui::SmallButton("Remove Light")) {
                    instantEdit("Remove Light", [&] { editor_.setLight(id, std::nullopt); });
                    setStatus(std::format("Removed light from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("This entity has no light.");
                if (ImGui::SmallButton("Add Directional")) addLight(id, LightType::Directional);
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Point")) addLight(id, LightType::Point);
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Spot")) addLight(id, LightType::Spot);
            }
        }

        if (ImGui::CollapsingHeader("Physics", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->physics) {
                const physics::PhysicsComponent& component = *display->physics;
                const auto bodyTypeName = [](physics::BodyType type) {
                    return type == physics::BodyType::Dynamic    ? "Dynamic"
                           : type == physics::BodyType::Kinematic ? "Kinematic"
                                                                   : "Static";
                };
                if (ImGui::BeginCombo("Body Type", bodyTypeName(component.type))) {
                    for (const physics::BodyType type :
                         {physics::BodyType::Dynamic, physics::BodyType::Kinematic,
                          physics::BodyType::Static}) {
                        if (ImGui::Selectable(bodyTypeName(type), component.type == type)) {
                            instantEdit("Change Body Type", [&] {
                                applyPhysics(
                                    [&](physics::PhysicsComponent& c) { c.type = type; });
                            });
                        }
                    }
                    ImGui::EndCombo();
                }
                const auto shapeName = [](physics::ShapeType shape) {
                    return shape == physics::ShapeType::Sphere   ? "Sphere"
                           : shape == physics::ShapeType::Box    ? "Box"
                           : shape == physics::ShapeType::Capsule ? "Capsule"
                                                                  : "Plane";
                };
                if (ImGui::BeginCombo("Shape", shapeName(component.shape))) {
                    for (const physics::ShapeType shape :
                         {physics::ShapeType::Sphere, physics::ShapeType::Box,
                          physics::ShapeType::Capsule, physics::ShapeType::Plane}) {
                        if (ImGui::Selectable(shapeName(shape), component.shape == shape)) {
                            instantEdit("Change Physics Shape", [&] {
                                applyPhysics(
                                    [&](physics::PhysicsComponent& c) { c.shape = shape; });
                            });
                        }
                    }
                    ImGui::EndCombo();
                }
                dragFloatField("Mass (kg)", static_cast<float>(component.mass), 0.05f,
                               0.001f, 10000.0f, "Edit Mass", [&](float value) {
                                   applyPhysics([&](physics::PhysicsComponent& c) {
                                       c.mass = value;
                                   });
                               });
                if (component.shape == physics::ShapeType::Sphere)
                    dragFloatField("Radius (m)", static_cast<float>(component.radius),
                                   0.01f, 0.001f, 100.0f, "Edit Radius",
                                   [&](float value) {
                                       applyPhysics([&](physics::PhysicsComponent& c) {
                                           c.radius = value;
                                       });
                                   });
                if (component.shape == physics::ShapeType::Box)
                    dragVec3Field(
                        "Half Extents (m)",
                        glm::vec3{component.halfExtents}, 0.01f, "Edit Half Extents",
                        [&](glm::vec3 value) {
                            applyPhysics([&](physics::PhysicsComponent& c) {
                                c.halfExtents = {value.x, value.y, value.z};
                            });
                        });
                sliderField("Restitution", static_cast<float>(component.restitution),
                            0.0f, 1.0f, "Edit Restitution", [&](float value) {
                                applyPhysics([&](physics::PhysicsComponent& c) {
                                    c.restitution = value;
                                });
                            });
                sliderField("Friction", static_cast<float>(component.friction), 0.0f,
                            2.0f, "Edit Friction", [&](float value) {
                                applyPhysics([&](physics::PhysicsComponent& c) {
                                    c.friction = value;
                                });
                            });
                dragFloatField("Gravity Scale",
                               static_cast<float>(component.gravityScale), 0.01f, -4.0f,
                               4.0f, "Edit Gravity Scale", [&](float value) {
                                   applyPhysics([&](physics::PhysicsComponent& c) {
                                       c.gravityScale = value;
                                   });
                               });
                dragVec3Field("Initial Velocity (m/s)",
                              glm::vec3{component.initialVelocity}, 0.05f,
                              "Edit Initial Velocity", [&](glm::vec3 value) {
                                  applyPhysics([&](physics::PhysicsComponent& c) {
                                      c.initialVelocity = {value.x, value.y, value.z};
                                  });
                              });
                dragVec3Field("Initial Angular Velocity (rad/s)",
                              glm::vec3{component.initialAngularVelocity}, 0.05f,
                              "Edit Initial Angular Velocity", [&](glm::vec3 value) {
                                  applyPhysics([&](physics::PhysicsComponent& c) {
                                      c.initialAngularVelocity = {value.x, value.y,
                                                                  value.z};
                                  });
                              });
                bool collide = component.collide;
                if (ImGui::Checkbox("Collide", &collide)) {
                    instantEdit("Toggle Physics Collision", [&] {
                        applyPhysics(
                            [&](physics::PhysicsComponent& c) { c.collide = collide; });
                    });
                }
                tooltip("Off makes the body gravity-only (orbit/particle demos).");
                if (component.shape == physics::ShapeType::Capsule) {
                    dragFloatField("Capsule Radius (m)",
                                   static_cast<float>(component.radius), 0.01f,
                                   0.001f, 100.0f, "Edit Capsule Radius",
                                   [&](float value) {
                                       applyPhysics([&](physics::PhysicsComponent& c) {
                                           c.radius = value;
                                       });
                                   });
                    dragFloatField("Capsule Half Height (m)",
                                   static_cast<float>(component.capsuleHalfHeight),
                                   0.01f, 0.0f, 100.0f, "Edit Capsule Half Height",
                                   [&](float value) {
                                       applyPhysics([&](physics::PhysicsComponent& c) {
                                           c.capsuleHalfHeight = value;
                                       });
                                   });
                    tooltip("Segment half-length along local Y; total height is "
                            "2 * (half height + radius).");
                }
                bool ccd = component.ccd;
                if (ImGui::Checkbox("CCD (swept, fast bodies)", &ccd)) {
                    instantEdit("Toggle Physics CCD", [&] {
                        applyPhysics(
                            [&](physics::PhysicsComponent& c) { c.ccd = ccd; });
                    });
                }
                tooltip("Swept sphere/capsule-centre vs plane/box/sphere, so a "
                        "fast projectile cannot tunnel. Box projectiles and "
                        "rotation sweep are not covered (ADR 0009).");
                if (ImGui::SmallButton("Remove Physics")) {
                    instantEdit("Remove Physics",
                                [&] { editor_.setPhysics(id, std::nullopt); });
                    setStatus(std::format("Removed physics from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("This entity has no physics body.");
                if (ImGui::SmallButton("Add Dynamic Sphere")) {
                    instantEdit("Add Physics", [&] {
                        editor_.setPhysics(id, physics::PhysicsComponent{});
                    });
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Dynamic Box")) {
                    instantEdit("Add Physics", [&] {
                        physics::PhysicsComponent component;
                        component.shape = physics::ShapeType::Box;
                        editor_.setPhysics(id, component);
                    });
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Static Plane")) {
                    instantEdit("Add Physics", [&] {
                        physics::PhysicsComponent component;
                        component.type = physics::BodyType::Static;
                        component.shape = physics::ShapeType::Plane;
                        editor_.setPhysics(id, component);
                    });
                }
            }
        }

        if (ImGui::CollapsingHeader("Joints", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (!display->physics)
                ImGui::TextDisabled("Joints need a physics body on this entity "
                                    "(add one above); the target needs one too, "
                                    "unless it is the world frame.");
            const auto jointTypeName = [](physics::JointType type) {
                return type == physics::JointType::Distance    ? "Distance"
                       : type == physics::JointType::BallSocket ? "Ball Socket"
                       : type == physics::JointType::Hinge      ? "Hinge"
                       : type == physics::JointType::Prismatic  ? "Prismatic"
                                                                : "Spring";
            };
            for (std::size_t jointIndex = 0; jointIndex < display->joints.size();
                 ++jointIndex) {
                const physics::JointComponent joint = display->joints[jointIndex];
                ImGui::PushID(static_cast<int>(jointIndex));
                ImGui::TextColored(ImVec4{0.75f, 0.85f, 1.0f, 1.0f}, "Joint %zu: %s",
                                   jointIndex + 1, jointTypeName(joint.type));
                if (ImGui::BeginCombo("Type", jointTypeName(joint.type))) {
                    for (const physics::JointType type :
                         {physics::JointType::Distance, physics::JointType::BallSocket,
                          physics::JointType::Hinge, physics::JointType::Prismatic,
                          physics::JointType::Spring}) {
                        if (ImGui::Selectable(jointTypeName(type), joint.type == type))
                            instantEdit("Change Joint Type", [&] {
                                applyJoints([&](std::vector<physics::JointComponent>& js) {
                                    if (jointIndex < js.size()) js[jointIndex].type = type;
                                });
                            });
                    }
                    ImGui::EndCombo();
                }
                const std::string targetPreview =
                    joint.target.empty() ? "World (fixed anchor)" : joint.target;
                if (ImGui::BeginCombo("Target", targetPreview.c_str())) {
                    if (ImGui::Selectable("World (fixed anchor)", joint.target.empty()))
                        instantEdit("Set Joint Target", [&] {
                            applyJoints([&](std::vector<physics::JointComponent>& js) {
                                if (jointIndex < js.size()) {
                                    js[jointIndex].target.clear();
                                    js[jointIndex].targetEntity = 0;
                                }
                            });
                        });
                    for (const Entity& candidate : scene_.entities()) {
                        if (candidate.id == id || !candidate.physics) continue;
                        if (ImGui::Selectable(candidate.name.c_str(),
                                              joint.target == candidate.name)) {
                            const EntityId targetId = candidate.id;
                            const std::string targetName = candidate.name;
                            instantEdit("Set Joint Target", [&] {
                                applyJoints(
                                    [&](std::vector<physics::JointComponent>& js) {
                                        if (jointIndex < js.size()) {
                                            js[jointIndex].target = targetName;
                                            js[jointIndex].targetEntity = targetId;
                                        }
                                    });
                            });
                        }
                    }
                    ImGui::EndCombo();
                }
                tooltip("The other body. World anchors the joint to a fixed point "
                        "(pendulum). Targets serialize by name.");
                dragVec3Field("Anchor (local)", glm::vec3{joint.anchor}, 0.01f,
                              "Edit Joint Anchor", [&](glm::vec3 value) {
                                  applyJoints(
                                      [&](std::vector<physics::JointComponent>& js) {
                                          if (jointIndex < js.size())
                                              js[jointIndex].anchor = {value.x, value.y,
                                                                       value.z};
                                      });
                              });
                dragVec3Field(joint.target.empty() ? "World Anchor"
                                                   : "Target Anchor (local)",
                              glm::vec3{joint.targetAnchor}, 0.01f,
                              "Edit Joint Target Anchor", [&](glm::vec3 value) {
                                  applyJoints(
                                      [&](std::vector<physics::JointComponent>& js) {
                                          if (jointIndex < js.size())
                                              js[jointIndex].targetAnchor = {
                                                  value.x, value.y, value.z};
                                      });
                              });
                if (joint.type == physics::JointType::Hinge ||
                    joint.type == physics::JointType::Prismatic) {
                    dragVec3Field("Axis (local)", glm::vec3{joint.axis}, 0.01f,
                                  "Edit Joint Axis", [&](glm::vec3 value) {
                                      applyJoints(
                                          [&](std::vector<physics::JointComponent>& js) {
                                              if (jointIndex < js.size())
                                                  js[jointIndex].axis = {value.x, value.y,
                                                                         value.z};
                                          });
                                  });
                    dragVec3Field("Target Axis (local)", glm::vec3{joint.targetAxis},
                                  0.01f, "Edit Joint Target Axis",
                                  [&](glm::vec3 value) {
                                      applyJoints(
                                          [&](std::vector<physics::JointComponent>& js) {
                                              if (jointIndex < js.size())
                                                  js[jointIndex].targetAxis = {
                                                      value.x, value.y, value.z};
                                          });
                                  });
                }
                if (joint.type == physics::JointType::Distance ||
                    joint.type == physics::JointType::Spring)
                    dragFloatField("Rest Length (m, -1 = at Play)",
                                   static_cast<float>(joint.restLength), 0.01f, -1.0f,
                                   100.0f, "Edit Joint Rest Length", [&](float value) {
                                       applyJoints(
                                           [&](std::vector<physics::JointComponent>& js) {
                                               if (jointIndex < js.size())
                                                   js[jointIndex].restLength = value;
                                           });
                                   });
                if (joint.type == physics::JointType::Spring) {
                    dragFloatField("Stiffness (N/m)",
                                   static_cast<float>(joint.stiffness), 1.0f, 0.0f,
                                   100000.0f, "Edit Spring Stiffness", [&](float value) {
                                       applyJoints(
                                           [&](std::vector<physics::JointComponent>& js) {
                                               if (jointIndex < js.size())
                                                   js[jointIndex].stiffness = value;
                                           });
                                   });
                    dragFloatField("Damping (N s/m)",
                                   static_cast<float>(joint.damping), 0.05f, 0.0f,
                                   1000.0f, "Edit Spring Damping", [&](float value) {
                                       applyJoints(
                                           [&](std::vector<physics::JointComponent>& js) {
                                               if (jointIndex < js.size())
                                                   js[jointIndex].damping = value;
                                           });
                                   });
                } else {
                    bool limits = joint.enableLimits;
                    if (ImGui::Checkbox("Enable Limits", &limits))
                        instantEdit("Toggle Joint Limits", [&] {
                            applyJoints([&](std::vector<physics::JointComponent>& js) {
                                if (jointIndex < js.size())
                                    js[jointIndex].enableLimits = limits;
                            });
                        });
                    tooltip("Hinge: angle limits (rad, zero at Play). Prismatic: "
                            "translation limits (m). Distance: min/max length -- "
                            "max only makes a rope.");
                    if (limits) {
                        dragFloatField("Min Limit", static_cast<float>(joint.minLimit),
                                       0.01f, -100.0f, 100.0f, "Edit Joint Min Limit",
                                       [&](float value) {
                                           applyJoints(
                                               [&](std::vector<physics::JointComponent>& js) {
                                                   if (jointIndex < js.size())
                                                       js[jointIndex].minLimit = value;
                                               });
                                       });
                        dragFloatField("Max Limit", static_cast<float>(joint.maxLimit),
                                       0.01f, -100.0f, 100.0f, "Edit Joint Max Limit",
                                       [&](float value) {
                                           applyJoints(
                                               [&](std::vector<physics::JointComponent>& js) {
                                                   if (jointIndex < js.size())
                                                       js[jointIndex].maxLimit = value;
                                               });
                                       });
                    }
                }
                bool breakable = std::isfinite(joint.breakForce);
                if (ImGui::Checkbox("Breakable", &breakable))
                    instantEdit("Toggle Joint Breakable", [&] {
                        applyJoints([&](std::vector<physics::JointComponent>& js) {
                            if (jointIndex < js.size())
                                js[jointIndex].breakForce =
                                    breakable ? 500.0
                                              : std::numeric_limits<double>::infinity();
                        });
                    });
                if (breakable)
                    dragFloatField("Break Force (N)",
                                   static_cast<float>(joint.breakForce), 5.0f, 0.0f,
                                   1000000.0f, "Edit Joint Break Force",
                                   [&](float value) {
                                       applyJoints(
                                           [&](std::vector<physics::JointComponent>& js) {
                                               if (jointIndex < js.size())
                                                   js[jointIndex].breakForce = value;
                                           });
                                   });
                if (ImGui::SmallButton("Remove Joint"))
                    instantEdit("Remove Joint", [&] {
                        applyJoints([&](std::vector<physics::JointComponent>& js) {
                            if (jointIndex < js.size())
                                js.erase(js.begin() +
                                         static_cast<std::ptrdiff_t>(jointIndex));
                        });
                    });
                ImGui::Separator();
                ImGui::PopID();
            }
            if (ImGui::SmallButton("Add Joint (ball socket to world)")) {
                instantEdit("Add Joint", [&] {
                    applyJoints([&](std::vector<physics::JointComponent>& js) {
                        physics::JointComponent joint;
                        joint.type = physics::JointType::BallSocket;
                        joint.targetAnchor = glm::vec3{display->transform.position} +
                                             glm::vec3{0.0f, 1.5f, 0.0f};
                        js.push_back(joint);
                    });
                });
                setStatus("Joint added: pick a target/type above, then Play");
            }
            tooltip("Creates a ball-socket joint anchored 1.5 m above the entity. "
                    "Change type and target in the joint section; anchors are "
                    "local to each body.");
        }

        if (ImGui::CollapsingHeader("Cloth", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->cloth) {
                const physics::ClothDefinition& def = display->cloth->definition;
                ImGui::TextDisabled("%d x %d particles, spacing %.3f m. Entity "
                                    "position is the top-left particle; rotation "
                                    "aims the sheet. Keep at scene root.",
                                    def.columns, def.rows, def.spacing);
                dragFloatField("Spacing (m)", static_cast<float>(def.spacing), 0.005f,
                               0.01f, 2.0f, "Edit Cloth Spacing", [&](float value) {
                                   applyCloth([&](physics::ClothComponent& c) {
                                       c.definition.spacing = value;
                                   });
                               });
                dragFloatField("Particle Mass (kg)",
                               static_cast<float>(def.particleMass), 0.001f, 0.0001f,
                               10.0f, "Edit Cloth Mass", [&](float value) {
                                   applyCloth([&](physics::ClothComponent& c) {
                                       c.definition.particleMass = value;
                                   });
                               });
                dragVec3Field("Wind Velocity (m/s)", glm::vec3{def.windVelocity},
                              0.05f, "Edit Cloth Wind", [&](glm::vec3 value) {
                                  applyCloth([&](physics::ClothComponent& c) {
                                      c.definition.windVelocity = {value.x, value.y,
                                                                   value.z};
                                  });
                              });
                dragFloatField("Wind Drag (1/s)", static_cast<float>(def.windDrag),
                               0.02f, 0.0f, 10.0f, "Edit Cloth Wind Drag",
                               [&](float value) {
                                   applyCloth([&](physics::ClothComponent& c) {
                                       c.definition.windDrag = value;
                                   });
                               });
                dragFloatField("Damping (1/s)", static_cast<float>(def.damping),
                               0.02f, 0.0f, 10.0f, "Edit Cloth Damping",
                               [&](float value) {
                                   applyCloth([&](physics::ClothComponent& c) {
                                       c.definition.damping = value;
                                   });
                               });
                bool pinTop = def.pinTopRow;
                if (ImGui::Checkbox("Pin Top Row", &pinTop))
                    instantEdit("Toggle Cloth Pin Top Row", [&] {
                        applyCloth([&](physics::ClothComponent& c) {
                            c.definition.pinTopRow = pinTop;
                        });
                    });
                bool selfCollision = def.selfCollision;
                if (ImGui::Checkbox("Self Collision (O(n^2))", &selfCollision))
                    instantEdit("Toggle Cloth Self Collision", [&] {
                        applyCloth([&](physics::ClothComponent& c) {
                            c.definition.selfCollision = selfCollision;
                        });
                    });
                tooltip("Exact particle-particle separation; fine for small "
                        "sheets, expensive for large ones. Off by default.");
                if (!def.pinnedIndices.empty())
                    ImGui::TextDisabled("%zu pinned particles (by index)",
                                        def.pinnedIndices.size());
                if (ImGui::SmallButton("Pin Left Column (flag)"))
                    instantEdit("Pin Cloth Left Column", [&] {
                        applyCloth([&](physics::ClothComponent& c) {
                            c.definition.pinnedIndices.clear();
                            for (int row = 0; row < c.definition.rows; ++row)
                                c.definition.pinnedIndices.push_back(
                                    row * c.definition.columns);
                        });
                    });
                ImGui::SameLine();
                if (ImGui::SmallButton("Clear Pins"))
                    instantEdit("Clear Cloth Pins", [&] {
                        applyCloth([&](physics::ClothComponent& c) {
                            c.definition.pinnedIndices.clear();
                            c.definition.pinTopRow = false;
                        });
                    });
                if (ImGui::SmallButton("Remove Cloth")) {
                    instantEdit("Remove Cloth",
                                [&] { editor_.setCloth(id, std::nullopt); });
                    setStatus(std::format("Removed cloth from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("No cloth. The preview mesh replaces the "
                                    "entity mesh; Play simulates it as a "
                                    "dynamic mesh.");
                if (ImGui::SmallButton("Add Cloth (flag)")) {
                    instantEdit("Add Cloth", [&] {
                        physics::ClothComponent cloth;
                        cloth.definition.columns = 17;
                        cloth.definition.rows = 11;
                        cloth.definition.spacing = 0.12;
                        cloth.definition.windVelocity = {0.0, 0.0, 3.0};
                        for (int row = 0; row < cloth.definition.rows; ++row)
                            cloth.definition.pinnedIndices.push_back(
                                row * cloth.definition.columns);
                        editor_.setCloth(id, cloth);
                    });
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Cloth (hanging)")) {
                    instantEdit("Add Cloth", [&] {
                        physics::ClothComponent cloth;
                        cloth.definition.pinTopRow = true;
                        editor_.setCloth(id, cloth);
                    });
                }
            }
        }

        if (ImGui::CollapsingHeader("Soft Body", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->softBody) {
                const physics::SoftBodyDefinition& def =
                    display->softBody->definition;
                ImGui::TextDisabled("Resolution %d (%d particles). Entity "
                                    "position is the centre at Play; keep at "
                                    "scene root.",
                                    def.resolution,
                                    def.resolution * def.resolution * def.resolution);
                dragVec3Field("Size (m)", glm::vec3{def.size}, 0.01f,
                              "Edit Soft Body Size", [&](glm::vec3 value) {
                                  applySoft([&](physics::SoftBodyComponent& c) {
                                      c.definition.size = {std::max(value.x, 0.05f),
                                                           std::max(value.y, 0.05f),
                                                           std::max(value.z, 0.05f)};
                                  });
                              });
                dragFloatField("Compliance (lower = stiffer)",
                               static_cast<float>(def.compliance), 1e-7f, 1e-6f,
                               1e-3f, "Edit Soft Compliance", [&](float value) {
                                   applySoft([&](physics::SoftBodyComponent& c) {
                                       c.definition.compliance =
                                           std::max(static_cast<double>(value), 1e-6);
                                   });
                               });
                tooltip("XPBD compliance. Below ~1e-6 the over-constrained "
                        "lattice goes unstable (measured), so the editor "
                        "clamps there; softer jelly = larger compliance.");
                dragFloatField("Pressure Compliance",
                               static_cast<float>(def.pressureCompliance), 1e-8f,
                               0.0f, 1e-3f, "Edit Soft Pressure Compliance",
                               [&](float value) {
                                   applySoft([&](physics::SoftBodyComponent& c) {
                                       c.definition.pressureCompliance = value;
                                   });
                               });
                dragFloatField("Damping (1/s)", static_cast<float>(def.damping),
                               0.02f, 0.0f, 10.0f, "Edit Soft Damping",
                               [&](float value) {
                                   applySoft([&](physics::SoftBodyComponent& c) {
                                       c.definition.damping = value;
                                   });
                               });
                dragVec3Field("Initial Velocity (m/s)",
                              glm::vec3{def.initialVelocity}, 0.05f,
                              "Edit Soft Initial Velocity", [&](glm::vec3 value) {
                                  applySoft([&](physics::SoftBodyComponent& c) {
                                      c.definition.initialVelocity = {value.x, value.y,
                                                                      value.z};
                                  });
                              });
                if (ImGui::SmallButton("Remove Soft Body")) {
                    instantEdit("Remove Soft Body",
                                [&] { editor_.setSoftBody(id, std::nullopt); });
                    setStatus(
                        std::format("Removed soft body from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("No soft body (jelly). Play simulates it as "
                                    "a dynamic mesh.");
                if (ImGui::SmallButton("Add Soft Body (jelly cube)"))
                    instantEdit("Add Soft Body", [&] {
                        editor_.setSoftBody(id, physics::SoftBodyComponent{});
                    });
            }
        }

        if (ImGui::CollapsingHeader("Particles (GPU)", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->particles) {
                const ParticleComponent& pc = *display->particles;
                ImGui::TextDisabled(
                    "Compute-simulated; previews live in edit mode. "
                    "Changing seed or capacity resets the system.");
                if (const auto error = pc.validationError())
                    ImGui::TextColored(ImVec4{0.98f, 0.55f, 0.35f, 1.0f},
                                       "Invalid: %s (renderer clamps)", error->c_str());
                dragIntField("Max Particles", static_cast<int>(pc.maxParticles), 500.0f,
                             1, 2000000, "Edit Particle Capacity", [&](int value) {
                                 applyParticles([&](ParticleComponent& c) {
                                     c.maxParticles = static_cast<std::uint32_t>(
                                         std::max(value, 1));
                                 });
                             });
                dragFloatField("Emission Rate (/s)", pc.emissionRate, 100.0f, 0.0f,
                               1000000.0f, "Edit Particle Rate", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.emissionRate = value;
                                   });
                               });
                tooltip("Steady-state alive ~= rate x lifetime, capped by "
                        "Max Particles. 0 = initial fill only.");
                dragFloatField("Lifetime (s)", pc.lifetime, 0.05f, 0.01f, 120.0f,
                               "Edit Particle Lifetime", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.lifetime = value;
                                   });
                               });
                dragFloatField("Lifetime Jitter", pc.lifetimeJitter, 0.01f, 0.0f, 0.95f,
                               "Edit Particle Lifetime Jitter", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.lifetimeJitter = value;
                                   });
                               });
                const char* shapes[] = {"Point", "Cone", "Box"};
                int shapeIndex = static_cast<int>(pc.shape);
                if (ImGui::Combo("Emitter Shape", &shapeIndex, shapes, 3))
                    instantEdit("Edit Emitter Shape", [&] {
                        applyParticles([&](ParticleComponent& c) {
                            c.shape = static_cast<EmitterShape>(shapeIndex);
                        });
                    });
                if (pc.shape == EmitterShape::Cone)
                    dragFloatField("Cone Angle (deg)", pc.coneAngleDegrees, 0.5f, 0.0f,
                                   180.0f, "Edit Cone Angle", [&](float value) {
                                       applyParticles([&](ParticleComponent& c) {
                                           c.coneAngleDegrees = value;
                                       });
                                   });
                if (pc.shape == EmitterShape::Box)
                    dragVec3Field("Box Half Extents (m)", pc.boxExtents, 0.02f,
                                  "Edit Emitter Box", [&](glm::vec3 value) {
                                      applyParticles([&](ParticleComponent& c) {
                                          c.boxExtents = glm::max(value, glm::vec3{0.0f});
                                      });
                                  });
                dragVec3Field("Direction (local)", pc.direction, 0.02f,
                              "Edit Particle Direction", [&](glm::vec3 value) {
                                  applyParticles([&](ParticleComponent& c) {
                                      c.direction = value;
                                  });
                              });
                dragFloatField("Speed (m/s)", pc.speed, 0.05f, 0.0f, 200.0f,
                               "Edit Particle Speed", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.speed = value;
                                   });
                               });
                dragFloatField("Speed Jitter", pc.speedJitter, 0.01f, 0.0f, 0.95f,
                               "Edit Particle Speed Jitter", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.speedJitter = value;
                                   });
                               });
                dragVec3Field("Gravity (m/s^2)", pc.gravity, 0.05f,
                              "Edit Particle Gravity", [&](glm::vec3 value) {
                                  applyParticles([&](ParticleComponent& c) {
                                      c.gravity = value;
                                  });
                              });
                dragFloatField("Drag (1/s)", pc.drag, 0.01f, 0.0f, 20.0f,
                               "Edit Particle Drag", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.drag = value;
                                   });
                               });
                dragVec3Field("Attractor Offset (local)", pc.attractorOffset, 0.05f,
                              "Edit Attractor Offset", [&](glm::vec3 value) {
                                  applyParticles([&](ParticleComponent& c) {
                                      c.attractorOffset = value;
                                  });
                              });
                dragFloatField("Attractor Strength", pc.attractorStrength, 0.2f,
                               -1000.0f, 1000.0f, "Edit Attractor Strength",
                               [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.attractorStrength = value;
                                   });
                               });
                tooltip("+ pulls in, - pushes away (softened point force)");
                dragVec3Field("Repulsor Offset (local)", pc.repulsorOffset, 0.05f,
                              "Edit Repulsor Offset", [&](glm::vec3 value) {
                                  applyParticles([&](ParticleComponent& c) {
                                      c.repulsorOffset = value;
                                  });
                              });
                dragFloatField("Repulsor Strength", pc.repulsorStrength, 0.2f, -1000.0f,
                               1000.0f, "Edit Repulsor Strength", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.repulsorStrength = value;
                                   });
                               });
                bool collidePlane = pc.collidePlane;
                if (ImGui::Checkbox("Collide With Floor Plane", &collidePlane))
                    instantEdit("Toggle Particle Floor", [&] {
                        applyParticles([&](ParticleComponent& c) {
                            c.collidePlane = collidePlane;
                        });
                    });
                dragFloatField("Floor Height (m)", pc.planeHeight, 0.02f, -100.0f,
                               100.0f, "Edit Particle Floor", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.planeHeight = value;
                                   });
                               });
                dragVec3Field("Sphere Offset (local)", pc.sphereOffset, 0.05f,
                              "Edit Particle Sphere", [&](glm::vec3 value) {
                                  applyParticles([&](ParticleComponent& c) {
                                      c.sphereOffset = value;
                                  });
                              });
                dragFloatField("Sphere Radius (0 = off)", pc.sphereRadius, 0.02f, 0.0f,
                               50.0f, "Edit Particle Sphere Radius", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.sphereRadius = value;
                                   });
                               });
                dragFloatField("Restitution", pc.restitution, 0.01f, 0.0f, 1.0f,
                               "Edit Particle Restitution", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.restitution = value;
                                   });
                               });
                dragFloatField("Start Size (m)", pc.startSize, 0.002f, 0.001f, 5.0f,
                               "Edit Particle Start Size", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.startSize = value;
                                   });
                               });
                dragFloatField("End Size (m)", pc.endSize, 0.002f, 0.001f, 5.0f,
                               "Edit Particle End Size", [&](float value) {
                                   applyParticles([&](ParticleComponent& c) {
                                       c.endSize = value;
                                   });
                               });
                color4Field("Start Colour", pc.startColor, "Edit Particle Start Colour",
                            [&](glm::vec4 value) {
                                applyParticles([&](ParticleComponent& c) {
                                    c.startColor = value;
                                });
                            });
                color4Field("End Colour", pc.endColor, "Edit Particle End Colour",
                            [&](glm::vec4 value) {
                                applyParticles([&](ParticleComponent& c) {
                                    c.endColor = value;
                                });
                            });
                const char* blends[] = {"Additive (glow)", "Alpha (smoke)"};
                int blendIndex = static_cast<int>(pc.blendMode);
                if (ImGui::Combo("Blend Mode", &blendIndex, blends, 2))
                    instantEdit("Edit Particle Blend", [&] {
                        applyParticles([&](ParticleComponent& c) {
                            c.blendMode = static_cast<ParticleBlendMode>(blendIndex);
                        });
                    });
                bool looping = pc.looping;
                if (ImGui::Checkbox("Looping (respawn)", &looping))
                    instantEdit("Toggle Particle Looping", [&] {
                        applyParticles([&](ParticleComponent& c) { c.looping = looping; });
                    });
                ImGui::SameLine();
                bool worldSpace = pc.worldSpace;
                if (ImGui::Checkbox("World Space", &worldSpace))
                    instantEdit("Toggle Particle World Space", [&] {
                        applyParticles(
                            [&](ParticleComponent& c) { c.worldSpace = worldSpace; });
                    });
                tooltip("World: moving emitter leaves a trail. Local: the "
                        "cloud follows the entity rigidly.");
                dragIntField("Seed", static_cast<int>(pc.seed), 1.0f, 0, 1000000,
                             "Edit Particle Seed", [&](int value) {
                                 applyParticles([&](ParticleComponent& c) {
                                     c.seed = static_cast<std::uint32_t>(
                                         std::max(value, 0));
                                 });
                             });
                if (ImGui::SmallButton("Remove Particles")) {
                    instantEdit("Remove Particles",
                                [&] { editor_.setParticles(id, std::nullopt); });
                    setStatus(std::format("Removed particles from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("No particle emitter. The entity transform "
                                    "is the emitter; simulation runs on the GPU.");
                if (ImGui::SmallButton("Add Particles (fountain)"))
                    instantEdit("Add Particles", [&] {
                        ParticleComponent particles;
                        particles.shape = EmitterShape::Cone;
                        editor_.setParticles(id, particles);
                    });
                ImGui::SameLine();
                if (ImGui::SmallButton("Add Particles (burst)"))
                    instantEdit("Add Particles", [&] {
                        ParticleComponent particles;
                        particles.maxParticles = 20000;
                        particles.emissionRate = 8000.0f;
                        particles.lifetime = 2.6f;
                        particles.shape = EmitterShape::Cone;
                        particles.coneAngleDegrees = 180.0f;
                        particles.speed = 6.5f;
                        particles.gravity = {0.0f, -3.2f, 0.0f};
                        particles.drag = 0.55f;
                        editor_.setParticles(id, particles);
                    });
            }
        }

        if (ImGui::CollapsingHeader("Instancing", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->instancing) {
                const InstancingComponent& in = *display->instancing;
                ImGui::TextDisabled("%u instances, one draw call. The entity "
                                    "mesh/material is drawn per instance.",
                                    in.instanceCount());
                if (!display->mesh)
                    ImGui::TextColored(ImVec4{0.98f, 0.55f, 0.35f, 1.0f},
                                       "No mesh: assign one above to see the field.");
                dragIntField("Columns (X)", in.columns, 0.2f, 1, 512,
                             "Edit Instancing Columns", [&](int value) {
                                 applyInstancing([&](InstancingComponent& c) {
                                     c.columns = value;
                                 });
                             });
                dragIntField("Rows (Z)", in.rows, 0.2f, 1, 512,
                             "Edit Instancing Rows", [&](int value) {
                                 applyInstancing([&](InstancingComponent& c) {
                                     c.rows = value;
                                 });
                             });
                dragIntField("Layers (Y)", in.layers, 0.1f, 1, 512,
                             "Edit Instancing Layers", [&](int value) {
                                 applyInstancing([&](InstancingComponent& c) {
                                     c.layers = value;
                                 });
                             });
                dragFloatField("Spacing (m)", in.spacing, 0.02f, 0.01f, 100.0f,
                               "Edit Instancing Spacing", [&](float value) {
                                   applyInstancing([&](InstancingComponent& c) {
                                       c.spacing = value;
                                   });
                               });
                dragFloatField("Jitter (m)", in.jitter, 0.01f, 0.0f, 20.0f,
                               "Edit Instancing Jitter", [&](float value) {
                                   applyInstancing([&](InstancingComponent& c) {
                                       c.jitter = value;
                                   });
                               });
                dragFloatField("Scale Min", in.scaleMin, 0.01f, 0.01f, 20.0f,
                               "Edit Instancing Scale", [&](float value) {
                                   applyInstancing([&](InstancingComponent& c) {
                                       c.scaleMin = value;
                                       c.scaleMax = std::max(c.scaleMax, value);
                                   });
                               });
                dragFloatField("Scale Max", in.scaleMax, 0.01f, 0.01f, 20.0f,
                               "Edit Instancing Scale", [&](float value) {
                                   applyInstancing([&](InstancingComponent& c) {
                                       c.scaleMax = std::max(value, c.scaleMin);
                                   });
                               });
                dragFloatField("Rotation Jitter (deg)", in.rotationJitterDegrees, 1.0f,
                               0.0f, 360.0f, "Edit Instancing Rotation",
                               [&](float value) {
                                   applyInstancing([&](InstancingComponent& c) {
                                       c.rotationJitterDegrees = value;
                                   });
                               });
                color4Field("Colour A", in.colorA, "Edit Instancing Colour A",
                            [&](glm::vec4 value) {
                                applyInstancing([&](InstancingComponent& c) {
                                    c.colorA = value;
                                });
                            });
                color4Field("Colour B", in.colorB, "Edit Instancing Colour B",
                            [&](glm::vec4 value) {
                                applyInstancing([&](InstancingComponent& c) {
                                    c.colorB = value;
                                });
                            });
                bool castShadow = in.castShadow;
                if (ImGui::Checkbox("Cast Shadow", &castShadow))
                    instantEdit("Toggle Instancing Shadow", [&] {
                        applyInstancing(
                            [&](InstancingComponent& c) { c.castShadow = castShadow; });
                    });
                dragIntField("Seed##Instancing", static_cast<int>(in.seed), 1.0f, 0,
                             1000000, "Edit Instancing Seed", [&](int value) {
                                 applyInstancing([&](InstancingComponent& c) {
                                     c.seed = static_cast<std::uint32_t>(
                                         std::max(value, 0));
                                 });
                             });
                if (ImGui::SmallButton("Remove Instancing")) {
                    instantEdit("Remove Instancing",
                                [&] { editor_.setInstancing(id, std::nullopt); });
                    setStatus(std::format("Removed instancing from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("No instanced field. With instancing, the "
                                    "entity mesh is drawn many times in one "
                                    "draw call instead of once.");
                if (ImGui::SmallButton("Add Instancing (32x32 field)"))
                    instantEdit("Add Instancing", [&] {
                        editor_.setInstancing(id, InstancingComponent{});
                    });
            }
        }

        if (ImGui::CollapsingHeader("N-Body (GPU)", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (display->nbody) {
                const NBodyComponent& nb = *display->nbody;
                ImGui::TextDisabled(
                    "All-pairs gravity in a compute shader (float32, "
                    "visual scale). Changing seed or body count resets.");
                if (const auto error = nb.validationError())
                    ImGui::TextColored(ImVec4{0.98f, 0.55f, 0.35f, 1.0f},
                                       "Invalid: %s (renderer clamps)", error->c_str());
                dragIntField("Bodies", static_cast<int>(nb.bodyCount), 100.0f, 1,
                             262144, "Edit N-Body Count", [&](int value) {
                                 applyNBody([&](NBodyComponent& c) {
                                     c.bodyCount =
                                         static_cast<std::uint32_t>(std::max(value, 1));
                                 });
                             });
                dragFloatField("Central Mass", nb.centralMass, 1.0f, 0.0f, 100000.0f,
                               "Edit N-Body Central Mass", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.centralMass = value;
                                   });
                               });
                dragFloatField("Body Mass", nb.bodyMass, 0.001f, 0.0f, 10.0f,
                               "Edit N-Body Body Mass", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.bodyMass = value;
                                   });
                               });
                dragFloatField("Softening (m)", nb.softening, 0.005f, 0.0f, 5.0f,
                               "Edit N-Body Softening", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.softening = value;
                                   });
                               });
                dragFloatField("Disc Radius (m)", nb.discRadius, 0.05f, 0.1f, 100.0f,
                               "Edit N-Body Disc", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.discRadius = value;
                                   });
                               });
                dragFloatField("Time Scale", nb.timeScale, 0.02f, 0.0f, 20.0f,
                               "Edit N-Body Time Scale", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.timeScale = value;
                                   });
                               });
                dragIntField("Substeps", nb.substeps, 0.1f, 1, 64,
                             "Edit N-Body Substeps", [&](int value) {
                                 applyNBody([&](NBodyComponent& c) {
                                     c.substeps = value;
                                 });
                             });
                dragFloatField("Body Size (m)", nb.particleSize, 0.002f, 0.001f, 2.0f,
                               "Edit N-Body Size", [&](float value) {
                                   applyNBody([&](NBodyComponent& c) {
                                       c.particleSize = value;
                                   });
                               });
                color4Field("Inner Colour", nb.innerColor, "Edit N-Body Inner Colour",
                            [&](glm::vec4 value) {
                                applyNBody([&](NBodyComponent& c) {
                                    c.innerColor = value;
                                });
                            });
                color4Field("Outer Colour", nb.outerColor, "Edit N-Body Outer Colour",
                            [&](glm::vec4 value) {
                                applyNBody([&](NBodyComponent& c) {
                                    c.outerColor = value;
                                });
                            });
                dragIntField("Seed##NBody", static_cast<int>(nb.seed), 1.0f, 0,
                             1000000, "Edit N-Body Seed", [&](int value) {
                                 applyNBody([&](NBodyComponent& c) {
                                     c.seed = static_cast<std::uint32_t>(
                                         std::max(value, 0));
                                 });
                             });
                if (ImGui::SmallButton("Remove N-Body")) {
                    instantEdit("Remove N-Body",
                                [&] { editor_.setNBody(id, std::nullopt); });
                    setStatus(std::format("Removed N-body from '{}'", display->name));
                }
            } else {
                ImGui::TextDisabled("No GPU N-body system. A disc of bodies "
                                    "orbits the entity origin under mutual "
                                    "gravity, simulated in a compute shader.");
                if (ImGui::SmallButton("Add N-Body (16384 bodies)"))
                    instantEdit("Add N-Body", [&] {
                        editor_.setNBody(id, NBodyComponent{});
                    });
            }
        }

        ImGui::EndDisabled();
        ImGui::End();
    }

    void addLight(EntityId id, LightType type) {
        Light light;
        light.type = type;
        light.direction = glm::normalize(glm::vec3{-0.4f, -1.0f, -0.3f});
        light.intensity = type == LightType::Directional ? 2.5f
                          : type == LightType::Point     ? 18.0f
                                                         : 60.0f;
        instantEdit(std::string{"Add "} + lightTypeName(type) + " Light",
                    [&] { editor_.setLight(id, light); });
        setStatus(std::format("Added {} light", lightTypeName(type)));
    }

    // One texture-map slot row: current map, path field, Load/Clear, and
    // procedural presets where they make sense.
    template <typename ApplyMaterial>
    void drawTextureSlot(EntityId id, std::size_t slotIndex, const Material& material,
                         ApplyMaterial&& applyMaterial) {
        const TextureSlot& slot = kTextureSlots[slotIndex];
        const TexturePtr& texture = material.*slot.member;
        ImGui::PushID(static_cast<int>(slotIndex));
        ImGui::TextColored(ImVec4{0.75f, 0.85f, 1.0f, 1.0f}, "%s (%s)", slot.label,
                           slot.space == TextureColorSpace::Srgb ? "sRGB" : "linear");
        if (texture) {
            const std::string shown =
                texture->source.empty() ? texture->name : texture->source;
            ImGui::TextDisabled("%s  (%u x %u)", shown.c_str(), texture->width, texture->height);
        } else {
            ImGui::TextDisabled("(none)");
        }
        ImGui::SetNextItemWidth(-150.0f);
        ImGui::InputText("##TexturePath", texturePathBuffers_[slotIndex].data(),
                         texturePathBuffers_[slotIndex].size());
        tooltip("Image file path (PNG/JPEG/BMP/TGA/GIF), relative to the working "
                "directory, or a procedural:... descriptor");
        ImGui::SameLine();
        if (ImGui::Button("Load", ImVec2{64.0f, 0.0f})) {
            const std::string path = texturePathBuffers_[slotIndex].data();
            loadTextureIntoSlot(id, slotIndex, path, applyMaterial);
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!texture);
        if (ImGui::Button("Clear", ImVec2{64.0f, 0.0f})) {
            instantEdit(std::string{"Clear "} + slot.label, [&] {
                applyMaterial([&](Material& m) {
                    m.*slot.member = nullptr;
                    if (slotIndex == 0) m.baseColorAlpha = false;
                });
            });
            setStatus(std::format("Cleared {} map", slot.label));
        }
        ImGui::EndDisabled();

        // Procedural presets: real generated textures with serializable
        // sources, so a scene using them still round-trips through .nebula.
        if (slotIndex == 0) {
            ImGui::TextDisabled("Presets:");
            ImGui::SameLine();
            if (ImGui::SmallButton("Checker"))
                assignTextureToSlot(id, slotIndex,
                                    makeCheckerTexture("Checker", 256, 4,
                                                       {0.85f, 0.30f, 0.20f, 1.0f},
                                                       {0.95f, 0.85f, 0.70f, 1.0f},
                                                       TextureColorSpace::Srgb),
                                    applyMaterial);
            ImGui::SameLine();
            if (ImGui::SmallButton("Noise"))
                assignTextureToSlot(id, slotIndex,
                                    makeNoiseTexture("Noise", 256, 42, 0.25f, 0.95f,
                                                     TextureColorSpace::Srgb),
                                    applyMaterial);
            ImGui::SameLine();
            if (ImGui::SmallButton("Stripes"))
                assignTextureToSlot(id, slotIndex,
                                    makeStripesTexture("Stripes", 256, 8,
                                                       {0.20f, 0.45f, 0.80f, 1.0f},
                                                       {0.90f, 0.92f, 0.95f, 1.0f},
                                                       TextureColorSpace::Srgb),
                                    applyMaterial);
            ImGui::SameLine();
            if (ImGui::SmallButton("None")) {
                instantEdit("Clear Base Color", [&] {
                    applyMaterial([&](Material& m) {
                        m.baseColorMap = nullptr;
                        m.baseColorAlpha = false;
                    });
                });
            }
        } else if (slotIndex == 1) {
            ImGui::TextDisabled("Preset:");
            ImGui::SameLine();
            if (ImGui::SmallButton("Bumps"))
                assignTextureToSlot(id, slotIndex,
                                    makeBumpNormalTexture("Bumps", 256, 4.0f, 1.0f),
                                    applyMaterial);
        }
        ImGui::PopID();
    }

    template <typename ApplyMaterial>
    void assignTextureToSlot(EntityId /*id*/, std::size_t slotIndex, TexturePtr texture,
                             ApplyMaterial&& applyMaterial) {
        const TextureSlot& slot = kTextureSlots[slotIndex];
        const bool alpha = slotIndex == 0 && textureHasAlpha(texture);
        const std::string name = texture ? texture->name : std::string{};
        instantEdit(std::string{"Set "} + slot.label, [&] {
            applyMaterial([&](Material& m) {
                m.*slot.member = texture;
                if (slotIndex == 0) m.baseColorAlpha = alpha;
            });
        });
        setStatus(std::format("Set {} map to '{}'", slot.label, name));
    }

    template <typename ApplyMaterial>
    void loadTextureIntoSlot(EntityId id, std::size_t slotIndex, const std::string& path,
                             ApplyMaterial&& applyMaterial) {
        const TextureSlot& slot = kTextureSlots[slotIndex];
        if (path.empty()) {
            setStatus(std::format("Enter a path for the {} map first", slot.label), true);
            return;
        }
        try {
            TexturePtr texture = resolveTextureSource(path, slot.space);
            assignTextureToSlot(id, slotIndex, std::move(texture), applyMaterial);
            log::info("Editor: loaded {} map from {}", slot.label, path);
        } catch (const std::exception& e) {
            log::error("Editor: failed to load {} map from {}: {}", slot.label, path, e.what());
            setStatus(std::format("Texture load failed: {}", e.what()), true);
        }
    }

    // Scene-wide settings, shown when nothing is selected. Direct field
    // writes inside a transaction + noteMutation, per the Editor contract.
    void drawSceneSettings() {
        ImGui::TextUnformatted("Scene Settings");
        ImGui::TextDisabled("Scene '%s', %zu entities", scene_.name.c_str(), scene_.size());
        const bool runtime = editor_.inRuntime();
        ImGui::BeginDisabled(runtime);
        color4Field("Clear Color", scene_.clearColor, "Edit Clear Color",
                    [&](glm::vec4 value) {
                        scene_.clearColor = value;
                        editor_.noteMutation();
                    });
        color3Field("Ambient Light", scene_.ambientLight, "Edit Ambient Light",
                    [&](glm::vec3 value) {
                        scene_.ambientLight = value;
                        editor_.noteMutation();
                    });
        color3Field("Fog Color", scene_.fogColor, "Edit Fog Color", [&](glm::vec3 value) {
            scene_.fogColor = value;
            editor_.noteMutation();
        });
        sliderField("Fog Density", scene_.fogDensity, 0.0f, 0.1f, "Edit Fog Density",
                    [&](float value) {
                        scene_.fogDensity = value;
                        editor_.noteMutation();
                    });

        // Environment (M5): analytic sky gradient + the ambient light it
        // produces. Same direct-write + noteMutation pattern as above, so
        // snapshot undo covers these edits like every other scene setting.
        ImGui::Separator();
        ImGui::TextUnformatted("Environment");
        bool skyEnabled = scene_.environment.skyEnabled;
        if (ImGui::Checkbox("Sky Enabled", &skyEnabled)) {
            instantEdit(skyEnabled ? "Enable Sky" : "Disable Sky", [&] {
                scene_.environment.skyEnabled = skyEnabled;
                editor_.noteMutation();
            });
        }
        tooltip("Draw the sky gradient as the background. Off shows the clear "
                "colour instead; the sky still lights the scene either way "
                "(see Ambient Intensity).");
        color3Field("Zenith Color", scene_.environment.zenithColor, "Edit Zenith Color",
                    [&](glm::vec3 value) {
                        scene_.environment.zenithColor = value;
                        editor_.noteMutation();
                    });
        color3Field("Horizon Color", scene_.environment.horizonColor, "Edit Horizon Color",
                    [&](glm::vec3 value) {
                        scene_.environment.horizonColor = value;
                        editor_.noteMutation();
                    });
        color3Field("Ground Color", scene_.environment.groundColor, "Edit Ground Color",
                    [&](glm::vec3 value) {
                        scene_.environment.groundColor = value;
                        editor_.noteMutation();
                    });
        sliderField("Sky Intensity", scene_.environment.skyIntensity, 0.0f, 4.0f,
                    "Edit Sky Intensity", [&](float value) {
                        scene_.environment.skyIntensity = value;
                        editor_.noteMutation();
                    });
        sliderField("Ambient Intensity", scene_.environment.ambientIntensity, 0.0f, 4.0f,
                    "Edit Ambient Intensity", [&](float value) {
                        scene_.environment.ambientIntensity = value;
                        editor_.noteMutation();
                    });
        ImGui::TextDisabled("Ambient light comes from the sky colours above; "
                            "Ambient Light is an extra flat term on top.");

        // Post (M5): exposure + tone mapping of the HDR frame.
        ImGui::Separator();
        ImGui::TextUnformatted("Post Processing");
        if (ImGui::BeginCombo("Tone Mapping", toneMappingName(scene_.post.toneMapping))) {
            for (const ToneMapping mode :
                 {ToneMapping::None, ToneMapping::Reinhard, ToneMapping::ACES}) {
                if (ImGui::Selectable(toneMappingName(mode), scene_.post.toneMapping == mode)) {
                    instantEdit("Change Tone Mapping", [&] {
                        scene_.post.toneMapping = mode;
                        editor_.noteMutation();
                    });
                }
            }
            ImGui::EndCombo();
        }
        tooltip("How HDR lighting is squeezed into display range. ACES is the "
                "filmic default; None shows raw linear values, clamped.");
        sliderField("Exposure", scene_.post.exposure, 0.05f, 4.0f, "Edit Exposure",
                    [&](float value) {
                        scene_.post.exposure = value;
                        editor_.noteMutation();
                    });
        // MSAA + bloom (M10). Changing MSAA recreates the scene
        // pipelines (a brief hitch, like a resize); the profiler shows
        // the sample count actually used after GPU clamping.
        {
            const std::string msaaPreview =
                scene_.post.msaaSamples <= 1
                    ? "Off"
                    : std::format("{}x", scene_.post.msaaSamples);
            if (ImGui::BeginCombo("MSAA", msaaPreview.c_str())) {
                for (const int samples : {1, 2, 4, 8}) {
                    const std::string label =
                        samples == 1 ? "Off" : std::format("{}x", samples);
                    if (ImGui::Selectable(label.c_str(),
                                          scene_.post.msaaSamples == samples)) {
                        instantEdit("Change MSAA", [&] {
                            scene_.post.msaaSamples = samples;
                            editor_.noteMutation();
                        });
                    }
                }
                ImGui::EndCombo();
            }
            tooltip("Multisampled HDR scene pass, resolved before bloom and "
                    "tone mapping. Clamped to what the GPU supports; the "
                    "profiler reports the count actually used.");
            bool bloomEnabled = scene_.post.bloomEnabled;
            if (ImGui::Checkbox("Bloom", &bloomEnabled)) {
                instantEdit(bloomEnabled ? "Enable Bloom" : "Disable Bloom", [&] {
                    scene_.post.bloomEnabled = bloomEnabled;
                    editor_.noteMutation();
                });
            }
            tooltip("Bright-pass + blur glow composited before tone mapping. "
                    "The threshold is in post-exposure units, so raising "
                    "exposure blooms more.");
            ImGui::BeginDisabled(!scene_.post.bloomEnabled);
            sliderField("Bloom Threshold", scene_.post.bloomThreshold, 0.0f, 4.0f,
                        "Edit Bloom Threshold", [&](float value) {
                            scene_.post.bloomThreshold = value;
                            editor_.noteMutation();
                        });
            sliderField("Bloom Soft Knee", scene_.post.bloomSoftKnee, 0.0f, 1.0f,
                        "Edit Bloom Soft Knee", [&](float value) {
                            scene_.post.bloomSoftKnee = value;
                            editor_.noteMutation();
                        });
            sliderField("Bloom Intensity", scene_.post.bloomIntensity, 0.0f, 2.0f,
                        "Edit Bloom Intensity", [&](float value) {
                            scene_.post.bloomIntensity = value;
                            editor_.noteMutation();
                        });
            sliderField("Bloom Radius", scene_.post.bloomRadius, 0.25f, 4.0f,
                        "Edit Bloom Radius", [&](float value) {
                            scene_.post.bloomRadius = value;
                            editor_.noteMutation();
                        });
            ImGui::EndDisabled();
        }

        // Physics (M7): world settings for Play mode. Direct writes +
        // noteMutation like the sections above, so undo covers them.
        ImGui::Separator();
        ImGui::TextUnformatted("Physics");
        dragVec3Field("Gravity (m/s^2)", glm::vec3{scene_.physics.gravity}, 0.05f,
                      "Edit Gravity", [&](glm::vec3 value) {
                          scene_.physics.gravity = {value.x, value.y, value.z};
                          editor_.noteMutation();
                      });
        bool nBody = scene_.physics.nBodyGravity;
        if (ImGui::Checkbox("N-Body Gravity", &nBody)) {
            instantEdit(nBody ? "Enable N-Body Gravity" : "Disable N-Body Gravity",
                        [&] {
                            scene_.physics.nBodyGravity = nBody;
                            editor_.noteMutation();
                        });
        }
        tooltip("Pairwise Newtonian gravity between bodies (orbits). "
                "O(n^2); combine with zero uniform gravity for space scenes.");
        dragFloatField("Gravitational Constant (G)",
                       static_cast<float>(scene_.physics.gravitationalConstant), 0.01f,
                       0.0f, 1000.0f, "Edit G", [&](float value) {
                           scene_.physics.gravitationalConstant = value;
                           editor_.noteMutation();
                       });
        dragFloatField("Softening^2 (m^2)",
                       static_cast<float>(scene_.physics.softeningSquared), 0.0001f,
                       0.0f, 1.0f, "Edit Softening", [&](float value) {
                           scene_.physics.softeningSquared = value;
                           editor_.noteMutation();
                       });
        tooltip("N-body softening: prevents singular forces on close passes, "
                "at the cost of slightly wrong physics inside ~sqrt(softening).");
        const bool leapfrog =
            scene_.physics.integrator == physics::Integrator::LeapfrogKdk;
        if (ImGui::BeginCombo("Integrator", leapfrog ? "Leapfrog (KDK)" : "Semi-implicit Euler")) {
            if (ImGui::Selectable("Leapfrog (KDK)", leapfrog)) {
                instantEdit("Change Integrator", [&] {
                    scene_.physics.integrator = physics::Integrator::LeapfrogKdk;
                    editor_.noteMutation();
                });
            }
            if (ImGui::Selectable("Semi-implicit Euler", !leapfrog)) {
                instantEdit("Change Integrator", [&] {
                    scene_.physics.integrator = physics::Integrator::SemiImplicitEuler;
                    editor_.noteMutation();
                });
            }
            ImGui::EndCombo();
        }
        tooltip("Leapfrog conserves orbital energy far better; Euler is one "
                "force evaluation cheaper per step.");
        ImGui::EndDisabled();
        if (runtime) ImGui::TextDisabled("Stop play mode to edit scene settings.");
    }

    // --- asset browser ------------------------------------------------------------------
    enum class AssetCategory { Models, Textures, Materials, Shaders, Scenes, Other, Count };
    struct AssetEntry {
        std::string relativePath; // display path under the root
        std::string fullPath;
        AssetCategory category = AssetCategory::Other;
        std::uintmax_t size = 0;
    };
    static constexpr std::array<const char*, 6> kCategoryNames{
        "Models", "Textures", "Materials", "Shaders", "Scenes", "Other"};

    static AssetCategory categorize(const fs::path& path) {
        const std::string ext = lowerExtension(path);
        if (ext == ".gltf" || ext == ".glb" || ext == ".obj" || ext == ".fbx")
            return AssetCategory::Models;
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
            ext == ".tga" || ext == ".gif")
            return AssetCategory::Textures;
        if (ext == ".material" || ext == ".json") return AssetCategory::Materials;
        if (ext == ".vert" || ext == ".frag" || ext == ".glsl") return AssetCategory::Shaders;
        if (ext == ".nebula") return AssetCategory::Scenes;
        return AssetCategory::Other;
    }

    void refreshAssets() {
        assets_.clear();
        assetsTruncated_ = false;
        const fs::path root{assetRoot_.data()};
        std::error_code ec;
        assetRootExists_ = fs::is_directory(root, ec);
        if (!assetRootExists_) return;
        constexpr std::size_t kMaxAssets = 4000;
        fs::recursive_directory_iterator it{root, fs::directory_options::skip_permission_denied,
                                            ec};
        if (ec) {
            log::warn("Editor: cannot scan asset root {}: {}", root.string(), ec.message());
            return;
        }
        for (const fs::directory_entry& entry : it) {
            std::error_code entryEc;
            if (!entry.is_regular_file(entryEc)) continue;
            if (assets_.size() >= kMaxAssets) {
                assetsTruncated_ = true;
                break;
            }
            AssetEntry asset;
            asset.fullPath = entry.path().string();
            asset.relativePath = fs::relative(entry.path(), root, entryEc).string();
            if (entryEc) asset.relativePath = entry.path().filename().string();
            asset.category = categorize(entry.path());
            asset.size = entry.file_size(entryEc);
            if (entryEc) asset.size = 0;
            assets_.push_back(std::move(asset));
        }
        std::sort(assets_.begin(), assets_.end(), [](const AssetEntry& a, const AssetEntry& b) {
            if (a.category != b.category) return a.category < b.category;
            return a.relativePath < b.relativePath;
        });
    }

    void drawAssetsPanel() {
        if (!ImGui::Begin("Assets", &showAssets_)) {
            ImGui::End();
            return;
        }
        if (!assetsScanned_) {
            refreshAssets();
            assetsScanned_ = true;
        }
        ImGui::SetNextItemWidth(-110.0f);
        ImGui::InputText("##AssetRoot", assetRoot_.data(), assetRoot_.size());
        tooltip("Asset root folder, relative to the working directory");
        ImGui::SameLine();
        if (ImGui::Button("Refresh", ImVec2{96.0f, 0.0f})) {
            refreshAssets();
            setStatus(std::format("Scanned {}: {} files", assetRoot_.data(), assets_.size()));
        }
        ImGui::SetNextItemWidth(-238.0f);
        ImGui::InputText("##ImportPath", importPath_.data(), importPath_.size());
        tooltip("Path of a file: Import copies it into <root>/imported/; Import Model "
                "places a glTF/GLB model from this path directly into the scene");
        ImGui::SameLine();
        if (ImGui::Button("Import", ImVec2{96.0f, 0.0f})) importAsset();
        tooltip("Copy the file into <root>/imported/ (catalogues it; does not place "
                "anything in the scene)");
        ImGui::SameLine();
        ImGui::BeginDisabled(editor_.inRuntime());
        if (ImGui::Button("Import Model", ImVec2{128.0f, 0.0f}))
            placeModel(importPath_.data());
        ImGui::EndDisabled();
        tooltip(editor_.inRuntime()
                    ? "Stop play mode to import a model into the scene"
                    : "Import the glTF/GLB model at this path into the scene, under the "
                      "selected entity or at the scene root; the file is not copied");

        if (!assetRootExists_) {
            ImGui::TextColored(ImVec4{0.98f, 0.80f, 0.35f, 1.0f},
                               "Asset folder '%s' does not exist yet.", assetRoot_.data());
            ImGui::TextWrapped("Create it, or point the root at an existing folder "
                               "(for example the repository's assets/ folder) and Refresh.");
            if (ImGui::Button("Create Folder")) {
                std::error_code ec;
                fs::create_directories(fs::path{assetRoot_.data()}, ec);
                if (ec) {
                    log::error("Editor: cannot create {}: {}", assetRoot_.data(), ec.message());
                    setStatus(std::format("Cannot create folder: {}", ec.message()), true);
                } else {
                    refreshAssets();
                    setStatus(std::format("Created asset folder {}", assetRoot_.data()));
                }
            }
            ImGui::End();
            return;
        }

        ImGui::TextDisabled("%zu files under %s%s", assets_.size(), assetRoot_.data(),
                            assetsTruncated_ ? " (list truncated)" : "");
        // Slot used by "Apply to selected" on texture rows.
        ImGui::SetNextItemWidth(190.0f);
        if (ImGui::BeginCombo("Apply texture to",
                              kTextureSlots[static_cast<std::size_t>(assetApplySlot_)].label)) {
            for (std::size_t i = 0; i < kTextureSlots.size(); ++i) {
                if (ImGui::Selectable(kTextureSlots[i].label,
                                      assetApplySlot_ == static_cast<int>(i)))
                    assetApplySlot_ = static_cast<int>(i);
            }
            ImGui::EndCombo();
        }

        ImGui::BeginChild("##AssetList", ImVec2{0.0f, 0.0f}, ImGuiChildFlags_Borders);
        for (std::size_t categoryIndex = 0;
             categoryIndex < static_cast<std::size_t>(AssetCategory::Count); ++categoryIndex) {
            const auto category = static_cast<AssetCategory>(categoryIndex);
            std::size_t count = 0;
            for (const AssetEntry& asset : assets_)
                if (asset.category == category) ++count;
            if (count == 0) continue;
            const std::string header =
                std::format("{} ({})", kCategoryNames[categoryIndex], count);
            if (!ImGui::CollapsingHeader(header.c_str(), ImGuiTreeNodeFlags_DefaultOpen))
                continue;
            for (const AssetEntry& asset : assets_) {
                if (asset.category != category) continue;
                ImGui::PushID(asset.fullPath.c_str());
                const std::string row =
                    std::format("{}  ({})", asset.relativePath, formatBytes(asset.size));
                if (ImGui::Selectable(row.c_str(), selectedAsset_ == asset.fullPath))
                    selectedAsset_ = asset.fullPath;
                drawAssetActions(asset);
                ImGui::PopID();
            }
        }
        if (assets_.empty())
            ImGui::TextDisabled("No files found. Import a texture, scene or model to get "
                                "started.");
        ImGui::EndChild();
        ImGui::End();
    }

    void drawAssetActions(const AssetEntry& asset) {
        if (selectedAsset_ != asset.fullPath) return;
        ImGui::Indent(16.0f);
        switch (asset.category) {
        case AssetCategory::Textures: {
            const bool canApply = editor_.selected != kNoEntity && !editor_.inRuntime();
            ImGui::BeginDisabled(!canApply);
            if (ImGui::SmallButton("Apply to Selected")) {
                const std::size_t slotIndex = static_cast<std::size_t>(assetApplySlot_);
                const EntityId id = editor_.selected;
                auto applyMaterial = [&](auto&& mutate) {
                    const Entity* entity = scene_.find(id);
                    if (!entity) return;
                    Material material = entity->material;
                    mutate(material);
                    editor_.setMaterial(id, material);
                };
                loadTextureIntoSlot(id, slotIndex, asset.fullPath, applyMaterial);
            }
            ImGui::EndDisabled();
            if (editor_.selected == kNoEntity)
                ImGui::TextDisabled("Select an entity first, then apply.");
            else if (editor_.inRuntime())
                ImGui::TextDisabled("Stop play mode to change materials.");
            break;
        }
        case AssetCategory::Scenes:
            if (ImGui::SmallButton("Load Scene")) loadSceneFromPath(asset.fullPath);
            ImGui::SameLine();
            ImGui::TextDisabled("Replaces the current scene (stops play, clears undo).");
            break;
        case AssetCategory::Models: {
            const std::string ext = lowerExtension(fs::path{asset.fullPath});
            if (ext != ".gltf" && ext != ".glb") {
                ImGui::TextDisabled("Only glTF/GLB models can be placed in the scene; "
                                    "this file is catalogued only.");
                break;
            }
            // Copy the parent name before the button: a failed import rolls
            // the scene back by assignment, which would dangle a pointer
            // into the old entity deque.
            const Entity* parentEntity = editor_.selectedEntity();
            const bool hasParent = parentEntity != nullptr;
            const std::string parentName = hasParent ? parentEntity->name : std::string{};
            ImGui::BeginDisabled(editor_.inRuntime());
            if (ImGui::SmallButton("Place in Scene")) placeModel(asset.fullPath);
            ImGui::EndDisabled();
            tooltip(editor_.inRuntime()
                        ? "Stop play mode to place a model in the scene"
                        : "Import this model into the scene (one undo step; the imported "
                          "root becomes the selection)");
            ImGui::SameLine();
            if (editor_.inRuntime())
                ImGui::TextDisabled("Stop play mode to place models.");
            else if (hasParent)
                ImGui::TextDisabled("Places under selected '%s'.", parentName.c_str());
            else
                ImGui::TextDisabled("Places at the scene root (origin); select an entity "
                                    "first to place under it.");
            break;
        }
        case AssetCategory::Materials:
            ImGui::TextDisabled("Material files are catalogued only; edit materials "
                                "in the Inspector.");
            break;
        case AssetCategory::Shaders:
            ImGui::TextDisabled("Shaders are compiled into the engine at build time; "
                                "edit assets/shaders and rebuild.");
            break;
        default:
            ImGui::TextDisabled("No editor action for this file type.");
            break;
        }
        ImGui::Unindent(16.0f);
    }

    void importAsset() {
        const fs::path source{importPath_.data()};
        if (source.empty()) {
            setStatus("Import failed: enter a file path first", true);
            return;
        }
        std::error_code ec;
        if (!fs::is_regular_file(source, ec)) {
            log::error("Editor: import source {} is not a file", source.string());
            setStatus(std::format("Import failed: {} is not a file", source.string()), true);
            return;
        }
        const fs::path destinationDir = fs::path{assetRoot_.data()} / "imported";
        fs::create_directories(destinationDir, ec);
        if (ec) {
            log::error("Editor: cannot create {}: {}", destinationDir.string(), ec.message());
            setStatus(std::format("Import failed: {}", ec.message()), true);
            return;
        }
        const fs::path destination = destinationDir / source.filename();
        if (fs::exists(destination, ec)) {
            setStatus(std::format("Import skipped: {} already exists", destination.string()),
                      true);
            return;
        }
        fs::copy_file(source, destination, ec);
        if (ec) {
            log::error("Editor: import copy failed: {}", ec.message());
            setStatus(std::format("Import failed: {}", ec.message()), true);
            return;
        }
        log::info("Editor: imported {} -> {}", source.string(), destination.string());
        setStatus(std::format("Imported {}", destination.string()));
        refreshAssets();
    }

    // --- console panel --------------------------------------------------------------------
    void drawConsolePanel() {
        if (!ImGui::Begin("Console", &showConsole_)) {
            ImGui::End();
            return;
        }
        ImGui::Checkbox("Debug", &consoleShowDebug_);
        ImGui::SameLine();
        ImGui::Checkbox("Info", &consoleShowInfo_);
        ImGui::SameLine();
        ImGui::Checkbox("Warning", &consoleShowWarning_);
        ImGui::SameLine();
        ImGui::Checkbox("Error", &consoleShowError_);
        ImGui::SameLine(0.0f, 16.0f);
        ImGui::Checkbox("Auto-scroll", &consoleAutoScroll_);
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear")) {
            log::clearHistory();
            consoleLastSequence_ = 0;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Copy All")) {
            std::string all;
            for (const log::Entry& entry : log::history())
                all += std::format("[{}] {}: {}\n", entry.timestamp, levelName(entry.level),
                                   entry.message);
            ImGui::SetClipboardText(all.c_str());
            setStatus("Console copied to clipboard");
        }
        ImGui::Separator();
        ImGui::BeginChild("##ConsoleLog", ImVec2{0.0f, 0.0f}, ImGuiChildFlags_None,
                          ImGuiWindowFlags_HorizontalScrollbar);
        const std::vector<log::Entry> entries = log::history();
        for (const log::Entry& entry : entries) {
            if (!consoleLevelShown(entry.level)) continue;
            ImGui::TextDisabled("[%s]", entry.timestamp.c_str());
            ImGui::SameLine();
            ImGui::TextColored(levelColor(entry.level), "%-7s", levelName(entry.level));
            ImGui::SameLine();
            ImGui::TextWrapped("%s", entry.message.c_str());
        }
        const std::uint64_t lastSequence = entries.empty() ? 0 : entries.back().sequence;
        if (consoleAutoScroll_ && lastSequence != consoleLastSequence_)
            ImGui::SetScrollHereY(1.0f);
        consoleLastSequence_ = lastSequence;
        ImGui::EndChild();
        ImGui::End();
    }

    static const char* levelName(log::Level level) {
        switch (level) {
        case log::Level::Debug: return "DEBUG";
        case log::Level::Info: return "INFO";
        case log::Level::Warning: return "WARN";
        case log::Level::Error: return "ERROR";
        }
        return "?";
    }
    static ImVec4 levelColor(log::Level level) {
        switch (level) {
        case log::Level::Debug: return {0.60f, 0.65f, 0.75f, 1.0f};
        case log::Level::Info: return {0.85f, 0.90f, 0.98f, 1.0f};
        case log::Level::Warning: return {0.98f, 0.80f, 0.35f, 1.0f};
        case log::Level::Error: return {1.0f, 0.45f, 0.40f, 1.0f};
        }
        return {1.0f, 1.0f, 1.0f, 1.0f};
    }
    bool consoleLevelShown(log::Level level) const {
        switch (level) {
        case log::Level::Debug: return consoleShowDebug_;
        case log::Level::Info: return consoleShowInfo_;
        case log::Level::Warning: return consoleShowWarning_;
        case log::Level::Error: return consoleShowError_;
        }
        return true;
    }

    // --- profiler panel ---------------------------------------------------------------------
    void drawProfilerPanel() {
        if (!ImGui::Begin("Profiler", &showProfiler_)) {
            ImGui::End();
            return;
        }
        const RenderStats stats = renderer_.stats();
        const float fps = ImGui::GetIO().Framerate;
        ImGui::Text("FPS %.1f   CPU frame %.2f ms", static_cast<double>(fps),
                    static_cast<double>(cpuFrameMs_));
        if (stats.gpuTimeAvailable)
            ImGui::Text("GPU frame %.2f ms (timestamp queries)",
                        static_cast<double>(stats.gpuFrameMs));
        else
            ImGui::TextDisabled("GPU frame time unavailable (no timestamp support)");
        ImGui::Separator();
        ImGui::Text("Draw calls %u   visible items %zu   culled %u", stats.drawCalls,
                    lastVisibleItems_, stats.culledItems);
        ImGui::Text("Triangles %u   vertices %u   active lights %u (frame lights %zu)",
                    stats.triangles, stats.vertices, stats.activeLights, lastLightCount_);
        ImGui::Text("HDR %s   tone mapping %s   exposure %.2f",
                    stats.hdrEnabled ? "on" : "off",
                    toneMappingName(scene_.post.toneMapping),
                    static_cast<double>(scene_.post.exposure));
        if (stats.shadowMapSize > 0)
            ImGui::Text("Shadow passes: %u draws, %u triangles, largest map %u x %u, "
                        "lights %u (%u dir / %u spot / %u point)",
                        stats.shadowDrawCalls, stats.shadowTriangles, stats.shadowMapSize,
                        stats.shadowMapSize, stats.shadowLights,
                        stats.directionalShadowLights, stats.spotShadowLights,
                        stats.pointShadowLights);
        else
            ImGui::TextDisabled("Shadow passes: none (no shadow-casting light)");
        ImGui::Text("MSAA %ux   bloom %s", stats.msaaSamples,
                    stats.bloomEnabled ? "on" : "off");
        if (stats.bloomEnabled)
            ImGui::SameLine(), ImGui::Text("(%u x %u)", stats.bloomWidth, stats.bloomHeight);
        if (stats.computeSupported) {
            if (stats.gpuComputeTimeAvailable)
                ImGui::Text("GPU compute %.3f ms (particle simulation)",
                            static_cast<double>(stats.gpuComputeMs));
            ImGui::Text("Particles: %u systems, %u capacity, %u draws",
                        stats.particleSystems, stats.particleCapacity,
                        stats.particleDrawCalls);
        } else {
            ImGui::TextDisabled("Compute unavailable: GPU particles disabled");
        }
        if (stats.nbodySystems > 0)
            ImGui::Text("N-body: %u systems, %u bodies", stats.nbodySystems,
                        stats.nbodyBodies);
        ImGui::Text("Instanced: %u draws, %u instances", stats.instancedDrawCalls,
                    stats.instancedInstances);
        ImGui::Text("Streamed uploads: %llu KiB in %u uploads (%.3f ms CPU)",
                    static_cast<unsigned long long>(stats.streamedBytes / 1024),
                    stats.dynamicUploads,
                    static_cast<double>(stats.dynamicUploadCpuMs));
        ImGui::Text("Viewport %u x %u", stats.viewportWidth, stats.viewportHeight);
        ImGui::Text("GPU meshes %zu (%s)   GPU textures %zu (%s)", stats.loadedMeshes,
                    formatBytes(stats.meshBytes).c_str(), stats.loadedTextures,
                    formatBytes(stats.textureBytes).c_str());
        ImGui::Separator();
        const std::string frameOverlay = std::format("{:.2f} ms", cpuFrameMs_);
        ImGui::PlotLines("Frame ms", frameMsHistory_.data(),
                         static_cast<int>(frameMsHistory_.size()), 0, frameOverlay.c_str(),
                         0.0f, 33.3f, ImVec2{0.0f, 64.0f});
        const std::string drawOverlay = std::format("{} draws", stats.drawCalls);
        ImGui::PlotLines("Draw calls", drawCallHistory_.data(),
                         static_cast<int>(drawCallHistory_.size()), 0, drawOverlay.c_str(),
                         0.0f, FLT_MAX, ImVec2{0.0f, 64.0f});
        ImGui::Separator();
        if (const auto diagnostics = editor_.physicsDiagnostics()) {
            ImGui::Text("Physics: %zu bodies (%zu dynamic, %zu sleeping), %zu contacts, "
                        "%zu broadphase pairs",
                        diagnostics->bodyCount, diagnostics->dynamicCount,
                        diagnostics->sleepingCount, diagnostics->contactCount,
                        diagnostics->broadphasePairs);
            ImGui::Text("Energy %.6g J (kinetic %.6g + potential %.6g)   t=%.2f s, "
                        "%llu steps",
                        diagnostics->totalEnergy, diagnostics->kineticEnergy,
                        diagnostics->potentialEnergy, diagnostics->simulatedTime,
                        static_cast<unsigned long long>(diagnostics->stepCount));
            ImGui::Text("Momentum (%.4g, %.4g, %.4g) kg m/s",
                        diagnostics->momentum.x, diagnostics->momentum.y,
                        diagnostics->momentum.z);
            ImGui::TextDisabled("Watch total energy: drift means dt is too large "
                                "or contacts are injecting energy.");
            if (diagnostics->jointCount > 0 || !diagnostics->cloth.empty() ||
                !diagnostics->softBodies.empty()) {
                ImGui::Text("Joints %zu (%zu broken), constraint error max %.3g / "
                            "mean %.3g, solver iterations %d, CCD clamps %zu",
                            diagnostics->jointCount, diagnostics->brokenJointCount,
                            diagnostics->maxConstraintError,
                            diagnostics->meanConstraintError,
                            diagnostics->solverIterationsUsed,
                            diagnostics->ccdClampCount);
                for (std::size_t i = 0; i < diagnostics->cloth.size(); ++i) {
                    const physics::ClothStats& cloth = diagnostics->cloth[i];
                    ImGui::Text("Cloth %zu: %zu particles, %zu constraints, %zu "
                                "pinned, max stretch %.3g, max speed %.3g m/s",
                                i + 1, cloth.particleCount, cloth.constraintCount,
                                cloth.pinnedCount, cloth.maxStretch, cloth.maxSpeed);
                }
                for (std::size_t i = 0; i < diagnostics->softBodies.size(); ++i) {
                    const physics::SoftBodyStats& soft = diagnostics->softBodies[i];
                    ImGui::Text("Soft body %zu: %zu particles, volume ratio %.4f, "
                                "max stretch %.3g, centroid (%.2f, %.2f, %.2f)",
                                i + 1, soft.particleCount, soft.volumeRatio,
                                soft.maxStretch, soft.centroid.x, soft.centroid.y,
                                soft.centroid.z);
                }
            }
        } else {
            ImGui::TextDisabled("Physics: press Play to build the runtime world "
                                "(%zu authored bodies).",
                                static_cast<std::size_t>(std::count_if(
                                    scene_.entities().begin(), scene_.entities().end(),
                                    [](const Entity& entity) {
                                        return entity.physics.has_value();
                                    })));
        }
        ImGui::TextDisabled("Stats describe the last drawn frame; CPU frame time is "
                            "measured in the editor loop, GPU time only when the "
                            "device supports timestamp queries.");
        ImGui::End();
    }

    // --- members ----------------------------------------------------------------------------
    Window& window_;
    Renderer& renderer_;
    EditorUi& ui_;
    Scene scene_;
    Editor editor_;
    FixedTimestep timestep_;
    double simTime_ = 0.0;
    double particleElapsed_ = 0.0; // M9 particle clock
    MeshPtr axesMesh_;

    bool styleApplied_ = false;
    bool resetLayout_ = false;
    bool showControls_ = false;
    bool showHierarchy_ = true;
    bool showViewport_ = true;
    bool showInspector_ = true;
    bool showConsole_ = true;
    bool showProfiler_ = true;
    bool showAssets_ = true;

    std::string status_ = "Ready";
    bool statusIsError_ = false;
    std::array<char, 512> scenePath_{};

    bool transactionOpen_ = false;
    std::string transactionOwner_;

    // Viewport interaction state.
    ImVec2 viewportRectMin_{0.0f, 0.0f};
    ImVec2 viewportRectSize_{0.0f, 0.0f};
    float viewportAspect_ = 16.0f / 9.0f;
    bool viewportHovered_ = false;
    bool viewportFocused_ = false;
    bool looking_ = false;
    bool pickCandidate_ = false;
    bool pickPressOnGizmo_ = false;
    ImVec2 pickPressPos_{0.0f, 0.0f};
    bool gizmoDragging_ = false;
    GizmoAxis gizmoDragAxis_ = GizmoAxis::None;
    GizmoAxis gizmoHoverAxis_ = GizmoAxis::None;
    ImVec2 gizmoDragStart_{0.0f, 0.0f};
    float gizmoWorldPerPixel_ = 0.01f;
    float gizmoDragWorldPerPixel_ = 0.01f; // captured at drag start

    // Inspector buffers (synced when the selection changes).
    std::array<char, 128> nameBuffer_{};
    EntityId nameBufferOwner_ = kNoEntity;
    bool nameFieldWasActive_ = false;
    std::array<std::array<char, 512>, 6> texturePathBuffers_{};
    EntityId textureBufferOwner_ = kNoEntity;

    // Hierarchy rename popup.
    EntityId renameTarget_ = kNoEntity;
    std::array<char, 128> renameBuffer_{};
    bool renamePopupRequested_ = false;

    // Assets.
    std::array<char, 512> assetRoot_{};
    std::array<char, 512> importPath_{};
    std::vector<AssetEntry> assets_;
    bool assetsScanned_ = false;
    bool assetRootExists_ = false;
    bool assetsTruncated_ = false;
    std::string selectedAsset_;
    int assetApplySlot_ = 0;

    // Console.
    bool consoleShowDebug_ = true;
    bool consoleShowInfo_ = true;
    bool consoleShowWarning_ = true;
    bool consoleShowError_ = true;
    bool consoleAutoScroll_ = true;
    std::uint64_t consoleLastSequence_ = 0;

    // Profiler.
    float cpuFrameMs_ = 0.0f;
    std::array<float, 120> frameMsHistory_{};
    std::array<float, 120> drawCallHistory_{};
    std::size_t lastVisibleItems_ = 0;
    std::size_t lastLightCount_ = 0;

    std::string screenshotPath_;
    int screenshotFrame_ = 30;
};

} // namespace

namespace {

void printEditorHelp() {
    std::fputs(
        "Nebula editor -- Dear ImGui visual editor\n"
        "\n"
        "Usage: nebula_editor [options]\n"
        "\n"
        "Options:\n"
        "  --help, -h              print this help and exit (code 0)\n"
        "  --frames N              run N frames and exit (smoke test; exit 2 if\n"
        "                          validation reported errors)\n"
        "  --screenshot PATH.ppm   save an editor frame near the end as PPM\n"
        "  --scene PATH.nebula     load a scene file instead of examples/demo.nebula\n"
        "  --validation            force the Vulkan validation layer on\n"
        "  --no-validation         force it off (default: on in Debug builds;\n"
        "                          NEBULA_VALIDATION=1|0 also works)\n"
        "\n"
        "Note: there are no native file dialogs yet -- scene/model/texture\n"
        "paths are text fields in the toolbar and Assets panel.\n",
        stdout);
}

} // namespace

int main(int argc, char** argv) {
    // Declared outside the try block: validation messages during
    // shutdown count too.
    ValidationMessageCounts validationMessages;
    bool validationEnabled = false;
    try {
        int maxFrames = 0;
        std::optional<bool> validationChoice;
        std::string scenePath;
        std::string screenshotPath;

        // --frames N      run N frames and exit (smoke test)
        // --screenshot P  save the editor frame near the end as a PPM image
        // --scene P       load a .nebula scene file instead of the demo
        // --validation    force the Vulkan validation layer on (also
        //                 NEBULA_VALIDATION=1; default: on in Debug)
        // --no-validation force it off
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                printEditorHelp();
                return 0;
            }
            if (argument == "--validation" || argument == "--no-validation") {
                validationChoice = argument == "--validation";
                continue;
            }
            const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
            bool ok = !value.empty();
            if (argument == "--frames") {
                ok = ok && std::from_chars(value.data(), value.data() + value.size(), maxFrames)
                                   .ec == std::errc{} &&
                     maxFrames >= 0;
            } else if (argument == "--screenshot") {
                screenshotPath = value;
            } else if (argument == "--scene") {
                scenePath = value;
            } else {
                ok = false;
            }
            if (!ok) {
                std::fputs("Usage: nebula_editor [--frames N] [--screenshot path.ppm] "
                           "[--scene path.nebula] [--validation|--no-validation]\n",
                           stderr);
                return 1;
            }
            ++i;
        }

        {
            Window window{WindowConfig{"Nebula Editor", 1600, 900}};
            RendererConfig rendererConfig;
            rendererConfig.validationMessages = &validationMessages;
            rendererConfig.validation = resolveValidation(
                validationChoice, validationFromEnvironment(), rendererConfig.validation);
            validationEnabled = rendererConfig.validation;
            Renderer renderer{window, rendererConfig};
            EditorUi ui{window, renderer};
            EditorApp app{window, renderer, ui};
            const fs::path exeDir =
                argc > 0 ? fs::absolute(fs::path{argv[0]}).parent_path() : fs::path{};
            app.loadInitialScene(scenePath, exeDir);
            app.setScreenshot(screenshotPath, maxFrames);
            log::info("Nebula Editor: RMB look + WASD/QE in the viewport, click to select, "
                      "1/2/3 gizmo mode, F focus, P play/pause");

            Input input;
            using Clock = std::chrono::steady_clock;
            Clock::time_point previous = Clock::now();
            int frameIndex = 0;
            while (!window.shouldClose() && (maxFrames == 0 || frameIndex < maxFrames)) {
                input.beginFrame();
                window.pollEvents(input);
                const Clock::time_point now = Clock::now();
                const double frameSeconds =
                    std::chrono::duration<double>(now - previous).count();
                previous = now;
                if (window.minimized() && maxFrames == 0) {
                    window.waitForEvent();
                    previous = Clock::now(); // minimized time is not simulated
                    continue;
                }
                app.frame(input, frameSeconds, frameIndex);
                ++frameIndex;
            }
        } // editor, UI, renderer and window are destroyed here, in that order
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
