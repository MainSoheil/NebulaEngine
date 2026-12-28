#pragma once

#include "nebula/platform/Window.hpp"

#include <cstdint>
#include <memory>

namespace nebula {

class Renderer;
struct FrameData;

// Dear ImGui integration for the visual editor (M4). This header is the
// whole contract: no ImGui, SDL or Vulkan types appear here. The editor
// application includes <imgui.h> itself to build panels between
// beginFrame() and render(); this layer owns the SDL3/Vulkan backends, the
// offscreen scene viewport target and its descriptor, and records the
// scene pass + ImGui pass into one command buffer per frame.
//
// Frame flow:
//   ui.beginFrame();            // backend NewFrame calls
//   ... build ImGui panels ...  // viewport panel reads viewportTextureId()
//   ui.render(sceneFrame);      // scene -> offscreen image, UI -> swapchain
//
// The viewport image is sized from the panel size reported last frame via
// setViewportExtent(), so a resize takes effect one frame later; the image
// shown during that frame is simply stretched by ImGui, never invalid.
class EditorUi {
public:
    // Throws std::runtime_error if the backends cannot initialise.
    EditorUi(Window& window, Renderer& renderer);
    ~EditorUi();
    EditorUi(const EditorUi&) = delete;
    EditorUi& operator=(const EditorUi&) = delete;

    void beginFrame();
    // Draw the scene into the offscreen viewport target, then the ImGui
    // draw data built since beginFrame() onto the swapchain, and present.
    // Safe when minimized (extent 0): the frame is skipped.
    void render(const FrameData& sceneFrame);
    // Save the next presented editor frame (UI included) as binary PPM.
    void requestScreenshot(std::string path);

    // ImTextureID for the viewport image, as an opaque integer so this
    // header needs no ImGui types. 0 until the first render() creates it.
    [[nodiscard]] std::uint64_t viewportTextureId() const;
    [[nodiscard]] Extent viewportExtent() const; // current offscreen size, pixels
    // Panel size in pixels (ImGui points * display scale). Applied on the
    // next render(); recreating the target waits for the GPU once, which
    // is a resize-time cost, never a per-frame one.
    void setViewportExtent(Extent extent);

    // Input capture: true when ImGui wants the mouse/keyboard, so the
    // editor must not pick objects or move the camera with that input.
    [[nodiscard]] bool wantCaptureMouse() const;
    [[nodiscard]] bool wantCaptureKeyboard() const;
    [[nodiscard]] float displayScale() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nebula
