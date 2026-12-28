#pragma once

#include <cstdint>
#include <functional>
#include <utility>
#include <string>

struct SDL_Window; // forward declaration only: SDL headers stay in src/platform

namespace nebula {

class Input;

struct WindowConfig {
    std::string title = "Nebula Engine";
    int width = 1280;
    int height = 720;
};

struct Extent {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    bool operator==(const Extent&) const = default;
};

// Owns SDL's video subsystem and the one application window.
class Window {
public:
    explicit Window(const WindowConfig& config);
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    void pollEvents(Input& input);
    // Optional observer for every raw platform event (the editor's ImGui
    // SDL3 backend). The event pointer is an SDL_Event, passed as void* so
    // SDL headers stay out of this header; only platform/editor code that
    // already includes SDL may cast it back. Clear with an empty function
    // before the observer dies.
    void setEventCallback(std::function<void(const void* sdlEvent)> callback) {
        eventCallback_ = std::move(callback);
    }
    void waitForEvent(); // sleep instead of spinning while minimized

    [[nodiscard]] bool shouldClose() const { return shouldClose_; }
    void requestClose() { shouldClose_ = true; }

    [[nodiscard]] bool minimized() const;
    [[nodiscard]] Extent pixelSize() const; // pixels, not DPI-scaled window units
    [[nodiscard]] Extent windowSize() const; // window units; mouse coords use these
    // Pixels per window unit on the current display (1.0, 1.5, 2.0, ...).
    [[nodiscard]] float displayScale() const;
    // Capture the mouse for fly-camera look (cursor hidden, deltas unbounded).
    void setRelativeMouse(bool enabled);

    void setTitle(const std::string& title);

    // For the SDL <-> Vulkan bridge only.
    [[nodiscard]] SDL_Window* sdlHandle() const { return window_; }

private:
    SDL_Window* window_ = nullptr;
    bool shouldClose_ = false;
    std::function<void(const void*)> eventCallback_;
};

} // namespace nebula
