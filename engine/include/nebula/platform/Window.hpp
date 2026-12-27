#pragma once

#include <cstdint>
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
    void waitForEvent(); // sleep instead of spinning while minimized

    [[nodiscard]] bool shouldClose() const { return shouldClose_; }
    void requestClose() { shouldClose_ = true; }

    [[nodiscard]] bool minimized() const;
    [[nodiscard]] Extent pixelSize() const; // pixels, not DPI-scaled window units
    [[nodiscard]] Extent windowSize() const; // window units; mouse coords use these
    // Capture the mouse for fly-camera look (cursor hidden, deltas unbounded).
    void setRelativeMouse(bool enabled);

    void setTitle(const std::string& title);

    // For the SDL <-> Vulkan bridge only.
    [[nodiscard]] SDL_Window* sdlHandle() const { return window_; }

private:
    SDL_Window* window_ = nullptr;
    bool shouldClose_ = false;
};

} // namespace nebula
