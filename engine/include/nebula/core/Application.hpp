#pragma once

#include "nebula/core/FixedTimestep.hpp"
#include "nebula/platform/Input.hpp"
#include "nebula/platform/Window.hpp"
#include "nebula/renderer/Renderer.hpp"

#include <cstdint>
#include <string>
#include <utility>

namespace nebula {

class Experiment;

struct ApplicationConfig {
    WindowConfig window;
    RendererConfig renderer;
    std::uint64_t maxFrames = 0; // 0 = run until closed; used for automated smoke runs
};

// Owns the subsystems and runs the main loop.
// Built-in keys: Space pause, N single step, Up/Down speed, R reset, Esc quit.
class Application {
public:
    explicit Application(const ApplicationConfig& config);

    void run(Experiment& experiment);

    // Runtime controls an experiment/editor can call (hold a pointer to the
    // Application). These are the same switches the built-in keys flip.
    void requestClose() { window_.requestClose(); }
    void setPaused(bool paused) { timestep_.setPaused(paused); }
    [[nodiscard]] bool paused() const { return timestep_.paused(); }
    void singleStep() { timestep_.requestSingleStep(); }
    void setTimeScale(double scale) { timestep_.setTimeScale(scale); }
    [[nodiscard]] RenderStats renderStats() const { return renderer_.stats(); }
    [[nodiscard]] Extent windowSize() const { return window_.windowSize(); }
    [[nodiscard]] Extent pixelSize() const { return window_.pixelSize(); }
    void setRelativeMouse(bool enabled) { window_.setRelativeMouse(enabled); }
    void requestScreenshot(std::string path) { renderer_.requestScreenshot(std::move(path)); }

private:
    void handleSimulationKeys(Experiment& experiment);

    std::uint64_t maxFrames_;
    std::string title_;
    // Order matters: the renderer (which owns the Vulkan surface) must be
    // destroyed before the window, and members are destroyed bottom to top.
    Window window_;
    Renderer renderer_;
    Input input_;
    FixedTimestep timestep_;
};

} // namespace nebula
