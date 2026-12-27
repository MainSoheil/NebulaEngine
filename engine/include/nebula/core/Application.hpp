#pragma once

#include "nebula/core/FixedTimestep.hpp"
#include "nebula/platform/Input.hpp"
#include "nebula/platform/Window.hpp"
#include "nebula/renderer/Renderer.hpp"

#include <cstdint>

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
