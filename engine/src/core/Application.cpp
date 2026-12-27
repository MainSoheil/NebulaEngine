#include "nebula/core/Application.hpp"

#include "nebula/core/Experiment.hpp"
#include "nebula/core/Log.hpp"

#include <chrono>
#include <format>

namespace nebula {

using Clock = std::chrono::steady_clock; // never jumps when the system time changes

Application::Application(const ApplicationConfig& config)
    : maxFrames_(config.maxFrames),
      title_(config.window.title),
      window_(config.window),
      renderer_(window_, config.renderer) {}

void Application::handleSimulationKeys(Experiment& experiment) {
    if (input_.wasPressed(Key::Escape)) window_.requestClose();
    if (input_.wasPressed(Key::Space)) timestep_.setPaused(!timestep_.paused());
    if (input_.wasPressed(Key::N)) timestep_.requestSingleStep();
    if (input_.wasPressed(Key::Up)) timestep_.setTimeScale(timestep_.timeScale() * 2.0);
    if (input_.wasPressed(Key::Down)) timestep_.setTimeScale(timestep_.timeScale() * 0.5);
    if (input_.wasPressed(Key::R)) {
        timestep_.reset();
        experiment.reset();
    }
}

void Application::run(Experiment& experiment) {
    log::info("Controls: Space pause | N step | Up/Down speed | R reset | Esc quit");

    auto previous = Clock::now();
    auto statsStart = previous;
    std::uint64_t frames = 0;
    int statsFrames = 0;

    while (!window_.shouldClose()) {
        input_.beginFrame();
        window_.pollEvents(input_);

        if (window_.minimized()) {
            window_.waitForEvent();
            previous = Clock::now(); // time spent minimized is not simulated
            continue;
        }

        const auto now = Clock::now();
        const auto frameTime = std::chrono::duration_cast<FixedTimestep::Duration>(now - previous);
        previous = now;
        const double frameSeconds = std::chrono::duration<double>(frameTime).count();

        // 1. input  2. fixed-rate simulation  3. per-frame update  4. draw
        handleSimulationKeys(experiment);

        const int steps = timestep_.advance(frameTime);
        for (int i = 0; i < steps; ++i) experiment.fixedUpdate(timestep_.stepSeconds());

        experiment.update(input_, frameSeconds);

        FrameData frame;
        experiment.render(frame, timestep_.alpha());
        renderer_.drawFrame(frame);

        ++statsFrames;
        const double statsSeconds = std::chrono::duration<double>(now - statsStart).count();
        if (statsSeconds >= 0.5) {
            window_.setTitle(std::format("{} | {:.0f} FPS | {:.2f} ms | {:g}x{}", title_,
                                         statsFrames / statsSeconds,
                                         1000.0 * statsSeconds / statsFrames,
                                         timestep_.timeScale(),
                                         timestep_.paused() ? " | PAUSED" : ""));
            statsStart = now;
            statsFrames = 0;
        }

        if (maxFrames_ != 0 && ++frames >= maxFrames_) break;
    }
}

} // namespace nebula
