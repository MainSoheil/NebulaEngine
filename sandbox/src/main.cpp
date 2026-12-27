#include "nebula/core/Application.hpp"
#include "nebula/core/Experiment.hpp"
#include "nebula/core/Log.hpp"

#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numbers>
#include <string_view>

namespace {

// Cycles the clear colour from a value advanced by the fixed-step simulation,
// so pause, single step and speed are all visible on screen.
class PulseExperiment final : public nebula::Experiment {
public:
    void fixedUpdate(double dt) override {
        previousPhase_ = phase_;
        phase_ += dt * 0.15; // cycles per simulated second
    }

    void render(nebula::FrameData& frame, double alpha) override {
        const double phase = std::lerp(previousPhase_, phase_, alpha);
        const auto channel = [phase](double offset) {
            const double wave = std::sin(2.0 * std::numbers::pi * (phase + offset));
            return static_cast<float>(0.08 + 0.07 * wave);
        };
        frame.clearColor = {channel(0.0), channel(0.33), channel(0.67), 1.0f};
    }

    void reset() override { previousPhase_ = phase_ = 0.0; }

private:
    double previousPhase_ = 0.0;
    double phase_ = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    // Declared outside the try block: validation errors during shutdown count too.
    std::atomic<std::uint32_t> validationErrors{0};
    try {
        nebula::ApplicationConfig config;
        config.renderer.validationErrors = &validationErrors;

        // --frames N : run N frames and exit (smoke test).
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument = argv[i];
            const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
            if (argument != "--frames" ||
                std::from_chars(value.data(), value.data() + value.size(), config.maxFrames).ec !=
                    std::errc{}) {
                std::fputs("Usage: nebula_sandbox [--frames N]\n", stderr);
                return 1;
            }
            ++i;
        }

        {
            nebula::Application application{config};
            PulseExperiment experiment;
            application.run(experiment);
        } // everything is destroyed here
    } catch (const std::exception& e) {
        nebula::log::error("Fatal: {}", e.what());
        return 1;
    }

    if (const auto count = validationErrors.load(); count != 0) {
        nebula::log::error("{} Vulkan validation error(s)", count);
        return 2;
    }
    nebula::log::info("Clean shutdown");
    return 0;
}
