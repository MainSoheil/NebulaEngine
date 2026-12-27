#pragma once

#include <chrono>

namespace nebula {

// Turns variable frame durations into a whole number of constant-size simulation steps.
// Pure logic: no window, no clock, no graphics, so it can be tested exactly.
class FixedTimestep {
public:
    using Duration = std::chrono::nanoseconds; // integers, so no floating point drift

    explicit FixedTimestep(Duration step = Duration{std::chrono::seconds{1}} / 120,
                           int maxStepsPerFrame = 16);

    // Feed the real time of the last frame; returns how many steps to simulate now.
    [[nodiscard]] int advance(Duration frameTime);

    // How far we are between the previous and the current simulation state, in [0, 1].
    [[nodiscard]] double alpha() const;

    [[nodiscard]] double stepSeconds() const;

    void setPaused(bool paused) { paused_ = paused; }
    [[nodiscard]] bool paused() const { return paused_; }

    // While paused, run exactly one step on the next advance().
    void requestSingleStep();

    void setTimeScale(double scale); // clamped to [0.125, 8]
    [[nodiscard]] double timeScale() const { return timeScale_; }

    void reset();

private:
    Duration step_;
    Duration accumulator_{0};
    int maxStepsPerFrame_;
    int pendingSteps_ = 0;
    double timeScale_ = 1.0;
    bool paused_ = false;
};

} // namespace nebula
