#include "nebula/core/FixedTimestep.hpp"

#include <algorithm>
#include <cassert>

namespace nebula {

FixedTimestep::FixedTimestep(Duration step, int maxStepsPerFrame)
    : step_(step), maxStepsPerFrame_(maxStepsPerFrame) {
    assert(step_ > Duration::zero());
    assert(maxStepsPerFrame_ > 0);
}

int FixedTimestep::advance(Duration frameTime) {
    if (paused_) {
        const int steps = pendingSteps_;
        pendingSteps_ = 0;
        return steps;
    }

    frameTime = std::max(frameTime, Duration::zero());
    accumulator_ += std::chrono::duration_cast<Duration>(
        std::chrono::duration<double, std::nano>(frameTime) * timeScale_);

    auto steps = accumulator_ / step_;
    if (steps > maxStepsPerFrame_) {
        // A stall (debugger, window drag) must not cause endless catch-up, where each
        // slow frame demands even more steps. Drop the backlog, keep the remainder.
        steps = maxStepsPerFrame_;
        accumulator_ = step_ * steps + accumulator_ % step_;
    }
    accumulator_ -= step_ * steps;
    return static_cast<int>(steps);
}

double FixedTimestep::alpha() const {
    // While paused, show the newest state so that single-stepping is visible at once.
    if (paused_) return 1.0;
    return static_cast<double>(accumulator_.count()) / static_cast<double>(step_.count());
}

double FixedTimestep::stepSeconds() const {
    return std::chrono::duration<double>(step_).count();
}

void FixedTimestep::requestSingleStep() {
    if (paused_) ++pendingSteps_;
}

void FixedTimestep::setTimeScale(double scale) {
    timeScale_ = std::clamp(scale, 0.125, 8.0);
}

void FixedTimestep::reset() {
    accumulator_ = Duration::zero();
    pendingSteps_ = 0;
}

} // namespace nebula
