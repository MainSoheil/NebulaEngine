#include "nebula/core/FixedTimestep.hpp"

#include <chrono>
#include <cmath>
#include <iostream>

using nebula::FixedTimestep;
using namespace std::chrono_literals;

namespace {

int failures = 0;

#define CHECK(condition)                                                             \
    do {                                                                             \
        if (!(condition)) {                                                          \
            std::cerr << __FILE__ << ':' << __LINE__ << ": failed: " #condition "\n"; \
            ++failures;                                                              \
        }                                                                            \
    } while (false)

bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

void keepsLeftoverTime() {
    FixedTimestep t{10ms};
    CHECK(t.advance(25ms) == 2);
    CHECK(near(t.alpha(), 0.5));
    CHECK(t.advance(5ms) == 1); // 5 ms left over + 5 ms
    CHECK(near(t.alpha(), 0.0));
}

void sameStepsAtAnyFrameRate() {
    FixedTimestep fast{10ms};
    FixedTimestep slow{10ms};
    int fastSteps = 0;
    int slowSteps = 0;
    for (int i = 0; i < 100; ++i) fastSteps += fast.advance(2ms);
    for (int i = 0; i < 4; ++i) slowSteps += slow.advance(50ms);
    CHECK(fastSteps == 20);
    CHECK(slowSteps == 20);
}

void limitsCatchUp() {
    FixedTimestep t{10ms, 4};
    CHECK(t.advance(1s) == 4);
    CHECK(t.advance(10ms) == 1); // the backlog is gone
}

void pauseAndSingleStep() {
    FixedTimestep t{10ms};
    t.setPaused(true);
    CHECK(t.advance(100ms) == 0);
    t.requestSingleStep();
    CHECK(t.advance(100ms) == 1);
    CHECK(t.advance(100ms) == 0);
    CHECK(near(t.alpha(), 1.0));
    t.setPaused(false);
    CHECK(t.advance(10ms) == 1); // paused time did not pile up
}

void singleStepIgnoredWhileRunning() {
    FixedTimestep t{10ms};
    t.requestSingleStep();
    CHECK(t.advance(0ms) == 0);
}

void timeScale() {
    FixedTimestep t{10ms};
    t.setTimeScale(2.0);
    CHECK(t.advance(20ms) == 4);
    t.setTimeScale(1000.0);
    CHECK(near(t.timeScale(), 8.0));
}

void resetAndNegativeTime() {
    FixedTimestep t{10ms};
    CHECK(t.advance(5ms) == 0);
    t.reset();
    CHECK(near(t.alpha(), 0.0));
    CHECK(t.advance(-50ms) == 0);
    CHECK(near(t.alpha(), 0.0));
}

} // namespace

int main() {
    keepsLeftoverTime();
    sameStepsAtAnyFrameRate();
    limitsCatchUp();
    pauseAndSingleStep();
    singleStepIgnoredWhileRunning();
    timeScale();
    resetAndNegativeTime();
    std::cout << (failures == 0 ? "All FixedTimestep tests passed\n" : "Tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
