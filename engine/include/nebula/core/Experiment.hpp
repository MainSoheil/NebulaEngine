#pragma once

#include "nebula/platform/Input.hpp"
#include "nebula/renderer/FrameData.hpp"

namespace nebula {

// The seam between the engine and your code. A demo or simulation implements this;
// it never sees SDL or Vulkan.
class Experiment {
public:
    virtual ~Experiment() = default;

    // Simulation. Called zero or more times per frame, always with the same dt.
    virtual void fixedUpdate(double /*dt*/) {}

    // Once per rendered frame, for things tied to the display (camera, UI).
    virtual void update(const Input& /*input*/, double /*frameSeconds*/) {}

    // Describe what to draw. Blend previous/current simulation state with alpha.
    virtual void render(FrameData& frame, double alpha) = 0;

    virtual void reset() {}
};

} // namespace nebula
