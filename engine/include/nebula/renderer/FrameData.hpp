#pragma once

#include <glm/vec4.hpp>

namespace nebula {

// Everything the renderer needs to draw one frame, with no Vulkan types.
// Meshes and the camera will be added here.
struct FrameData {
    glm::vec4 clearColor{0.01f, 0.01f, 0.02f, 1.0f}; // linear RGB
};

} // namespace nebula
