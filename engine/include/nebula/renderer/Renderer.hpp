#pragma once

#include "nebula/renderer/FrameData.hpp"

#include <atomic>
#include <cstdint>
#include <memory>

namespace nebula {

class Window;

struct RendererConfig {
#ifdef NDEBUG
    bool validation = false;
#else
    bool validation = true;
#endif
    bool vsync = true;
    // Optional. Counts validation errors, including ones reported during shutdown,
    // so it must outlive the renderer.
    std::atomic<std::uint32_t>* validationErrors = nullptr;
};

class Renderer {
public:
    Renderer(const Window& window, const RendererConfig& config);
    ~Renderer(); // waits for the GPU before releasing anything
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void drawFrame(const FrameData& frame);

private:
    struct Impl; // Vulkan lives entirely behind this pointer
    std::unique_ptr<Impl> impl_;
};

} // namespace nebula
