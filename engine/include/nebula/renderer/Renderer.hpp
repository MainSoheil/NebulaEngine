#pragma once

#include "nebula/renderer/FrameData.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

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

// What the last drawn frame actually cost. Measured, never estimated: GPU
// frame time is absent on purpose until timestamp queries land.
struct RenderStats {
    std::uint32_t drawCalls = 0;
    std::uint32_t triangles = 0;
    std::uint32_t vertices = 0;
    std::uint32_t culledItems = 0;   // skipped by frustum culling
    std::uint32_t activeLights = 0;
    std::size_t loadedMeshes = 0;    // GPU mesh cache size
    std::size_t loadedTextures = 0;  // GPU texture cache size (incl. fallbacks)
    std::size_t textureBytes = 0;    // approximate GPU texture memory (with mips)
    std::uint32_t viewportWidth = 0;
    std::uint32_t viewportHeight = 0;
};

class Renderer {
public:
    Renderer(const Window& window, const RendererConfig& config);
    ~Renderer(); // waits for the GPU before releasing anything
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void drawFrame(const FrameData& frame);
    [[nodiscard]] RenderStats stats() const;
    // Save the next drawn frame as a binary PPM image. A debugging tool:
    // it stalls the GPU once, so never call it per frame in a game loop.
    void requestScreenshot(std::string path);

private:
    struct Impl; // Vulkan lives entirely behind this pointer
    std::unique_ptr<Impl> impl_;
};

} // namespace nebula
