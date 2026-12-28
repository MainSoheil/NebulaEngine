#pragma once

#include "nebula/renderer/FrameData.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace nebula {

class Window;
class EditorUi; // editor layer; reaches Impl through friendship, below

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
    std::size_t meshBytes = 0;       // approximate GPU vertex+index memory
    // Measured with Vulkan timestamp queries around the recorded frame.
    // gpuTimeAvailable is false when the queue family cannot timestamp;
    // gpuFrameMs is then meaningless and must be shown as unavailable,
    // never as an estimate.
    bool gpuTimeAvailable = false;
    float gpuFrameMs = 0.0f;
    std::size_t loadedTextures = 0;  // GPU texture cache size (incl. fallbacks)
    std::size_t textureBytes = 0;    // approximate GPU texture memory (with mips)
    std::uint32_t viewportWidth = 0;
    std::uint32_t viewportHeight = 0;
    // Shadow pass (M5): draws/triangles rendered into shadow maps, and the
    // edge length of the largest shadow map used (0 = no shadow pass ran).
    std::uint32_t shadowDrawCalls = 0;
    std::uint32_t shadowTriangles = 0;
    std::uint32_t shadowMapSize = 0;
    // True when the frame was rendered into an HDR target and tone mapped
    // (PostSettings), false for a direct-to-swapchain LDR path.
    bool hdrEnabled = false;
    // Compute / particles / instancing (M9). computeSupported is the
    // queried device capability; when false, particle systems are
    // skipped (logged once) and everything else renders normally.
    // gpuComputeMs is measured with timestamp queries around the
    // compute dispatches, under the same honesty rules as gpuFrameMs.
    bool computeSupported = false;
    bool gpuComputeTimeAvailable = false;
    float gpuComputeMs = 0.0f;
    std::uint32_t particleSystems = 0;    // systems simulated this frame
    std::uint32_t particleCapacity = 0;   // total GPU particle slots
    std::uint32_t particleDrawCalls = 0;
    std::uint32_t nbodySystems = 0; // GPU N-body systems simulated
    std::uint32_t nbodyBodies = 0;  // total bodies across them
    std::uint32_t instancedDrawCalls = 0; // one per instanced item drawn
    std::uint32_t instancedInstances = 0; // instances across those draws
    // Streaming dynamic-buffer uploads (M9): bytes copied into the
    // per-frame ring buffer this frame (dynamic mesh vertices +
    // instance data) and the CPU time spent writing them. Before M9
    // the dynamic-mesh part was a synchronous submit-and-wait per mesh
    // per frame; dynamicUploadCpuMs measures whichever path ran, so
    // the improvement is a number, not a claim.
    std::uint64_t streamedBytes = 0;
    std::uint32_t dynamicUploads = 0;
    float dynamicUploadCpuMs = 0.0f;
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
    friend class EditorUi;
    struct Impl; // Vulkan lives entirely behind this pointer
    std::unique_ptr<Impl> impl_;
};

} // namespace nebula
