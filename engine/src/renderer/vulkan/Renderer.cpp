#include "renderer/vulkan/RendererImpl.hpp"

#include <utility>

// The implementation lives in RendererImpl.hpp so the editor's ImGui layer
// can share it (it records the scene pass into an offscreen target, then
// the UI pass into the swapchain, in one command buffer). This file is
// only the public Renderer's forwarding surface.
namespace nebula {

Renderer::Renderer(const Window& window, const RendererConfig& config)
    : impl_(std::make_unique<Impl>(window, config)) {}

Renderer::~Renderer() {
    try {
        impl_->context.device().waitIdle(); // nothing may be in use while being destroyed
    } catch (const vk::SystemError&) {
        // Device already lost: destructors must not throw, and there is nothing to wait for.
    }
}

void Renderer::drawFrame(const FrameData& frame) {
    impl_->draw(frame);
}

RenderStats Renderer::stats() const {
    return impl_->stats;
}

void Renderer::requestScreenshot(std::string path) {
    impl_->screenshotPath = std::move(path);
}

} // namespace nebula
