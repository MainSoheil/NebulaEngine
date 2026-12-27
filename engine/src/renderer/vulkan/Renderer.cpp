#include "nebula/renderer/Renderer.hpp"

#include "nebula/platform/Window.hpp"
#include "renderer/vulkan/Swapchain.hpp"
#include "renderer/vulkan/VulkanContext.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace nebula {
namespace {

// The CPU may record one frame while the GPU is still drawing the previous one.
// More would add input latency.
constexpr std::size_t kFramesInFlight = 2;

// Resources the CPU must not touch until the GPU has finished that frame.
struct Frame {
    vk::raii::CommandPool pool{nullptr};
    vk::raii::CommandBuffer commands{nullptr};
    vk::raii::Semaphore imageAvailable{nullptr}; // GPU waits: image ready to draw into
    vk::raii::Fence finished{nullptr};           // CPU waits: GPU done with this frame
};

// Images have a "layout" (how their memory is arranged). A barrier changes it and
// orders the work before and after.
void transition(const vk::raii::CommandBuffer& commands, vk::Image image,
                vk::ImageLayout from, vk::ImageLayout to,
                vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess) {
    const vk::ImageMemoryBarrier2 barrier{
        .srcStageMask = srcStage,
        .srcAccessMask = srcAccess,
        .dstStageMask = dstStage,
        .dstAccessMask = dstAccess,
        .oldLayout = from,
        .newLayout = to,
        .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
        .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
        .image = image,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    };
    commands.pipelineBarrier2(
        vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
}

} // namespace

struct Renderer::Impl {
    Impl(const Window& targetWindow, const RendererConfig& config)
        : window(targetWindow),
          vsync(config.vsync),
          context(targetWindow, config.validation, config.validationErrors) {
        const auto& device = context.device();
        for (auto& frame : frames) {
            frame.pool = vk::raii::CommandPool(
                device, vk::CommandPoolCreateInfo{
                            .flags = vk::CommandPoolCreateFlagBits::eTransient,
                            .queueFamilyIndex = context.queueFamily()});
            auto buffers = vk::raii::CommandBuffers(
                device, vk::CommandBufferAllocateInfo{
                            .commandPool = *frame.pool,
                            .level = vk::CommandBufferLevel::ePrimary,
                            .commandBufferCount = 1});
            frame.commands = std::move(buffers.front());
            frame.imageAvailable = vk::raii::Semaphore(device, vk::SemaphoreCreateInfo{});
            // Starts signalled, or the very first wait would never return.
            frame.finished = vk::raii::Fence(
                device, vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled});
        }
    }

    // A wait for the whole GPU is fine on resize and shutdown, never per frame.
    void recreateSwapchain(Extent size) {
        context.device().waitIdle();
        auto next = std::make_unique<Swapchain>(context, size, vsync, swapchain.get());
        swapchain = next->extent().width != 0 && next->extent().height != 0 ? std::move(next)
                                                                             : nullptr;
        swapchainWindowSize = size;
        outOfDate = false;
    }

    void record(const vk::raii::CommandBuffer& commands, std::uint32_t imageIndex,
                const FrameData& data) const {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const vk::Image image = swapchain->image(imageIndex);

        commands.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

        // Old contents are discarded (eUndefined). The source stage matches the stage
        // that waits on imageAvailable, so the transition happens after the acquire.
        transition(commands, image, vk::ImageLayout::eUndefined,
                   vk::ImageLayout::eColorAttachmentOptimal,
                   Stage::eColorAttachmentOutput, Access::eNone,
                   Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);

        const auto& c = data.clearColor;
        const vk::RenderingAttachmentInfo color{
            .imageView = swapchain->view(imageIndex),
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{vk::ClearColorValue{
                std::array<float, 4>{c.r, c.g, c.b, c.a}}},
        };
        commands.beginRendering(vk::RenderingInfo{
            .renderArea = {{0, 0}, swapchain->extent()},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color,
        });
        // Draw calls go here (next milestone).
        commands.endRendering();

        transition(commands, image, vk::ImageLayout::eColorAttachmentOptimal,
                   vk::ImageLayout::ePresentSrcKHR,
                   Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite,
                   Stage::eColorAttachmentOutput, Access::eNone);

        commands.end();
    }

    void draw(const FrameData& data) {
        const Extent size = window.pixelSize();
        if (size.width == 0 || size.height == 0) return;
        if (!swapchain || outOfDate || size != swapchainWindowSize) recreateSwapchain(size);
        if (!swapchain) return;

        const auto& device = context.device();
        Frame& frame = frames[frameIndex];
        constexpr auto forever = std::numeric_limits<std::uint64_t>::max();

        // 1. Wait until the GPU has finished the last use of this frame's resources.
        if (device.waitForFences(*frame.finished, vk::True, forever) != vk::Result::eSuccess) {
            throw std::runtime_error("Waiting for the frame fence failed");
        }

        // 2. Ask which swapchain image to draw into.
        std::uint32_t imageIndex = 0;
        try {
            const auto acquired =
                swapchain->handle().acquireNextImage(forever, *frame.imageAvailable);
            if (acquired.result == vk::Result::eSuboptimalKHR) outOfDate = true; // still usable
            imageIndex = acquired.value;
        } catch (const vk::OutOfDateKHRError&) {
            outOfDate = true;
            return;
        }

        // Reset only once we know work will be submitted, or the next wait deadlocks.
        device.resetFences(*frame.finished);

        // 3. Record the commands.
        frame.pool.reset();
        record(frame.commands, imageIndex, data);

        // 4. Submit: wait for the image, run, then signal semaphore and fence.
        const vk::SemaphoreSubmitInfo wait{
            .semaphore = *frame.imageAvailable,
            .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput};
        const vk::CommandBufferSubmitInfo commands{.commandBuffer = *frame.commands};
        const vk::SemaphoreSubmitInfo signal{
            .semaphore = swapchain->renderFinished(imageIndex),
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
        context.queue().submit2(
            vk::SubmitInfo2{
                .waitSemaphoreInfoCount = 1,
                .pWaitSemaphoreInfos = &wait,
                .commandBufferInfoCount = 1,
                .pCommandBufferInfos = &commands,
                .signalSemaphoreInfoCount = 1,
                .pSignalSemaphoreInfos = &signal,
            },
            *frame.finished);

        // 5. Present once rendering has finished.
        const vk::Semaphore renderFinished = swapchain->renderFinished(imageIndex);
        const vk::SwapchainKHR chain = *swapchain->handle();
        try {
            const auto result = context.queue().presentKHR(vk::PresentInfoKHR{
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &renderFinished,
                .swapchainCount = 1,
                .pSwapchains = &chain,
                .pImageIndices = &imageIndex,
            });
            if (result == vk::Result::eSuboptimalKHR) outOfDate = true;
        } catch (const vk::OutOfDateKHRError&) {
            outOfDate = true;
        }

        frameIndex = (frameIndex + 1) % kFramesInFlight;
    }

    const Window& window;
    bool vsync;
    // Destroyed bottom to top: swapchain, frames, then the device in the context.
    VulkanContext context;
    std::array<Frame, kFramesInFlight> frames;
    std::unique_ptr<Swapchain> swapchain;
    Extent swapchainWindowSize;
    std::size_t frameIndex = 0;
    bool outOfDate = false;
};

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

} // namespace nebula
