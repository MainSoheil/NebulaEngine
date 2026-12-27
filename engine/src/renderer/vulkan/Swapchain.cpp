#include "renderer/vulkan/Swapchain.hpp"

#include "nebula/core/Log.hpp"
#include "renderer/vulkan/VulkanContext.hpp"

#include <algorithm>
#include <limits>

namespace nebula {
namespace {

vk::SurfaceFormatKHR chooseFormat(const std::vector<vk::SurfaceFormatKHR>& formats) {
    // sRGB format: shaders work in linear light and the GPU encodes on write.
    for (const auto& f : formats) {
        if (f.format == vk::Format::eB8G8R8A8Srgb &&
            f.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
            return f;
        }
    }
    return formats.front();
}

vk::PresentModeKHR choosePresentMode(const std::vector<vk::PresentModeKHR>& modes, bool vsync) {
    if (!vsync && std::ranges::find(modes, vk::PresentModeKHR::eMailbox) != modes.end()) {
        return vk::PresentModeKHR::eMailbox;
    }
    return vk::PresentModeKHR::eFifo; // vsync; the only mode guaranteed to exist
}

vk::CompositeAlphaFlagBitsKHR chooseCompositeAlpha(vk::CompositeAlphaFlagsKHR supported) {
    using Alpha = vk::CompositeAlphaFlagBitsKHR;
    for (auto alpha : {Alpha::eOpaque, Alpha::eInherit, Alpha::ePreMultiplied}) {
        if (supported & alpha) return alpha;
    }
    return Alpha::ePostMultiplied;
}

} // namespace

Swapchain::Swapchain(const VulkanContext& context, Extent windowPixels, bool vsync,
                     const Swapchain* previous) {
    const auto& gpu = context.physicalDevice();
    const auto surface = *context.surface();
    const auto caps = gpu.getSurfaceCapabilitiesKHR(surface);
    const auto format = chooseFormat(gpu.getSurfaceFormatsKHR(surface));
    format_ = format.format;
    // Transfer-source lets the renderer copy a frame out for screenshots.
    screenshotSupported_ =
        (caps.supportedUsageFlags & vk::ImageUsageFlagBits::eTransferSrc) ==
        vk::ImageUsageFlagBits::eTransferSrc;

    // Windows dictates the size; some platforms (marked by UINT32_MAX) let us choose.
    if (caps.currentExtent.width != std::numeric_limits<std::uint32_t>::max()) {
        extent_ = caps.currentExtent;
    } else {
        extent_ = vk::Extent2D{
            std::clamp(windowPixels.width, caps.minImageExtent.width, caps.maxImageExtent.width),
            std::clamp(windowPixels.height, caps.minImageExtent.height, caps.maxImageExtent.height)};
    }
    if (extent_.width == 0 || extent_.height == 0) return; // minimized: nothing to create

    // One more than the minimum, so we rarely wait for the driver to release an image.
    std::uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount != 0) imageCount = std::min(imageCount, caps.maxImageCount);

    const vk::SwapchainCreateInfoKHR info{
        .surface = surface,
        .minImageCount = imageCount,
        .imageFormat = format.format,
        .imageColorSpace = format.colorSpace,
        .imageExtent = extent_,
        .imageArrayLayers = 1,
        .imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                      (screenshotSupported_ ? vk::ImageUsageFlagBits::eTransferSrc
                                            : vk::ImageUsageFlags{}),
        .imageSharingMode = vk::SharingMode::eExclusive,
        .preTransform = caps.currentTransform,
        .compositeAlpha = chooseCompositeAlpha(caps.supportedCompositeAlpha),
        .presentMode = choosePresentMode(gpu.getSurfacePresentModesKHR(surface), vsync),
        .clipped = vk::True,
        .oldSwapchain = previous ? *previous->handle_ : vk::SwapchainKHR{},
    };
    const auto& device = context.device();
    handle_ = vk::raii::SwapchainKHR(device, info);
    images_ = handle_.getImages();

    for (const vk::Image image : images_) {
        views_.emplace_back(device, vk::ImageViewCreateInfo{
                                        .image = image,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = format.format,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1,
                                                             0, 1},
                                    });
        renderFinished_.emplace_back(device, vk::SemaphoreCreateInfo{});
    }
    log::info("Swapchain {}x{}, {} images", extent_.width, extent_.height, images_.size());
}

} // namespace nebula
