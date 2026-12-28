#pragma once

#include "nebula/platform/Window.hpp"

#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <vector>

namespace nebula {

class VulkanContext;

// The queue of images shown in the window, plus everything that exists once per image.
// Immutable: on resize a new Swapchain is built and the old one destroyed.
class Swapchain {
public:
    // `previous` may be null; passing it lets the driver reuse its resources.
    Swapchain(const VulkanContext& context, Extent windowPixels, bool vsync,
              const Swapchain* previous);

    [[nodiscard]] const vk::raii::SwapchainKHR& handle() const { return handle_; }
    [[nodiscard]] vk::Extent2D extent() const { return extent_; }
    [[nodiscard]] vk::Format format() const { return format_; }
    [[nodiscard]] std::uint32_t imageCount() const {
        return static_cast<std::uint32_t>(images_.size());
    }
    [[nodiscard]] bool screenshotSupported() const { return screenshotSupported_; }
    [[nodiscard]] vk::Image image(std::uint32_t i) const { return images_[i]; }
    [[nodiscard]] vk::ImageView view(std::uint32_t i) const { return *views_[i]; }
    // Signalled when rendering to image i is done; presentation waits on it.
    [[nodiscard]] vk::Semaphore renderFinished(std::uint32_t i) const { return *renderFinished_[i]; }

private:
    vk::raii::SwapchainKHR handle_{nullptr};
    std::vector<vk::Image> images_; // owned by the swapchain, not by us
    std::vector<vk::raii::ImageView> views_;
    std::vector<vk::raii::Semaphore> renderFinished_;
    vk::Extent2D extent_;
    vk::Format format_ = vk::Format::eUndefined;
    bool screenshotSupported_ = false;
};

} // namespace nebula
