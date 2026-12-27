#pragma once

#include <vulkan/vulkan_raii.hpp>

#include <atomic>
#include <cstdint>

namespace nebula {

class Window;

// The long-lived Vulkan objects: instance, debug messenger, surface, GPU, device, queue.
// They are created once and survive window resizes.
class VulkanContext {
public:
    VulkanContext(const Window& window, bool validation,
                  std::atomic<std::uint32_t>* validationErrors);

    [[nodiscard]] const vk::raii::PhysicalDevice& physicalDevice() const { return physicalDevice_; }
    [[nodiscard]] const vk::raii::Device& device() const { return device_; }
    [[nodiscard]] const vk::raii::Queue& queue() const { return queue_; }
    [[nodiscard]] std::uint32_t queueFamily() const { return queueFamily_; }
    [[nodiscard]] bool fillModeNonSolid() const { return fillModeNonSolid_; }
    // 0 when the GPU lacks sampler anisotropy; renderer clamps its request.
    [[nodiscard]] float maxAnisotropy() const { return maxAnisotropy_; }
    [[nodiscard]] const vk::raii::SurfaceKHR& surface() const { return surface_; }

private:
    void createInstance(bool validation, std::atomic<std::uint32_t>* validationErrors);
    void pickPhysicalDevice();
    void createDevice();

    // Declaration order is creation order; RAII destroys in reverse. Do not reorder.
    vk::raii::Context context_;
    vk::raii::Instance instance_{nullptr};
    vk::raii::DebugUtilsMessengerEXT messenger_{nullptr};
    vk::raii::SurfaceKHR surface_{nullptr};
    vk::raii::PhysicalDevice physicalDevice_{nullptr};
    vk::raii::Device device_{nullptr};
    vk::raii::Queue queue_{nullptr};
    std::uint32_t queueFamily_ = 0;
    bool fillModeNonSolid_ = false;
    float maxAnisotropy_ = 0.0f;
};

} // namespace nebula
