#pragma once

#include "nebula/renderer/Validation.hpp"

#include <vulkan/vulkan_raii.hpp>

#include <cstdint>

namespace nebula {

class Window;

// The long-lived Vulkan objects: instance, debug messenger, surface, GPU, device, queue.
// They are created once and survive window resizes.
class VulkanContext {
public:
    VulkanContext(const Window& window, bool validation,
                  ValidationMessageCounts* validationMessages);

    [[nodiscard]] const vk::raii::Instance& instance() const { return instance_; }
    [[nodiscard]] const vk::raii::PhysicalDevice& physicalDevice() const { return physicalDevice_; }
    [[nodiscard]] const vk::raii::Device& device() const { return device_; }
    [[nodiscard]] const vk::raii::Queue& queue() const { return queue_; }
    [[nodiscard]] std::uint32_t queueFamily() const { return queueFamily_; }
    [[nodiscard]] bool fillModeNonSolid() const { return fillModeNonSolid_; }
    // 0 when the GPU lacks sampler anisotropy; renderer clamps its request.
    [[nodiscard]] float maxAnisotropy() const { return maxAnisotropy_; }
    [[nodiscard]] const vk::raii::SurfaceKHR& surface() const { return surface_; }
    // VK_KHR_dynamic_rendering enabled on the device when the GPU offers it.
    // Core Vulkan 1.3 already has dynamic rendering; the extension name is
    // what makes the vkCmdBeginRenderingKHR entry points exist, which the
    // Dear ImGui Vulkan backend loads. False is not fatal: the editor layer
    // falls back to the core entry points.
    [[nodiscard]] bool dynamicRenderingExtension() const { return dynamicRenderingExtension_; }
    // GPU timestamp support on the graphics queue. timestampValidBits == 0
    // means the queue cannot timestamp at all; otherwise only that many low
    // bits of a timestamp value are meaningful. timestampPeriod is
    // nanoseconds per tick.
    [[nodiscard]] std::uint32_t timestampValidBits() const { return timestampValidBits_; }
    [[nodiscard]] float timestampPeriod() const { return timestampPeriod_; }
    [[nodiscard]] bool timestampSupported() const {
        return timestampValidBits_ > 0 && timestampPeriod_ > 0.0f;
    }
    // Compute capability (M9), queried from the queue family and device
    // limits -- never assumed from the API version. A graphics queue
    // family is required by the Vulkan spec to support compute, but the
    // renderer checks anyway and disables GPU particles gracefully if
    // the bit is somehow absent. The limits size workgroup dispatches
    // and clamp particle capacity.
    [[nodiscard]] bool computeSupported() const { return computeSupported_; }
    // Vulkan 1.3 maintenance4 feature, queried and enabled when offered.
    // particles.comp sizes its workgroup with a specialization constant
    // (OpExecutionMode LocalSizeId), which is only legal with this
    // feature on -- the validation layer flagged it in M10. Without it
    // the renderer disables GPU particles instead of creating an
    // invalid shader module.
    [[nodiscard]] bool maintenance4Supported() const { return maintenance4_; }
    [[nodiscard]] std::uint32_t maxComputeWorkGroupInvocations() const {
        return maxComputeWorkGroupInvocations_;
    }
    [[nodiscard]] std::uint32_t maxComputeWorkGroupCountX() const {
        return maxComputeWorkGroupCountX_;
    }
    [[nodiscard]] std::uint64_t maxStorageBufferRange() const {
        return maxStorageBufferRange_;
    }

private:
    void createInstance(bool validation, ValidationMessageCounts* validationMessages);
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
    bool dynamicRenderingExtension_ = false;
    std::uint32_t timestampValidBits_ = 0;
    float timestampPeriod_ = 0.0f;
    bool computeSupported_ = false;
    bool maintenance4_ = false;
    std::uint32_t maxComputeWorkGroupInvocations_ = 0;
    std::uint32_t maxComputeWorkGroupCountX_ = 0;
    std::uint64_t maxStorageBufferRange_ = 0;
};

} // namespace nebula
