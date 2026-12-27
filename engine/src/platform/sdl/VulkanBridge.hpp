#pragma once

#include <vulkan/vulkan_core.h>

#include <vector>

namespace nebula {

class Window;

// The only place where SDL and Vulkan meet. Uses plain C handles so the
// platform layer does not depend on the renderer.
namespace platform {

// Entry point into the Vulkan loader that SDL opened for the window.
[[nodiscard]] PFN_vkGetInstanceProcAddr vulkanGetInstanceProcAddr();

// Instance extensions needed to present to this window system (e.g. VK_KHR_win32_surface).
[[nodiscard]] std::vector<const char*> vulkanInstanceExtensions();

// The caller owns the returned surface.
[[nodiscard]] VkSurfaceKHR createVulkanSurface(const Window& window, VkInstance instance);

} // namespace platform
} // namespace nebula
