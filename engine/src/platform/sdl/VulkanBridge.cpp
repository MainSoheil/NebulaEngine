#include "platform/sdl/VulkanBridge.hpp"

#include "nebula/platform/Window.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h> // after vulkan_core.h, so SDL reuses the real handle types

#include <format>
#include <stdexcept>

namespace nebula::platform {

PFN_vkGetInstanceProcAddr vulkanGetInstanceProcAddr() {
    const auto address = SDL_Vulkan_GetVkGetInstanceProcAddr();
    if (!address) throw std::runtime_error(std::format("No Vulkan loader: {}", SDL_GetError()));
    return reinterpret_cast<PFN_vkGetInstanceProcAddr>(address);
}

std::vector<const char*> vulkanInstanceExtensions() {
    Uint32 count = 0;
    const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count);
    if (!names) {
        throw std::runtime_error(
            std::format("SDL_Vulkan_GetInstanceExtensions failed: {}", SDL_GetError()));
    }
    return {names, names + count};
}

VkSurfaceKHR createVulkanSurface(const Window& window, VkInstance instance) {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window.sdlHandle(), instance, nullptr, &surface)) {
        throw std::runtime_error(
            std::format("SDL_Vulkan_CreateSurface failed: {}", SDL_GetError()));
    }
    return surface;
}

} // namespace nebula::platform
