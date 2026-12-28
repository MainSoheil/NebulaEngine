#include "renderer/vulkan/VulkanContext.hpp"

#include "nebula/core/Log.hpp"
#include "nebula/platform/Window.hpp"
#include "platform/sdl/VulkanBridge.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nebula {
namespace {

constexpr auto kValidationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR vk::Bool32 VKAPI_CALL onValidationMessage(
    vk::DebugUtilsMessageSeverityFlagBitsEXT severity, vk::DebugUtilsMessageTypeFlagsEXT,
    const vk::DebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    auto* counts = static_cast<ValidationMessageCounts*>(userData);
    if (severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eError) {
        log::error("Vulkan: {}", data->pMessage);
        if (counts) ++counts->errors;
    } else {
        // The messenger subscribes to warning+error only, so anything
        // that is not an error here is a warning.
        log::warn("Vulkan: {}", data->pMessage);
        if (counts) ++counts->warnings;
    }
    return vk::False; // never abort the call that triggered the message
}

// A single queue family that can both render and present. Every desktop GPU has one,
// and it spares us sharing swapchain images between families.
std::optional<std::uint32_t> findQueueFamily(const vk::raii::PhysicalDevice& gpu,
                                             vk::SurfaceKHR surface) {
    const auto families = gpu.getQueueFamilyProperties();
    for (std::uint32_t i = 0; i < families.size(); ++i) {
        if ((families[i].queueFlags & vk::QueueFlagBits::eGraphics) &&
            gpu.getSurfaceSupportKHR(i, surface)) {
            return i;
        }
    }
    return std::nullopt;
}

// Returns why a GPU cannot run Nebula, or nullptr if it can.
const char* rejectionReason(const vk::raii::PhysicalDevice& gpu, vk::SurfaceKHR surface) {
    if (gpu.getProperties().apiVersion < vk::ApiVersion13) return "no Vulkan 1.3";

    const auto extensions = gpu.enumerateDeviceExtensionProperties();
    const bool hasSwapchain = std::ranges::any_of(extensions, [](const auto& e) {
        return std::string_view{e.extensionName} == vk::KHRSwapchainExtensionName;
    });
    if (!hasSwapchain) return "no swapchain extension";

    const auto features = gpu.getFeatures2<vk::PhysicalDeviceFeatures2,
                                           vk::PhysicalDeviceVulkan13Features>();
    const auto& v13 = features.get<vk::PhysicalDeviceVulkan13Features>();
    if (!v13.dynamicRendering || !v13.synchronization2) return "missing 1.3 features";

    if (!findQueueFamily(gpu, surface)) return "cannot present to this window";
    if (gpu.getSurfaceFormatsKHR(surface).empty()) return "no surface formats";
    return nullptr;
}

int preference(vk::PhysicalDeviceType type) {
    switch (type) {
    case vk::PhysicalDeviceType::eDiscreteGpu: return 4;
    case vk::PhysicalDeviceType::eIntegratedGpu: return 3;
    case vk::PhysicalDeviceType::eVirtualGpu: return 2;
    default: return 1;
    }
}

std::string versionString(std::uint32_t v) {
    return std::format("{}.{}.{}", vk::apiVersionMajor(v), vk::apiVersionMinor(v),
                       vk::apiVersionPatch(v));
}

} // namespace

VulkanContext::VulkanContext(const Window& window, bool validation,
                             ValidationMessageCounts* validationMessages)
    : context_(platform::vulkanGetInstanceProcAddr()) {
    createInstance(validation, validationMessages);
    surface_ = vk::raii::SurfaceKHR(
        instance_, platform::createVulkanSurface(window, static_cast<VkInstance>(*instance_)));
    pickPhysicalDevice(); // needs the surface, to check presentation support
    createDevice();
}

void VulkanContext::createInstance(bool validation,
                                   ValidationMessageCounts* validationMessages) {
    const auto loaderVersion = context_.enumerateInstanceVersion();
    log::info("Vulkan loader {}", versionString(loaderVersion));
    if (loaderVersion < vk::ApiVersion13) {
        throw std::runtime_error("The Vulkan loader is older than 1.3: update the GPU driver");
    }

    const auto layers = context_.enumerateInstanceLayerProperties();
    const bool layerPresent = std::ranges::any_of(layers, [](const auto& l) {
        return std::string_view{l.layerName} == kValidationLayer;
    });
    if (validation && !layerPresent) {
        log::warn("Validation requested but {} is not installed", kValidationLayer);
        validation = false;
    }

    auto extensions = platform::vulkanInstanceExtensions();
    std::vector<const char*> enabledLayers;
    bool synchronizationChecksAvailable = false;
    if (validation) {
        enabledLayers.push_back(kValidationLayer);
        extensions.push_back(vk::EXTDebugUtilsExtensionName);

        // Offered by the layer itself, and not by every version of it: ask first.
        const auto layerExtensions =
            context_.enumerateInstanceExtensionProperties(std::string{kValidationLayer});
        synchronizationChecksAvailable = std::ranges::any_of(layerExtensions, [](const auto& e) {
            return std::string_view{e.extensionName} == vk::EXTLayerSettingsExtensionName;
        });
        if (synchronizationChecksAvailable) {
            extensions.push_back(vk::EXTLayerSettingsExtensionName);
        }
    }

    using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
    using Type = vk::DebugUtilsMessageTypeFlagBitsEXT;
    const vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{
        .messageSeverity = Severity::eWarning | Severity::eError,
        .messageType = Type::eGeneral | Type::eValidation | Type::ePerformance,
        .pfnUserCallback = &onValidationMessage,
        .pUserData = validationMessages,
    };

    // Also check for missing or wrong barriers, not only invalid API usage.
    const vk::Bool32 enable = vk::True;
    const vk::LayerSettingEXT synchronizationChecks{
        .pLayerName = kValidationLayer,
        .pSettingName = "validate_sync",
        .type = vk::LayerSettingTypeEXT::eBool32,
        .valueCount = 1,
        .pValues = &enable,
    };
    const vk::LayerSettingsCreateInfoEXT layerSettings{
        .pNext = &messengerInfo, // covers messages from instance creation/destruction
        .settingCount = 1,
        .pSettings = &synchronizationChecks,
    };

    const vk::ApplicationInfo application{
        .pApplicationName = "Nebula",
        .pEngineName = "Nebula",
        .apiVersion = vk::ApiVersion13,
    };
    instance_ = vk::raii::Instance(
        context_,
        vk::InstanceCreateInfo{
            .pNext = synchronizationChecksAvailable ? static_cast<const void*>(&layerSettings)
                     : validation                   ? static_cast<const void*>(&messengerInfo)
                                                    : nullptr,
            .pApplicationInfo = &application,
            .enabledLayerCount = static_cast<std::uint32_t>(enabledLayers.size()),
            .ppEnabledLayerNames = enabledLayers.data(),
            .enabledExtensionCount = static_cast<std::uint32_t>(extensions.size()),
            .ppEnabledExtensionNames = extensions.data(),
        });

    if (validation) {
        messenger_ = vk::raii::DebugUtilsMessengerEXT(instance_, messengerInfo);
        log::info("Validation layer enabled, synchronization checks {}",
                  synchronizationChecksAvailable ? "on" : "unavailable in this layer version");
    }
}

void VulkanContext::pickPhysicalDevice() {
    int best = 0;
    for (const auto& gpu : vk::raii::PhysicalDevices(instance_)) {
        const auto properties = gpu.getProperties();
        const std::string_view name{properties.deviceName};
        const char* reason = rejectionReason(gpu, *surface_);
        log::info("GPU '{}' (Vulkan {}): {}", name, versionString(properties.apiVersion),
                  reason ? reason : "suitable");
        if (!reason && preference(properties.deviceType) > best) {
            best = preference(properties.deviceType);
            physicalDevice_ = gpu;
        }
    }
    if (best == 0) throw std::runtime_error("No suitable GPU found (see the list above)");

    log::info("Using '{}'", std::string_view{physicalDevice_.getProperties().deviceName});
    queueFamily_ = *findQueueFamily(physicalDevice_, *surface_);
}

void VulkanContext::createDevice() {
    const float priority = 1.0f;
    const vk::DeviceQueueCreateInfo queueInfo{
        .queueFamilyIndex = queueFamily_,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    // dynamicRendering: no VkRenderPass/VkFramebuffer objects.
    // synchronization2: barriers that state stage and access together.
    // maintenance4: queried, not assumed -- particles.comp uses
    // LocalSizeId (specialization-constant workgroup size), which the
    // spec only allows with this feature enabled. A GPU without it
    // gets particles disabled by the renderer, not an invalid module.
    maintenance4_ =
        physicalDevice_.getFeatures2<vk::PhysicalDeviceFeatures2,
                                     vk::PhysicalDeviceVulkan13Features>()
            .get<vk::PhysicalDeviceVulkan13Features>()
            .maintenance4 == vk::True;
    const vk::PhysicalDeviceVulkan13Features features13{
        .synchronization2 = vk::True,
        .dynamicRendering = vk::True,
        .maintenance4 = maintenance4_ ? vk::True : vk::False,
    };
    // Wireframe polygon mode is optional hardware support: query, then enable
    // only if present. The renderer falls back gracefully without it.
    fillModeNonSolid_ = physicalDevice_.getFeatures().fillModeNonSolid == vk::True;
    const bool anisotropy = physicalDevice_.getFeatures().samplerAnisotropy == vk::True;
    maxAnisotropy_ = anisotropy ? physicalDevice_.getProperties().limits.maxSamplerAnisotropy
                                : 0.0f;
    vk::PhysicalDeviceFeatures features{};
    features.samplerAnisotropy = anisotropy ? vk::True : vk::False;
    features.fillModeNonSolid = fillModeNonSolid_ ? vk::True : vk::False;

    // Query timestamp support on the queue we will submit to: the renderer
    // measures GPU frame time with timestamp queries when this allows it.
    timestampValidBits_ =
        physicalDevice_.getQueueFamilyProperties()[queueFamily_].timestampValidBits;
    timestampPeriod_ = physicalDevice_.getProperties().limits.timestampPeriod;
    log::info("GPU timestamps: {} valid bits, {:.1f} ns/tick", timestampValidBits_,
              timestampPeriod_);

    // Compute capability for M9 GPU particles: the queue family's
    // compute bit plus the limits that size dispatches and storage
    // buffers. Queried, logged, and handed to the renderer, which
    // disables particles (only) if compute is unavailable.
    const auto queueFamily = physicalDevice_.getQueueFamilyProperties()[queueFamily_];
    const auto& limits = physicalDevice_.getProperties().limits;
    computeSupported_ = static_cast<bool>(queueFamily.queueFlags & vk::QueueFlagBits::eCompute);
    maxComputeWorkGroupInvocations_ = limits.maxComputeWorkGroupInvocations;
    maxComputeWorkGroupCountX_ = limits.maxComputeWorkGroupCount[0];
    maxStorageBufferRange_ = limits.maxStorageBufferRange;
    log::info("GPU compute: {} (max workgroup invocations {}, max workgroups X {}, "
              "max storage buffer {} MiB)",
              computeSupported_ ? "supported" : "NOT supported on the graphics queue",
              maxComputeWorkGroupInvocations_, maxComputeWorkGroupCountX_,
              maxStorageBufferRange_ / (1024 * 1024));
    log::info("GPU maintenance4: {}", maintenance4_ ? "supported" : "NOT supported");

    // Enable VK_KHR_dynamic_rendering when offered (see VulkanContext.hpp):
    // the feature itself is already on through the Vulkan 1.3 feature struct
    // above, the extension additionally exposes the KHR-suffixed entry
    // points the ImGui backend loads. Absence is logged, not fatal.
    const auto available = physicalDevice_.enumerateDeviceExtensionProperties();
    dynamicRenderingExtension_ = std::ranges::any_of(available, [](const auto& e) {
        return std::string_view{e.extensionName} == vk::KHRDynamicRenderingExtensionName;
    });
    std::vector<const char*> extensions{vk::KHRSwapchainExtensionName};
    if (dynamicRenderingExtension_) {
        extensions.push_back(vk::KHRDynamicRenderingExtensionName);
    } else {
        log::warn("VK_KHR_dynamic_rendering not offered by this GPU; the editor "
                  "will use the core Vulkan 1.3 entry points instead");
    }

    device_ = vk::raii::Device(
        physicalDevice_,
        vk::DeviceCreateInfo{
            .pNext = &features13,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queueInfo,
            .enabledExtensionCount = static_cast<std::uint32_t>(extensions.size()),
            .ppEnabledExtensionNames = extensions.data(),
            .pEnabledFeatures = &features,
        });
    queue_ = device_.getQueue(queueFamily_, 0);
}

} // namespace nebula
