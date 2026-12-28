#pragma once

// Private renderer implementation, shared by Renderer.cpp and the editor's
// ImGui layer (engine/src/editor/ImGuiLayer.cpp). This header is src-only:
// it includes Vulkan, so nothing under engine/include may include it. The
// public Renderer class keeps Impl opaque; EditorUi reaches it through the
// friendship declared in Renderer.hpp.
//
// Everything is defined inline (free helpers marked inline, Impl methods
// in-class) as it was when Impl lived in
// Renderer.cpp): there is exactly one renderer, and splitting declarations
// from definitions would add a second file to keep in sync for no gain.
//
// Frame flow (M5), identical for the sandbox swapchain and the editor's
// offscreen viewport because both go through recordScene():
//   shadow pass (depth-only, first directional castShadow light)
//   -> HDR scene pass (analytic sky, then meshes; RGBA16F target per
//      frame slot, or an LDR target in the final format as fallback)
//   -> tone-map pass (fullscreen triangle into the swapchain/viewport
//      image; linear values, hardware sRGB-encodes on write)
//   -> caller: present / screenshot / ImGui.
// Descriptors: set 0 = per-frame (uniform + shadow map + HDR target),
// set 1 = per-material six maps. No MSAA yet: the clean shape is a
// multisampled HDR+depth pair resolving into the HDR target, deferred to
// keep this milestone's sync surface small.

#include "nebula/core/Log.hpp"
#include "nebula/platform/Window.hpp"
#include "nebula/renderer/FrameData.hpp"
#include "nebula/renderer/Frustum.hpp"
#include "nebula/renderer/RenderMath.hpp"
#include "nebula/renderer/Renderer.hpp"
#include "renderer/vulkan/Swapchain.hpp"
#include "renderer/vulkan/VulkanContext.hpp"

// SPIR-V compiled from assets/shaders by CMake and embedded as byte arrays,
// so the executable never depends on finding shader files at runtime.
#include "fullscreen.vert.spv.hpp"
#include "mesh.frag.spv.hpp"
#include "mesh.vert.spv.hpp"
#include "shadow.vert.spv.hpp"
#include "sky.frag.spv.hpp"
#include "tonemap.frag.spv.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nebula {
// Helpers shared by Renderer::Impl and the ImGui layer. A named namespace
// (not anonymous) because ImGuiLayer.cpp is a second translation unit.
namespace renderer_detail {

// The CPU may record one frame while the GPU is still drawing the previous one.
// More would add input latency.
constexpr std::size_t kFramesInFlight = 2;

// Must match the uniform block declared in every shader exactly (std140
// layout: every member here is 16-byte aligned, so C++ and GLSL agree).
// M5 added the shadow camera, sky colours + SH ambient, sun disc data and
// post settings; the sky/tonemap/shadow passes read the same block through
// the same descriptor set, so one uniform update feeds the whole frame.
struct FrameUniform {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 invViewProjection{1.0f};    // sky pass unprojects pixels with it
    glm::mat4 shadowViewProjection{1.0f}; // world -> shadow clip space
    glm::vec4 cameraPosition{0.0f};
    glm::vec4 ambient{0.0f}; // rgb = flat ambient colour
    glm::vec4 fog{0.0f};     // rgb = fog colour, w = density
    // x = light count, y = shadow-casting light index (-1 = none),
    // z = sky background enabled, w = tone mapping mode (ToneMapping).
    glm::ivec4 lightCount{0};
    std::array<glm::vec4, FrameData::kMaxLights * 4> lightData{};
    glm::vec4 skyZenith{0.0f};  // rgb = zenith colour, w = sky intensity
    glm::vec4 skyHorizon{0.0f}; // rgb = horizon colour, w = ambient intensity
    glm::vec4 skyGround{0.0f};  // rgb = ground colour
    // x = depth bias, y = normal bias (m), z = PCF radius (texels),
    // w = 1 / shadow map size (texel size in uv).
    glm::vec4 shadowParams{0.0f};
    glm::vec4 sunDirection{0.0f}; // xyz = direction TO the sun, w = has sun
    glm::vec4 sunColor{0.0f};     // rgb = sun colour, w = intensity
    // L0+L1 spherical harmonics of the sky radiance (rgb per coefficient),
    // projected on the CPU by renderMath::computeSkySh each frame.
    std::array<glm::vec4, 4> skySh{};
    glm::vec4 postParams{0.0f}; // x = exposure, y = HW sRGB-encodes output
};
static_assert(sizeof(FrameUniform) == 1008);

// Must match the push-constant block in the shaders. Exactly the guaranteed
// 128 bytes; anything more must move into a uniform buffer.
struct PushConstants {
    glm::mat4 model{1.0f};
    glm::vec4 albedo{1.0f};
    glm::vec4 emissive{0.0f};
    // roughness, metallic, flags, alphaCutoff. Flags is a bitfield packed
    // into a float (exact for small integers): bit0 = unlit, bit1 =
    // selected, bit2 = alpha-mask (discard below alphaCutoff). Packing the
    // booleans is what frees the fourth slot for the cutoff inside the
    // 128-byte limit; mesh.frag decodes the same bits.
    glm::vec4 params{0.0f};
    glm::vec4 uvParams{1.0f, 1.0f, 1.0f, 1.0f}; // uv scale, normal scale, AO strength
};
static_assert(sizeof(PushConstants) == 128);

// A GPU buffer plus the memory backing it. Vulkan separates the two: the
// buffer describes size/usage, the memory is the actual allocation.
struct GpuBuffer {
    vk::raii::Buffer buffer{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    vk::DeviceSize size = 0;
};

// An image plus its memory and a view of it: the trio every render target
// in this file needs (HDR scene target, shadow map).
struct GpuImage {
    vk::raii::Image image{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::ImageView view{nullptr};
};

inline std::uint32_t findMemoryType(const vk::raii::PhysicalDevice& gpu, std::uint32_t typeBits,
                             vk::MemoryPropertyFlags wanted) {
    const auto properties = gpu.getMemoryProperties();
    for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) &&
            (properties.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    throw std::runtime_error("No Vulkan memory type satisfies the request");
}

inline GpuBuffer createBuffer(const VulkanContext& context, vk::DeviceSize size,
                       vk::BufferUsageFlags usage, vk::MemoryPropertyFlags memoryFlags) {
    GpuBuffer result;
    result.size = size;
    result.buffer = vk::raii::Buffer(
        context.device(),
        vk::BufferCreateInfo{.size = size, .usage = usage, .sharingMode = vk::SharingMode::eExclusive});
    const auto requirements = result.buffer.getMemoryRequirements();
    result.memory = vk::raii::DeviceMemory(
        context.device(),
        vk::MemoryAllocateInfo{
            .allocationSize = requirements.size,
            .memoryTypeIndex = findMemoryType(context.physicalDevice(), requirements.memoryTypeBits,
                                              memoryFlags)});
    result.buffer.bindMemory(*result.memory, 0);
    return result;
}

// Images have a "layout" (how their memory is arranged). A barrier changes it and
// orders the work before and after.
inline void transition(const vk::raii::CommandBuffer& commands, vk::Image image,
                vk::ImageLayout from, vk::ImageLayout to,
                vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess,
                vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor,
                std::uint32_t mipLevels = 1) {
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
        .subresourceRange = {aspect, 0, mipLevels, 0, 1},
    };
    commands.pipelineBarrier2(
        vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
}

struct GpuMesh {
    MeshPtr source; // keeps CPU data alive; also detects edits via version
    std::uint64_t version = 0;
    GpuBuffer vertices;
    GpuBuffer indices;
    std::uint32_t vertexCount = 0;
    std::uint32_t indexCount = 0;
};

// A GPU texture: image + backing memory + view. The sampler is shared by
// all textures (one filtering/wrapping policy for now), so it lives on Impl.
struct GpuTexture {
    TexturePtr source; // keeps CPU pixels alive; version detects edits
    std::uint64_t version = 0;
    vk::raii::Image image{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::ImageView view{nullptr};
    std::size_t bytes = 0; // approximate, including the mip chain
};

// Resources the CPU must not touch until the GPU has finished that frame.
struct Frame {
    vk::raii::CommandPool pool{nullptr};
    vk::raii::CommandBuffer commands{nullptr};
    vk::raii::Semaphore imageAvailable{nullptr}; // GPU waits: image ready to draw into
    vk::raii::Fence finished{nullptr};           // CPU waits: GPU done with this frame
    GpuBuffer uniform;
    void* uniformMapped = nullptr;
    vk::raii::DescriptorSet descriptors{nullptr};
    // One depth image per frame slot: two frames in flight must never share
    // an attachment, or they would overwrite each other's depth.
    vk::raii::Image depthImage{nullptr};
    vk::raii::DeviceMemory depthMemory{nullptr};
    vk::raii::ImageView depthView{nullptr};
    // HDR scene target (M5), one per frame slot like the depth image: the
    // scene renders here in linear HDR, then the tone-map pass samples it
    // into the swapchain/viewport image. Recreated when the extent (or, in
    // the LDR fallback, the format) changes; the slot's fence has already
    // signalled by then, so no waitIdle is needed. hdrLayout tracks the
    // layout between frames (shader-read after tone mapping).
    GpuImage hdr;
    vk::Extent2D hdrExtent{0, 0};
    vk::Format hdrFormat = vk::Format::eUndefined;
    vk::ImageLayout hdrLayout = vk::ImageLayout::eUndefined;
    // Two timestamps (frame start/end) for GPU frame time. Null when the
    // queue family cannot timestamp. One pool per frame slot, so reading
    // results never races the frame still using the other slot.
    vk::raii::QueryPool timestamps{nullptr};
    bool timestampsWritten = false; // results exist to read back
};

} // namespace renderer_detail

// Src-only header with two includers; the using-directive keeps Impl's body
// readable instead of qualifying every helper with renderer_detail::.
using namespace renderer_detail;

struct Renderer::Impl {
    Impl(const Window& targetWindow, const RendererConfig& config)
        : window(targetWindow),
          vsync(config.vsync),
          context(targetWindow, config.validation, config.validationErrors) {
        depthFormat = chooseDepthFormat();
        chooseHdrFormat();
        chooseShadowFormat();
        createDescriptorLayout();
        createSampler();
        createPostSamplers();
        createFallbackTextures();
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
            if (context.timestampSupported()) {
                frame.timestamps = vk::raii::QueryPool(
                    device, vk::QueryPoolCreateInfo{.queryType = vk::QueryType::eTimestamp,
                                                    .queryCount = 2});
            }
            frame.uniform = createBuffer(context, sizeof(FrameUniform),
                                         vk::BufferUsageFlagBits::eUniformBuffer,
                                         vk::MemoryPropertyFlagBits::eHostVisible |
                                             vk::MemoryPropertyFlagBits::eHostCoherent);
            frame.uniformMapped = frame.uniform.memory.mapMemory(0, sizeof(FrameUniform));
            auto sets = vk::raii::DescriptorSets(
                device, vk::DescriptorSetAllocateInfo{
                            .descriptorPool = *descriptorPool,
                            .descriptorSetCount = 1,
                            .pSetLayouts = &*descriptorLayout});
            frame.descriptors = std::move(sets.front());
            const vk::DescriptorBufferInfo bufferInfo{.buffer = *frame.uniform.buffer,
                                                      .offset = 0,
                                                      .range = sizeof(FrameUniform)};
            device.updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                       .dstBinding = 0,
                                       .descriptorCount = 1,
                                       .descriptorType = vk::DescriptorType::eUniformBuffer,
                                       .pBufferInfo = &bufferInfo},
                nullptr);
        }
        // The shadow map exists from the start (default size) so descriptor
        // binding 1 is always valid, even in frames where no light casts a
        // shadow and the shader never samples it. It is recreated (with a
        // waitIdle, resize-style) only when a light asks for another size.
        if (shadowFormat != vk::Format::eUndefined) {
            createShadowMap(2048);
        } else {
            bindShadowDescriptor(fallbackWhiteView());
        }
        createPipelines(vk::Format::eB8G8R8A8Srgb); // rebuilt if the real format differs
        log::info("Renderer: HDR {} (scene format {}), shadows {} (depth format {})",
                  hdrEnabled ? "on" : "off (LDR fallback)",
                  static_cast<int>(sceneFormat),
                  shadowFormat != vk::Format::eUndefined ? "on" : "off",
                  static_cast<int>(shadowFormat));
    }

    // HDR scene target format (M5). RGBA16F needs colour-attachment,
    // sampled and blending support in optimal tiling (blending because the
    // transparent pipeline blends into it). Without it the scene renders
    // into a target in the swapchain format instead: tone mapping still
    // runs, but on values already clipped to [0, 1] -- hdrEnabled=false in
    // the stats says so honestly. Linear filtering is preferred for the
    // tone-map sample but not required (nearest is exact at 1:1 anyway).
    void chooseHdrFormat() {
        const auto features = context.physicalDevice()
                                  .getFormatProperties(vk::Format::eR16G16B16A16Sfloat)
                                  .optimalTilingFeatures;
        const auto needed = vk::FormatFeatureFlagBits::eColorAttachment |
                            vk::FormatFeatureFlagBits::eSampledImage |
                            vk::FormatFeatureFlagBits::eColorAttachmentBlend;
        hdrEnabled = (features & needed) == needed;
        hdrLinearFilter = (features & vk::FormatFeatureFlagBits::eSampledImageFilterLinear) !=
                          vk::FormatFeatureFlags{};
        if (!hdrEnabled) {
            log::warn("Renderer: RGBA16F render target unsupported; falling back "
                      "to an LDR scene target in the swapchain format");
        }
    }

    // Shadow map format: a depth format that can also be sampled. D32 is
    // the norm on desktop; D24S8/D16 cover older hardware. No candidate at
    // all disables shadows (the descriptor then binds a white fallback so
    // the shader's sampler stays valid; it is never sampled).
    void chooseShadowFormat() {
        for (const vk::Format candidate :
             {vk::Format::eD32Sfloat, vk::Format::eD24UnormS8Uint, vk::Format::eD16Unorm}) {
            const auto features =
                context.physicalDevice().getFormatProperties(candidate).optimalTilingFeatures;
            const auto needed = vk::FormatFeatureFlagBits::eDepthStencilAttachment |
                                vk::FormatFeatureFlagBits::eSampledImage;
            if ((features & needed) == needed) {
                shadowFormat = candidate;
                shadowLinearFilter =
                    (features & vk::FormatFeatureFlagBits::eSampledImageFilterLinear) !=
                    vk::FormatFeatureFlags{};
                return;
            }
        }
        shadowFormat = vk::Format::eUndefined;
        log::warn("Renderer: no sampleable depth format; directional shadows disabled");
    }

    // Create an image + memory + view in one go (render targets only;
    // textures have their own upload path).
    GpuImage makeImage(vk::Format format, vk::Extent2D extent, vk::ImageUsageFlags usage,
                       vk::ImageAspectFlags aspect) {
        GpuImage result;
        result.image = vk::raii::Image(
            context.device(),
            vk::ImageCreateInfo{.imageType = vk::ImageType::e2D,
                                .format = format,
                                .extent = {extent.width, extent.height, 1},
                                .mipLevels = 1,
                                .arrayLayers = 1,
                                .samples = vk::SampleCountFlagBits::e1,
                                .tiling = vk::ImageTiling::eOptimal,
                                .usage = usage,
                                .sharingMode = vk::SharingMode::eExclusive});
        const auto requirements = result.image.getMemoryRequirements();
        result.memory = vk::raii::DeviceMemory(
            context.device(),
            vk::MemoryAllocateInfo{
                .allocationSize = requirements.size,
                .memoryTypeIndex = findMemoryType(context.physicalDevice(),
                                                  requirements.memoryTypeBits,
                                                  vk::MemoryPropertyFlagBits::eDeviceLocal)});
        result.image.bindMemory(*result.memory, 0);
        result.view = vk::raii::ImageView(
            context.device(),
            vk::ImageViewCreateInfo{.image = *result.image,
                                    .viewType = vk::ImageViewType::e2D,
                                    .format = format,
                                    .subresourceRange = {aspect, 0, 1, 0, 1}});
        return result;
    }

    vk::Format chooseDepthFormat() const {
        for (const vk::Format candidate :
             {vk::Format::eD32Sfloat, vk::Format::eD24UnormS8Uint, vk::Format::eD16Unorm}) {
            const auto properties = context.physicalDevice().getFormatProperties(candidate);
            if (properties.optimalTilingFeatures &
                vk::FormatFeatureFlagBits::eDepthStencilAttachment) {
                return candidate;
            }
        }
        throw std::runtime_error("GPU supports no depth attachment format");
    }

    // Two descriptor sets: set 0 is per-frame (one per frame in flight),
    // set 1 is per-material (six texture maps, cached by the combination
    // of texture ids). Splitting them means changing material never
    // rebinds frame data and vice versa. Set 0 carries everything the
    // M5 passes share: binding 0 = frame uniform, binding 1 = shadow map
    // (mesh fragment), binding 2 = HDR scene target (tone-map fragment).
    // Every pass binds set 0; a binding a shader does not declare simply
    // goes unread.
    void createDescriptorLayout() {
        const std::array frameBindings{
            vk::DescriptorSetLayoutBinding{
                .binding = 0,
                .descriptorType = vk::DescriptorType::eUniformBuffer,
                .descriptorCount = 1,
                .stageFlags =
                    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
            },
            vk::DescriptorSetLayoutBinding{
                .binding = 1,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment,
            },
            vk::DescriptorSetLayoutBinding{
                .binding = 2,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment,
            },
        };
        descriptorLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{
                .bindingCount = static_cast<std::uint32_t>(frameBindings.size()),
                .pBindings = frameBindings.data()});
        const std::array framePoolSizes{
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer,
                                   .descriptorCount = kFramesInFlight},
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eCombinedImageSampler,
                                   .descriptorCount = kFramesInFlight * 2},
        };
        descriptorPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .maxSets = kFramesInFlight,
                .poolSizeCount = static_cast<std::uint32_t>(framePoolSizes.size()),
                .pPoolSizes = framePoolSizes.data()});

        std::array<vk::DescriptorSetLayoutBinding, 6> materialBindings{};
        for (std::uint32_t i = 0; i < materialBindings.size(); ++i) {
            materialBindings[i] = {.binding = i,
                                   .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                                   .descriptorCount = 1,
                                   .stageFlags = vk::ShaderStageFlagBits::eFragment};
        }
        materialLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{
                .bindingCount = static_cast<std::uint32_t>(materialBindings.size()),
                .pBindings = materialBindings.data()});
        // Material sets are allocated on demand and freed individually when
        // evicted, hence eFreeDescriptorSet. 512 distinct material/texture
        // combinations is far beyond Nebula's current scale; hitting the cap
        // logs an error and falls back to the default material set.
        constexpr std::uint32_t kMaxMaterialSets = 512;
        const vk::DescriptorPoolSize materialPoolSize{
            .type = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = kMaxMaterialSets * 6};
        materialPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                         .maxSets = kMaxMaterialSets,
                                         .poolSizeCount = 1,
                                         .pPoolSizes = &materialPoolSize});

        const std::array setLayouts{*descriptorLayout, *materialLayout};
        const vk::PushConstantRange pushRange{
            .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
            .offset = 0,
            .size = sizeof(PushConstants)};
        pipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{.setLayoutCount = 2,
                                         .pSetLayouts = setLayouts.data(),
                                         .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &pushRange});
    }

    void createSampler() {
        // One shared sampler: trilinear filtering, Repeat wrapping (tiling
        // textures), anisotropy when the GPU offers it. Per-texture sampler
        // settings can join when a real asset needs clamp-to-edge.
        const float anisotropy = std::min(8.0f, context.maxAnisotropy());
        sampler = vk::raii::Sampler(
            context.device(),
            vk::SamplerCreateInfo{
                .magFilter = vk::Filter::eLinear,
                .minFilter = vk::Filter::eLinear,
                .mipmapMode = vk::SamplerMipmapMode::eLinear,
                .addressModeU = vk::SamplerAddressMode::eRepeat,
                .addressModeV = vk::SamplerAddressMode::eRepeat,
                .addressModeW = vk::SamplerAddressMode::eRepeat,
                .anisotropyEnable = anisotropy > 1.0f ? vk::True : vk::False,
                .maxAnisotropy = anisotropy,
                .maxLod = vk::LodClampNone,
            });
        log::info("Renderer: texture sampler anisotropy {:.0f}x", std::max(anisotropy, 1.0f));
    }

    // Samplers for the M5 passes. Shadow: clamp-to-border with a white
    // (depth 1.0) border, so fragments outside the shadow camera are lit;
    // linear filtering smooths the manual PCF taps where the depth format
    // supports it. HDR: clamp-to-edge like the editor viewport, since the
    // tone-map pass samples exactly this image.
    void createPostSamplers() {
        const vk::Filter shadowFilter =
            shadowLinearFilter ? vk::Filter::eLinear : vk::Filter::eNearest;
        shadowSampler = vk::raii::Sampler(
            context.device(),
            vk::SamplerCreateInfo{
                .magFilter = shadowFilter,
                .minFilter = shadowFilter,
                .mipmapMode = vk::SamplerMipmapMode::eNearest,
                .addressModeU = vk::SamplerAddressMode::eClampToBorder,
                .addressModeV = vk::SamplerAddressMode::eClampToBorder,
                .addressModeW = vk::SamplerAddressMode::eClampToBorder,
                .maxLod = 0.0f,
                .borderColor = vk::BorderColor::eFloatOpaqueWhite,
            });
        const vk::Filter hdrFilter = hdrLinearFilter ? vk::Filter::eLinear : vk::Filter::eNearest;
        hdrSampler = vk::raii::Sampler(
            context.device(),
            vk::SamplerCreateInfo{
                .magFilter = hdrFilter,
                .minFilter = hdrFilter,
                .mipmapMode = vk::SamplerMipmapMode::eNearest,
                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                .maxLod = 0.0f,
            });
    }

    // Neutral 1x1 textures bound wherever a material has no map, so the
    // shader always samples all six bindings with no branches.
    void createFallbackTextures() {
        fallbackWhite = makeSolidTexture("fallback-white", {1.0f, 1.0f, 1.0f, 1.0f},
                                         TextureColorSpace::Srgb);
        fallbackWhiteLinear = makeSolidTexture("fallback-white-linear", {1.0f, 1.0f, 1.0f, 1.0f},
                                               TextureColorSpace::Linear);
        fallbackNormal = makeSolidTexture("fallback-flat-normal",
                                          {0.5f, 0.5f, 1.0f, 1.0f}, TextureColorSpace::Linear);
        fallbackBlack = makeSolidTexture("fallback-black", {0.0f, 0.0f, 0.0f, 1.0f},
                                         TextureColorSpace::Srgb);
        for (const TexturePtr& fallback :
             {fallbackWhite, fallbackWhiteLinear, fallbackNormal, fallbackBlack})
            (void)gpuTexture(fallback);
    }

    vk::raii::ShaderModule shaderModule(const std::uint32_t* code, std::size_t bytes) const {
        return vk::raii::ShaderModule(
            context.device(),
            vk::ShaderModuleCreateInfo{.codeSize = bytes, .pCode = code});
    }

    vk::raii::Pipeline makePipeline(vk::Format colorFormat, vk::PrimitiveTopology topology,
                                            vk::PolygonMode polygonMode, bool blend,
                                            bool depthWrite, vk::CullModeFlags cull) {
        const auto vertexModule = shaderModule(kMeshVertSpv, sizeof(kMeshVertSpv));
        const auto fragmentModule = shaderModule(kMeshFragSpv, sizeof(kMeshFragSpv));
        const std::array stages{
            vk::PipelineShaderStageCreateInfo{.stage = vk::ShaderStageFlagBits::eVertex,
                                              .module = *vertexModule,
                                              .pName = "main"},
            vk::PipelineShaderStageCreateInfo{.stage = vk::ShaderStageFlagBits::eFragment,
                                              .module = *fragmentModule,
                                              .pName = "main"}};
        const vk::VertexInputBindingDescription binding{
            .binding = 0, .stride = sizeof(Vertex), .inputRate = vk::VertexInputRate::eVertex};
        const std::array attributes{
            vk::VertexInputAttributeDescription{.location = 0,
                                                .binding = 0,
                                                .format = vk::Format::eR32G32B32Sfloat,
                                                .offset = offsetof(Vertex, position)},
            vk::VertexInputAttributeDescription{.location = 1,
                                                .binding = 0,
                                                .format = vk::Format::eR32G32B32Sfloat,
                                                .offset = offsetof(Vertex, normal)},
            vk::VertexInputAttributeDescription{.location = 2,
                                                .binding = 0,
                                                .format = vk::Format::eR32G32B32A32Sfloat,
                                                .offset = offsetof(Vertex, color)},
            vk::VertexInputAttributeDescription{.location = 3,
                                                .binding = 0,
                                                .format = vk::Format::eR32G32Sfloat,
                                                .offset = offsetof(Vertex, uv)}};
        const vk::PipelineVertexInputStateCreateInfo vertexInput{
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size()),
            .pVertexAttributeDescriptions = attributes.data()};
        const vk::PipelineInputAssemblyStateCreateInfo assembly{.topology = topology};
        const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1,
                                                                .scissorCount = 1};
        const vk::PipelineRasterizationStateCreateInfo rasterizer{
            .polygonMode = polygonMode,
            .cullMode = cull,
            // The negative viewport height flips Y once (see record()); with
            // that flip, counter-clockwise winding is the front face.
            .frontFace = vk::FrontFace::eCounterClockwise,
            .lineWidth = 1.0f};
        const vk::PipelineMultisampleStateCreateInfo multisample{};
        const vk::PipelineDepthStencilStateCreateInfo depth{
            .depthTestEnable = vk::True,
            .depthWriteEnable = depthWrite ? vk::True : vk::False,
            .depthCompareOp = vk::CompareOp::eLess};
        const vk::PipelineColorBlendAttachmentState blendAttachment{
            .blendEnable = blend ? vk::True : vk::False,
            .srcColorBlendFactor = vk::BlendFactor::eSrcAlpha,
            .dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha,
            .colorBlendOp = vk::BlendOp::eAdd,
            .srcAlphaBlendFactor = vk::BlendFactor::eOne,
            .dstAlphaBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha,
            .alphaBlendOp = vk::BlendOp::eAdd,
            .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA};
        const vk::PipelineColorBlendStateCreateInfo blending{
            .attachmentCount = 1, .pAttachments = &blendAttachment};
        const std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        const vk::PipelineDynamicStateCreateInfo dynamic{
            .dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size()),
            .pDynamicStates = dynamicStates.data()};
        // Dynamic rendering: formats are stated here instead of in a render pass.
        const vk::PipelineRenderingCreateInfo rendering{.colorAttachmentCount = 1,
                                                        .pColorAttachmentFormats = &colorFormat,
                                                        .depthAttachmentFormat = depthFormat};
        return vk::raii::Pipeline(
            context.device(), nullptr,
            vk::GraphicsPipelineCreateInfo{
                .pNext = &rendering,
                .stageCount = static_cast<std::uint32_t>(stages.size()),
                .pStages = stages.data(),
                .pVertexInputState = &vertexInput,
                .pInputAssemblyState = &assembly,
                .pViewportState = &viewportState,
                .pRasterizationState = &rasterizer,
                .pMultisampleState = &multisample,
                .pDepthStencilState = &depth,
                .pColorBlendState = &blending,
                .pDynamicState = &dynamic,
                .layout = *pipelineLayout});
    }

    // Fullscreen-triangle pipeline (sky, tone mapping): no vertex input,
    // no culling, no blending, depth test/write off. depthFormat is the
    // depth attachment format of the rendering instance it draws in
    // (eUndefined when there is none, as in the tone-map pass); dynamic
    // rendering requires the pipeline to declare it even when unused.
    vk::raii::Pipeline makeFullscreenPipeline(const std::uint32_t* fragmentCode,
                                              std::size_t fragmentBytes,
                                              vk::Format colorFormat,
                                              vk::Format depthAttachmentFormat) {
        const auto vertexModule = shaderModule(kFullscreenVertSpv, sizeof(kFullscreenVertSpv));
        const auto fragmentModule = shaderModule(fragmentCode, fragmentBytes);
        const std::array stages{
            vk::PipelineShaderStageCreateInfo{.stage = vk::ShaderStageFlagBits::eVertex,
                                              .module = *vertexModule,
                                              .pName = "main"},
            vk::PipelineShaderStageCreateInfo{.stage = vk::ShaderStageFlagBits::eFragment,
                                              .module = *fragmentModule,
                                              .pName = "main"}};
        const vk::PipelineVertexInputStateCreateInfo vertexInput{};
        const vk::PipelineInputAssemblyStateCreateInfo assembly{
            .topology = vk::PrimitiveTopology::eTriangleList};
        const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1,
                                                                .scissorCount = 1};
        const vk::PipelineRasterizationStateCreateInfo rasterizer{
            .polygonMode = vk::PolygonMode::eFill,
            .cullMode = vk::CullModeFlagBits::eNone,
            .frontFace = vk::FrontFace::eCounterClockwise,
            .lineWidth = 1.0f};
        const vk::PipelineMultisampleStateCreateInfo multisample{};
        const vk::PipelineDepthStencilStateCreateInfo depth{
            .depthTestEnable = vk::False,
            .depthWriteEnable = vk::False,
            .depthCompareOp = vk::CompareOp::eLess};
        const vk::PipelineColorBlendAttachmentState blendAttachment{
            .blendEnable = vk::False,
            .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA};
        const vk::PipelineColorBlendStateCreateInfo blending{
            .attachmentCount = 1, .pAttachments = &blendAttachment};
        const std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        const vk::PipelineDynamicStateCreateInfo dynamic{
            .dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size()),
            .pDynamicStates = dynamicStates.data()};
        const vk::PipelineRenderingCreateInfo rendering{
            .colorAttachmentCount = 1,
            .pColorAttachmentFormats = &colorFormat,
            .depthAttachmentFormat = depthAttachmentFormat};
        return vk::raii::Pipeline(
            context.device(), nullptr,
            vk::GraphicsPipelineCreateInfo{
                .pNext = &rendering,
                .stageCount = static_cast<std::uint32_t>(stages.size()),
                .pStages = stages.data(),
                .pVertexInputState = &vertexInput,
                .pInputAssemblyState = &assembly,
                .pViewportState = &viewportState,
                .pRasterizationState = &rasterizer,
                .pMultisampleState = &multisample,
                .pDepthStencilState = &depth,
                .pColorBlendState = &blending,
                .pDynamicState = &dynamic,
                .layout = *pipelineLayout});
    }

    // Depth-only shadow pipeline: vertex shader only, no colour
    // attachments, back-face culling with the same negative-viewport
    // winding convention as the mesh pass. Hardware depth bias stays off;
    // bias lives in the sampling shader (depth + normal bias), where the
    // light angle is known. Blend casters are excluded by the draw list
    // and Mask casters render solid (see castsShadow), which is why no
    // fragment shader is needed here yet.
    vk::raii::Pipeline makeShadowPipeline() {
        const auto vertexModule = shaderModule(kShadowVertSpv, sizeof(kShadowVertSpv));
        const vk::PipelineShaderStageCreateInfo stage{
            .stage = vk::ShaderStageFlagBits::eVertex, .module = *vertexModule, .pName = "main"};
        const vk::VertexInputBindingDescription binding{
            .binding = 0, .stride = sizeof(Vertex), .inputRate = vk::VertexInputRate::eVertex};
        const vk::VertexInputAttributeDescription attribute{
            .location = 0,
            .binding = 0,
            .format = vk::Format::eR32G32B32Sfloat,
            .offset = offsetof(Vertex, position)};
        const vk::PipelineVertexInputStateCreateInfo vertexInput{
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = 1,
            .pVertexAttributeDescriptions = &attribute};
        const vk::PipelineInputAssemblyStateCreateInfo assembly{
            .topology = vk::PrimitiveTopology::eTriangleList};
        const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1,
                                                                .scissorCount = 1};
        const vk::PipelineRasterizationStateCreateInfo rasterizer{
            .polygonMode = vk::PolygonMode::eFill,
            .cullMode = vk::CullModeFlagBits::eBack,
            .frontFace = vk::FrontFace::eCounterClockwise,
            .lineWidth = 1.0f};
        const vk::PipelineMultisampleStateCreateInfo multisample{};
        const vk::PipelineDepthStencilStateCreateInfo depth{
            .depthTestEnable = vk::True,
            .depthWriteEnable = vk::True,
            .depthCompareOp = vk::CompareOp::eLess};
        const vk::PipelineColorBlendStateCreateInfo blending{.attachmentCount = 0};
        const std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        const vk::PipelineDynamicStateCreateInfo dynamic{
            .dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size()),
            .pDynamicStates = dynamicStates.data()};
        const vk::PipelineRenderingCreateInfo rendering{.colorAttachmentCount = 0,
                                                        .depthAttachmentFormat = shadowFormat};
        return vk::raii::Pipeline(
            context.device(), nullptr,
            vk::GraphicsPipelineCreateInfo{
                .pNext = &rendering,
                .stageCount = 1,
                .pStages = &stage,
                .pVertexInputState = &vertexInput,
                .pInputAssemblyState = &assembly,
                .pViewportState = &viewportState,
                .pRasterizationState = &rasterizer,
                .pMultisampleState = &multisample,
                .pDepthStencilState = &depth,
                .pColorBlendState = &blending,
                .pDynamicState = &dynamic,
                .layout = *pipelineLayout});
    }

    // colorFormat is the FINAL target format (swapchain / editor viewport,
    // normally sRGB). Mesh + sky pipelines render into the HDR scene
    // target, so they take sceneFormat; the tone-map pipeline writes the
    // final image, so it takes colorFormat. MSAA is deliberately not used
    // yet (see the M5 notes): a multisampled HDR + depth pair with a
    // resolve into the HDR target is the clean shape, but it doubles the
    // per-frame targets and pipeline variants for a milestone that already
    // adds three passes.
    void createPipelines(vk::Format colorFormat) {
        pipelineFormat = colorFormat;
        sceneFormat = hdrEnabled ? vk::Format::eR16G16B16A16Sfloat : colorFormat;
        opaquePipeline = makePipeline(sceneFormat, vk::PrimitiveTopology::eTriangleList,
                                      vk::PolygonMode::eFill, false, true,
                                      vk::CullModeFlagBits::eBack);
        // Double-sided opaque/mask materials (glTF doubleSided: foliage,
        // cloth, thin shells): identical to opaque except back faces are
        // rasterised instead of culled; mesh.frag flips their normals.
        // Blend materials need no variant -- the transparent pipeline
        // already culls nothing.
        opaqueDoubleSidedPipeline = makePipeline(
            sceneFormat, vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eFill, false,
            true, vk::CullModeFlagBits::eNone);
        transparentPipeline = makePipeline(sceneFormat, vk::PrimitiveTopology::eTriangleList,
                                           vk::PolygonMode::eFill, true, false,
                                           vk::CullModeFlagBits::eNone);
        if (context.fillModeNonSolid()) {
            wireframePipeline = makePipeline(sceneFormat, vk::PrimitiveTopology::eTriangleList,
                                             vk::PolygonMode::eLine, false, true,
                                             vk::CullModeFlagBits::eNone);
        } else {
            log::warn("GPU does not support wireframe polygon mode; wireframe view disabled");
            wireframePipeline = nullptr;
        }
        linePipeline = makePipeline(sceneFormat, vk::PrimitiveTopology::eLineList,
                                    vk::PolygonMode::eFill, true, false,
                                    vk::CullModeFlagBits::eNone);
        skyPipeline = makeFullscreenPipeline(kSkyFragSpv, sizeof(kSkyFragSpv), sceneFormat,
                                             depthFormat);
        tonemapPipeline = makeFullscreenPipeline(kTonemapFragSpv, sizeof(kTonemapFragSpv),
                                                 colorFormat, vk::Format::eUndefined);
        shadowPipeline = shadowFormat != vk::Format::eUndefined
                             ? makeShadowPipeline()
                             : vk::raii::Pipeline{nullptr};
    }

    // Run a one-off command buffer to completion. Only for uploads and setup,
    // never in the per-frame path.
    void runOnce(const std::function<void(const vk::raii::CommandBuffer&)>& record) {
        const auto& device = context.device();
        vk::raii::CommandPool pool(
            device, vk::CommandPoolCreateInfo{.flags = vk::CommandPoolCreateFlagBits::eTransient,
                                              .queueFamilyIndex = context.queueFamily()});
        auto buffers = vk::raii::CommandBuffers(
            device, vk::CommandBufferAllocateInfo{.commandPool = *pool,
                                                  .level = vk::CommandBufferLevel::ePrimary,
                                                  .commandBufferCount = 1});
        vk::raii::CommandBuffer& commands = buffers.front();
        commands.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        record(commands);
        commands.end();
        vk::raii::Fence fence(device, vk::FenceCreateInfo{});
        context.queue().submit(
            vk::SubmitInfo{.commandBufferCount = 1, .pCommandBuffers = &*commands}, *fence);
        if (device.waitForFences(*fence, vk::True, std::numeric_limits<std::uint64_t>::max()) !=
            vk::Result::eSuccess) {
            throw std::runtime_error("Waiting for a one-off GPU command failed");
        }
    }

    GpuBuffer upload(const void* data, vk::DeviceSize bytes, vk::BufferUsageFlags usage) {
        // Stage through host-visible memory into fast device-local memory.
        GpuBuffer staging = createBuffer(context, bytes, vk::BufferUsageFlagBits::eTransferSrc,
                                         vk::MemoryPropertyFlagBits::eHostVisible |
                                             vk::MemoryPropertyFlagBits::eHostCoherent);
        void* mapped = staging.memory.mapMemory(0, bytes);
        std::memcpy(mapped, data, static_cast<std::size_t>(bytes));
        staging.memory.unmapMemory();
        GpuBuffer result = createBuffer(context, bytes, usage | vk::BufferUsageFlagBits::eTransferDst,
                                        vk::MemoryPropertyFlagBits::eDeviceLocal);
        runOnce([&](const vk::raii::CommandBuffer& commands) {
            commands.copyBuffer(*staging.buffer, *result.buffer,
                                vk::BufferCopy{.size = bytes});
        });
        return result;
    }

    const GpuMesh& gpuMesh(const MeshPtr& mesh) {
        const auto it = meshCache.find(mesh->id());
        if (it != meshCache.end() && it->second.version == mesh->version()) return it->second;
        if (it != meshCache.end()) {
            // Dynamic meshes (M8 cloth/soft bodies) bump their version
            // every simulated frame, so replacing buffers must not stall
            // the pipeline: retire the old buffers instead of waitIdle.
            // They were last read by an earlier frame; prepareUploads()
            // runs after the current slot's fence signalled, and the
            // retired entry is destroyed one prepareUploads() later --
            // by then the other slot's fence has also been waited on, so
            // no in-flight frame can still reference them.
            retiredMeshes.push_back({std::move(it->second), 1});
            meshCache.erase(it);
        }
        GpuMesh gpu;
        gpu.source = mesh;
        gpu.version = mesh->version();
        gpu.vertexCount = static_cast<std::uint32_t>(mesh->vertices.size());
        gpu.indexCount = static_cast<std::uint32_t>(mesh->indices.size());
        gpu.vertices = upload(mesh->vertices.data(), mesh->vertices.size() * sizeof(Vertex),
                              vk::BufferUsageFlagBits::eVertexBuffer);
        if (!mesh->indices.empty()) {
            gpu.indices = upload(mesh->indices.data(),
                                 mesh->indices.size() * sizeof(std::uint32_t),
                                 vk::BufferUsageFlagBits::eIndexBuffer);
        }
        log::debug("Renderer: uploaded mesh '{}' ({} vertices, {} indices)", mesh->name,
                   gpu.vertexCount, gpu.indexCount);
        return meshCache.emplace(mesh->id(), std::move(gpu)).first->second;
    }


    // Upload a texture: staging buffer -> device-local image -> mip chain ->
    // shader-read layout. Runs synchronously (runOnce) like mesh uploads;
    // called before recording, never during it.
    const GpuTexture& gpuTexture(const TexturePtr& texture) {
        const auto it = textureCache.find(texture->id());
        if (it != textureCache.end() && it->second.version == texture->version())
            return it->second;
        if (it != textureCache.end()) {
            context.device().waitIdle(); // previous frames may still sample it
            textureCache.erase(it);
            materialSets.clear(); // sets may reference the destroyed view
        }
        texture->validate();
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        // Colour maps decode sRGB->linear in hardware; data maps must not.
        const vk::Format format = texture->colorSpace == TextureColorSpace::Srgb
                                      ? vk::Format::eR8G8B8A8Srgb
                                      : vk::Format::eR8G8B8A8Unorm;
        std::uint32_t mipLevels = 1;
        const auto formatProperties = context.physicalDevice().getFormatProperties(format);
        const bool canBlit = (formatProperties.optimalTilingFeatures &
                              vk::FormatFeatureFlagBits::eSampledImageFilterLinear) !=
                             vk::FormatFeatureFlags{};
        if (canBlit) {
            std::uint32_t extent = std::max(texture->width, texture->height);
            while (extent > 1) {
                extent /= 2;
                ++mipLevels;
            }
        }

        GpuTexture gpu;
        gpu.source = texture;
        gpu.version = texture->version();
        gpu.bytes = texture->byteSize() * 4 / 3; // mip chain adds ~1/3
        gpu.image = vk::raii::Image(
            context.device(),
            vk::ImageCreateInfo{.imageType = vk::ImageType::e2D,
                                .format = format,
                                .extent = {texture->width, texture->height, 1},
                                .mipLevels = mipLevels,
                                .arrayLayers = 1,
                                .samples = vk::SampleCountFlagBits::e1,
                                .tiling = vk::ImageTiling::eOptimal,
                                .usage = vk::ImageUsageFlagBits::eTransferDst |
                                         vk::ImageUsageFlagBits::eTransferSrc |
                                         vk::ImageUsageFlagBits::eSampled,
                                .sharingMode = vk::SharingMode::eExclusive});
        const auto requirements = gpu.image.getMemoryRequirements();
        gpu.memory = vk::raii::DeviceMemory(
            context.device(),
            vk::MemoryAllocateInfo{
                .allocationSize = requirements.size,
                .memoryTypeIndex = findMemoryType(context.physicalDevice(),
                                                  requirements.memoryTypeBits,
                                                  vk::MemoryPropertyFlagBits::eDeviceLocal)});
        gpu.image.bindMemory(*gpu.memory, 0);

        GpuBuffer staging = createBuffer(
            context, static_cast<vk::DeviceSize>(texture->byteSize()),
            vk::BufferUsageFlagBits::eTransferSrc,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        void* mapped = staging.memory.mapMemory(0, texture->byteSize());
        std::memcpy(mapped, texture->pixels.data(), texture->byteSize());
        staging.memory.unmapMemory();

        runOnce([&](const vk::raii::CommandBuffer& commands) {
            transition(commands, *gpu.image, vk::ImageLayout::eUndefined,
                       vk::ImageLayout::eTransferDstOptimal, Stage::eTopOfPipe, Access::eNone,
                       Stage::eTransfer, Access::eTransferWrite,
                       vk::ImageAspectFlagBits::eColor, mipLevels);
            commands.copyBufferToImage(
                *staging.buffer, *gpu.image, vk::ImageLayout::eTransferDstOptimal,
                vk::BufferImageCopy{
                    .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                    .imageExtent = {texture->width, texture->height, 1}});
        });
        // Mip generation needs per-level barriers, so it is its own
        // submission (generateMipmaps) for clarity.
        if (mipLevels > 1) generateMipmaps(gpu, texture, mipLevels);
        else {
            runOnce([&](const vk::raii::CommandBuffer& commands) {
                transition(commands, *gpu.image, vk::ImageLayout::eTransferDstOptimal,
                           vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eTransfer,
                           Access::eTransferWrite, Stage::eFragmentShader,
                           Access::eShaderSampledRead);
            });
        }

        gpu.view = vk::raii::ImageView(
            context.device(),
            vk::ImageViewCreateInfo{.image = *gpu.image,
                                    .viewType = vk::ImageViewType::e2D,
                                    .format = format,
                                    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0,
                                                         mipLevels, 0, 1}});
        log::debug("Renderer: uploaded texture '{}' ({}x{}, {} mips, {})", texture->name,
                   texture->width, texture->height, mipLevels,
                   texture->colorSpace == TextureColorSpace::Srgb ? "sRGB" : "linear");
        return textureCache.emplace(texture->id(), std::move(gpu)).first->second;
    }

    void generateMipmaps(GpuTexture& gpu, const TexturePtr& texture, std::uint32_t mipLevels) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        // Base level is in TransferDst with the uploaded pixels; every other
        // level is still Undefined. Walk down the chain: level i-1 becomes
        // the blit source, then shader-read; the last level goes straight
        // from blit destination to shader-read.
        runOnce([&](const vk::raii::CommandBuffer& commands) {
            std::int32_t width = static_cast<std::int32_t>(texture->width);
            std::int32_t height = static_cast<std::int32_t>(texture->height);
            for (std::uint32_t level = 1; level < mipLevels; ++level) {
                const std::int32_t nextWidth = std::max(width / 2, 1);
                const std::int32_t nextHeight = std::max(height / 2, 1);
                transitionLevel(commands, *gpu.image, level - 1,
                                vk::ImageLayout::eTransferDstOptimal,
                                vk::ImageLayout::eTransferSrcOptimal, Stage::eTransfer,
                                Access::eTransferWrite, Stage::eTransfer,
                                Access::eTransferRead);
                const vk::ImageBlit blit{
                    .srcSubresource = {vk::ImageAspectFlagBits::eColor, level - 1, 0, 1},
                    .srcOffsets = std::array{vk::Offset3D{0, 0, 0}, vk::Offset3D{width, height, 1}},
                    .dstSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, 1},
                    .dstOffsets = std::array{vk::Offset3D{0, 0, 0},
                                                     vk::Offset3D{nextWidth, nextHeight, 1}}};
                commands.blitImage(*gpu.image, vk::ImageLayout::eTransferSrcOptimal, *gpu.image,
                                   vk::ImageLayout::eTransferDstOptimal, blit,
                                   vk::Filter::eLinear);
                transitionLevel(commands, *gpu.image, level - 1,
                                vk::ImageLayout::eTransferSrcOptimal,
                                vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eTransfer,
                                Access::eTransferRead, Stage::eFragmentShader,
                                Access::eShaderSampledRead);
                width = nextWidth;
                height = nextHeight;
            }
            transitionLevel(commands, *gpu.image, mipLevels - 1,
                            vk::ImageLayout::eTransferDstOptimal,
                            vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eTransfer,
                            Access::eTransferWrite, Stage::eFragmentShader,
                            Access::eShaderSampledRead);
        });
    }

    static void transitionLevel(const vk::raii::CommandBuffer& commands, vk::Image image,
                                std::uint32_t level, vk::ImageLayout from, vk::ImageLayout to,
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
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, level, 1, 0, 1},
        };
        commands.pipelineBarrier2(
            vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
    }

    // Descriptor set for a material's six maps, cached by texture identity.
    // Null maps resolve to the neutral fallbacks.
    vk::DescriptorSet materialSet(const Material& material) {
        const std::array<const TexturePtr*, 6> maps{
            material.baseColorMap ? &material.baseColorMap : &fallbackWhite,
            material.normalMap ? &material.normalMap : &fallbackNormal,
            material.roughnessMap ? &material.roughnessMap : &fallbackWhiteLinear,
            material.metallicMap ? &material.metallicMap : &fallbackWhiteLinear,
            material.aoMap ? &material.aoMap : &fallbackWhiteLinear,
            material.emissiveMap ? &material.emissiveMap : &fallbackBlack,
        };
        std::string key;
        for (const TexturePtr* map : maps)
            key += std::format("{}:{};", (*map)->id(), (*map)->version());
        if (const auto it = materialSets.find(key); it != materialSets.end())
            return *it->second;
        try {
            auto sets = vk::raii::DescriptorSets(
                context.device(),
                vk::DescriptorSetAllocateInfo{.descriptorPool = *materialPool,
                                              .descriptorSetCount = 1,
                                              .pSetLayouts = &*materialLayout});
            vk::raii::DescriptorSet set = std::move(sets.front());
            std::array<vk::DescriptorImageInfo, 6> images{};
            std::array<vk::WriteDescriptorSet, 6> writes{};
            for (std::uint32_t i = 0; i < 6; ++i) {
                images[i] = {.sampler = *sampler,
                             .imageView = *gpuTexture(*maps[i]).view,
                             .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
                writes[i] = {.dstSet = *set,
                             .dstBinding = i,
                             .descriptorCount = 1,
                             .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                             .pImageInfo = &images[i]};
            }
            context.device().updateDescriptorSets(writes, nullptr);
            const vk::DescriptorSet handle = *set;
            materialSets.emplace(std::move(key), std::move(set));
            return handle;
        } catch (const vk::OutOfPoolMemoryError&) {
            log::error("Renderer: material descriptor pool exhausted; using fallback material");
            return materialSet(Material{});
        }
    }

    // --- Shadow map + HDR target (M5) --------------------------------------
    // One shadow map shared by both frames in flight: submissions on the
    // single queue execute in order, and the layout barriers in
    // recordShadowPass order each frame's shadow write after the previous
    // frame's sampling, so sharing cannot race. (Per-frame copies would
    // only double the memory.) Recreating it is a resize-style event: the
    // caller waitIdles first, then descriptors for both frame slots are
    // rewritten here.
    vk::ImageView fallbackWhiteView() { return *gpuTexture(fallbackWhite).view; }

    void bindShadowDescriptor(vk::ImageView view) {
        for (auto& frame : frames) {
            const vk::DescriptorImageInfo imageInfo{
                .sampler = *shadowSampler,
                .imageView = view,
                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
            context.device().updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                       .dstBinding = 1,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eCombinedImageSampler,
                                       .pImageInfo = &imageInfo},
                nullptr);
        }
    }

    void createShadowMap(std::uint32_t size) {
        shadowMap = GpuImage{}; // destroys the old image/view (caller synced)
        shadowMap = makeImage(shadowFormat, {size, size},
                              vk::ImageUsageFlagBits::eDepthStencilAttachment |
                                  vk::ImageUsageFlagBits::eSampled,
                              vk::ImageAspectFlagBits::eDepth);
        shadowMapSizeCurrent = size;
        shadowLayout = vk::ImageLayout::eUndefined; // transitioned on first use
        bindShadowDescriptor(*shadowMap.view);
        log::info("Renderer: shadow map {}x{} (format {})", size, size,
                  static_cast<int>(shadowFormat));
    }

    // Make this frame slot's HDR target match the extent being rendered.
    // Called from recordScene, after the slot's fence signalled, so
    // destroying the old image cannot race the GPU; the other slot has its
    // own target. Also (re)writes descriptor binding 2 for this slot.
    void ensureHdrTarget(Frame& frame, vk::Extent2D extent) {
        if (*frame.hdr.image && frame.hdrExtent == extent && frame.hdrFormat == sceneFormat)
            return;
        frame.hdr = GpuImage{};
        frame.hdr = makeImage(sceneFormat, extent,
                              vk::ImageUsageFlagBits::eColorAttachment |
                                  vk::ImageUsageFlagBits::eSampled,
                              vk::ImageAspectFlagBits::eColor);
        frame.hdrExtent = extent;
        frame.hdrFormat = sceneFormat;
        frame.hdrLayout = vk::ImageLayout::eUndefined;
        const vk::DescriptorImageInfo imageInfo{
            .sampler = *hdrSampler,
            .imageView = *frame.hdr.view,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
        context.device().updateDescriptorSets(
            vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                   .dstBinding = 2,
                                   .descriptorCount = 1,
                                   .descriptorType =
                                       vk::DescriptorType::eCombinedImageSampler,
                                   .pImageInfo = &imageInfo},
            nullptr);
        log::debug("Renderer: HDR target {}x{} (format {})", extent.width, extent.height,
                   static_cast<int>(sceneFormat));
    }

    void createDepthImages(vk::Extent2D extent) {
        for (auto& frame : frames) {
            frame.depthView = nullptr;
            frame.depthImage = nullptr;
            frame.depthMemory = nullptr;
            if (extent.width == 0 || extent.height == 0) continue;
            frame.depthImage = vk::raii::Image(
                context.device(),
                vk::ImageCreateInfo{.imageType = vk::ImageType::e2D,
                                    .format = depthFormat,
                                    .extent = {extent.width, extent.height, 1},
                                    .mipLevels = 1,
                                    .arrayLayers = 1,
                                    .samples = vk::SampleCountFlagBits::e1,
                                    .tiling = vk::ImageTiling::eOptimal,
                                    .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment,
                                    .sharingMode = vk::SharingMode::eExclusive});
            const auto requirements = frame.depthImage.getMemoryRequirements();
            frame.depthMemory = vk::raii::DeviceMemory(
                context.device(),
                vk::MemoryAllocateInfo{
                    .allocationSize = requirements.size,
                    .memoryTypeIndex = findMemoryType(context.physicalDevice(),
                                                      requirements.memoryTypeBits,
                                                      vk::MemoryPropertyFlagBits::eDeviceLocal)});
            frame.depthImage.bindMemory(*frame.depthMemory, 0);
            frame.depthView = vk::raii::ImageView(
                context.device(),
                vk::ImageViewCreateInfo{.image = *frame.depthImage,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = depthFormat,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eDepth,
                                                             0, 1, 0, 1}});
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
        if (swapchain) {
            if (swapchain->format() != pipelineFormat) createPipelines(swapchain->format());
            createDepthImages(swapchain->extent());
            // The offscreen viewport image must keep the swapchain format:
            // the tone-map pipeline writes into both. If a recreated
            // swapchain changed format, drop the viewport colour image (the
            // extent is remembered); the editor layer recreates it and
            // refreshes its ImGui descriptor on the next frame. The depth
            // images are format-independent and survive.
            if (viewportReady && viewportFormat != swapchain->format()) {
                viewportView = nullptr;
                viewportImage = nullptr;
                viewportMemory = nullptr;
                viewportReady = false;
                viewportLayout = vk::ImageLayout::eUndefined;
                ++viewportGeneration;
                log::warn("Renderer: swapchain format changed; viewport target "
                          "will be recreated");
            }
        }
    }

    // Make sure a swapchain exists for the current window size, recreating
    // it after a resize or an out-of-date present. False when minimized
    // (zero extent): there is nothing to present to. Shared by draw() and
    // the editor layer, which also calls it once at startup so it knows the
    // swapchain format and image count before initialising ImGui.
    bool ensureSwapchain() {
        const Extent size = window.pixelSize();
        if (size.width == 0 || size.height == 0) return false;
        if (!swapchain || outOfDate || size != swapchainWindowSize) recreateSwapchain(size);
        return swapchain != nullptr;
    }

    void waitIdle() { context.device().waitIdle(); }

    // Which items cast shadows: opaque triangle meshes. Transparent items
    // are excluded via isTransparent() -- Blend materials and legacy-alpha
    // materials cast nothing (a glass cube casting a solid shadow would be
    // worse than none) -- and so are unlit items and line lists, which is
    // how editor helpers (grid, axes, selection marker) stay out of the
    // shadow map. Mask materials are NOT transparent, so they cast, but
    // the depth-only shadow pass has no fragment shader to alpha-test
    // with: a cut-out leaf card casts its full quad. That solid-caster
    // limit is documented rather than hidden; alpha-tested shadow
    // casters would need a shadow fragment shader sampling the base map.
    static bool castsShadow(const DrawItem& item) {
        return item.mesh && !item.mesh->vertices.empty() &&
               item.mesh->topology == Topology::TriangleList &&
               !item.material.isTransparent() && !item.material.unlit;
    }

    // Decide this frame's shadow pass: the FIRST directional light with
    // castShadow wins (one shadow map in M5). Point/spot castShadow and
    // further directional casters are ignored, logged once each. The
    // shadow camera auto-fits the world AABB of everything that can cast
    // or receive (opaque + transparent triangle meshes, helpers excluded)
    // unless the light's shadowExtent overrides the half-extent. Runs in
    // writeUniform, i.e. after the frame fence signalled; a size change
    // recreates the map with a waitIdle (resize-style, never per frame
    // unless the size really keeps changing).
    void planShadow(const FrameData& data, std::size_t lightCount) {
        shadowPlan = {};
        int shadowIndex = -1;
        for (std::size_t i = 0; i < lightCount; ++i) {
            const Light& light = data.lights[i];
            if (!light.castShadow) continue;
            if (light.type != LightType::Directional) {
                if (!warnedPointSpotShadow) {
                    warnedPointSpotShadow = true;
                    log::warn("Renderer: point/spot shadow maps are not implemented "
                              "yet (M5 is directional only); ignoring castShadow");
                }
                continue;
            }
            if (shadowIndex < 0) {
                shadowIndex = static_cast<int>(i);
            } else if (!warnedExtraShadowLight) {
                warnedExtraShadowLight = true;
                log::warn("Renderer: only the first directional light casts a "
                          "shadow in M5; ignoring the rest");
            }
        }
        if (shadowIndex < 0) return;
        if (shadowFormat == vk::Format::eUndefined) return; // logged at startup
        const Light& light = data.lights[static_cast<std::size_t>(shadowIndex)];

        const std::uint32_t maxDimension =
            context.physicalDevice().getProperties().limits.maxImageDimension2D;
        const std::uint32_t size = std::clamp<std::uint32_t>(
            static_cast<std::uint32_t>(std::max(light.shadowMapSize, 0)), 128u,
            std::min(8192u, maxDimension));
        if (size != shadowMapSizeCurrent) {
            context.device().waitIdle(); // both frame slots sample the old map
            createShadowMap(size);
        }

        glm::vec3 boundsMin{std::numeric_limits<float>::max()};
        glm::vec3 boundsMax{-std::numeric_limits<float>::max()};
        bool anyBounds = false;
        for (const DrawItem& item : data.items) {
            if (!item.mesh || item.mesh->vertices.empty() ||
                item.mesh->topology != Topology::TriangleList || item.material.unlit) {
                continue;
            }
            const Bounds bounds = item.mesh->bounds();
            for (int corner = 0; corner < 8; ++corner) {
                const glm::vec3 local{(corner & 1) ? bounds.max.x : bounds.min.x,
                                      (corner & 2) ? bounds.max.y : bounds.min.y,
                                      (corner & 4) ? bounds.max.z : bounds.min.z};
                const glm::vec3 world = glm::vec3{item.model * glm::vec4{local, 1.0f}};
                boundsMin = glm::min(boundsMin, world);
                boundsMax = glm::max(boundsMax, world);
            }
            anyBounds = true;
        }
        if (!anyBounds) {
            boundsMin = {-5.0f, -5.0f, -5.0f};
            boundsMax = {5.0f, 5.0f, 5.0f};
        }
        // Small pad so casters on the bounds face do not sit exactly on the
        // shadow camera's near plane (see RenderMath.hpp).
        boundsMin -= glm::vec3{0.05f};
        boundsMax += glm::vec3{0.05f};

        const auto camera = renderMath::fitDirectionalShadowCamera(
            light.direction, boundsMin, boundsMax, light.shadowExtent);
        shadowPlan.active = true;
        shadowPlan.lightIndex = shadowIndex;
        shadowPlan.viewProjection = camera.viewProjection;
        shadowPlan.size = size;
    }

    void writeUniform(Frame& frame, const FrameData& data) {
        const std::size_t count = std::min(data.lights.size(), FrameData::kMaxLights);
        planShadow(data, count);

        FrameUniform uniform;
        uniform.view = data.view;
        uniform.projection = data.projection;
        uniform.invViewProjection = glm::inverse(data.projection * data.view);
        uniform.shadowViewProjection =
            shadowPlan.active ? shadowPlan.viewProjection : glm::mat4{1.0f};
        uniform.cameraPosition = {data.cameraPosition, 1.0f};
        uniform.ambient = {data.ambientLight, 1.0f};
        uniform.fog = {data.fogColor, data.fogDensity};
        uniform.lightCount = {static_cast<int>(count),
                              shadowPlan.active ? shadowPlan.lightIndex : -1,
                              data.environment.skyEnabled ? 1 : 0,
                              static_cast<int>(data.post.toneMapping)};
        for (std::size_t i = 0; i < count; ++i) {
            const Light& light = data.lights[i];
            const float directionLength = glm::length(light.direction);
            const glm::vec3 direction = directionLength > 1e-6f
                                            ? light.direction / directionLength
                                            : glm::vec3{0.0f, -1.0f, 0.0f};
            uniform.lightData[i * 4 + 0] = {light.position,
                                            static_cast<float>(static_cast<int>(light.type))};
            uniform.lightData[i * 4 + 1] = {direction, light.range};
            uniform.lightData[i * 4 + 2] = {light.color, light.intensity};
            uniform.lightData[i * 4 + 3] = {std::cos(glm::radians(light.innerAngleDegrees)),
                                            std::cos(glm::radians(light.outerAngleDegrees)),
                                            0.0f, 0.0f};
            // The sky's sun disc follows the first directional light.
            if (light.type == LightType::Directional && uniform.sunDirection.w == 0.0f) {
                uniform.sunDirection = {-direction, 1.0f};
                uniform.sunColor = {light.color, light.intensity};
            }
        }
        const EnvironmentSettings& environment = data.environment;
        uniform.skyZenith = {environment.zenithColor, environment.skyIntensity};
        uniform.skyHorizon = {environment.horizonColor, environment.ambientIntensity};
        uniform.skyGround = {environment.groundColor, 0.0f};
        // Sky SH ambient, projected fresh each frame (512 samples of a
        // smooth gradient; trivial next to a frame of GPU work, and always
        // in sync with the authored colours). skyEnabled does not gate
        // this: it hides the background, not the light (Environment.hpp).
        const renderMath::SkySh sh = renderMath::computeSkySh(environment);
        for (std::size_t i = 0; i < sh.coefficients.size(); ++i)
            uniform.skySh[i] = {sh.coefficients[i], 0.0f};
        if (shadowPlan.active) {
            const Light& light = data.lights[static_cast<std::size_t>(shadowPlan.lightIndex)];
            uniform.shadowParams = {light.shadowBias, light.shadowNormalBias,
                                    std::max(light.shadowFilterRadius, 0.0f),
                                    1.0f / static_cast<float>(shadowPlan.size)};
        }
        // The final image is normally sRGB-format, so the tone-map shader
        // writes linear values and hardware encodes. Only a UNORM surface
        // needs the shader-side gamma fallback.
        const bool outputSrgb = pipelineFormat == vk::Format::eB8G8R8A8Srgb ||
                                pipelineFormat == vk::Format::eR8G8B8A8Srgb;
        uniform.postParams = {data.post.exposure, outputSrgb ? 1.0f : 0.0f, 0.0f, 0.0f};
        std::memcpy(frame.uniformMapped, &uniform, sizeof(uniform));
    }

    // Record the shadow pass (M5): casters into the depth-only shadow
    // map, then barrier it to shader-read for the mesh pass. No shadow
    // light this frame: just make sure the map is in shader-read layout
    // (first use / after a recreate) so the bound descriptor stays valid.
    // Layout flow: [undefined | shader-read] -> depth-attachment ->
    // shader-read. The source stage covers both previous uses: fragment
    // sampling in the mesh pass and the depth writes of the last shadow
    // pass, so this frame's writes order after both.
    void recordShadowPass(Frame& frame, const FrameData& data) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const auto& commands = frame.commands;
        stats.shadowDrawCalls = 0;
        stats.shadowTriangles = 0;
        stats.shadowMapSize = 0;
        if (!shadowPlan.active) {
            if (*shadowMap.image && shadowLayout != vk::ImageLayout::eShaderReadOnlyOptimal) {
                transition(commands, *shadowMap.image, shadowLayout,
                           vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eTopOfPipe,
                           Access::eNone, Stage::eFragmentShader, Access::eShaderSampledRead,
                           vk::ImageAspectFlagBits::eDepth);
                shadowLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
            }
            return;
        }
        const bool firstUse = shadowLayout == vk::ImageLayout::eUndefined;
        transition(commands, *shadowMap.image, shadowLayout,
                   vk::ImageLayout::eDepthAttachmentOptimal,
                   firstUse ? Stage::eTopOfPipe
                            : Stage::eFragmentShader | Stage::eLateFragmentTests,
                   firstUse ? Access::eNone
                            : Access::eShaderSampledRead |
                                  Access::eDepthStencilAttachmentWrite,
                   Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite,
                   vk::ImageAspectFlagBits::eDepth);
        const vk::RenderingAttachmentInfo depth{
            .imageView = *shadowMap.view,
            .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore, // sampled by the mesh pass
            .clearValue = vk::ClearValue{vk::ClearDepthStencilValue{1.0f, 0}},
        };
        const vk::Extent2D extent{shadowPlan.size, shadowPlan.size};
        commands.beginRendering(vk::RenderingInfo{
            .renderArea = {{0, 0}, extent},
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pDepthAttachment = &depth,
        });
        // Negative height, like the mesh pass (RenderMath's clipToShadowUv
        // and the sampling shader assume it).
        commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                             .y = static_cast<float>(extent.height),
                                             .width = static_cast<float>(extent.width),
                                             .height = -static_cast<float>(extent.height),
                                             .minDepth = 0.0f,
                                             .maxDepth = 1.0f});
        commands.setScissor(0, vk::Rect2D{{0, 0}, extent});
        commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                                    *frame.descriptors, nullptr);
        commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *shadowPipeline);
        for (const DrawItem& item : data.items) {
            if (!castsShadow(item)) continue;
            const GpuMesh& gpu = gpuMesh(item.mesh); // uploaded in prepareUploads
            // Only the model matrix is read (shadow.vert declares nothing
            // else); params flags/alphaCutoff stay at their 0 defaults, so
            // even Mask casters are solid here -- see castsShadow.
            const PushConstants push{.model = item.model};
            commands.pushConstants<PushConstants>(
                *pipelineLayout,
                vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, push);
            commands.bindVertexBuffers(0, *gpu.vertices.buffer, vk::DeviceSize{0});
            if (gpu.indexCount > 0) {
                commands.bindIndexBuffer(*gpu.indices.buffer, 0, vk::IndexType::eUint32);
                commands.drawIndexed(gpu.indexCount, 1, 0, 0, 0);
            } else {
                commands.draw(gpu.vertexCount, 1, 0, 0);
            }
            ++stats.shadowDrawCalls;
            stats.shadowTriangles += static_cast<std::uint32_t>(item.mesh->triangleCount());
        }
        commands.endRendering();
        transition(commands, *shadowMap.image, vk::ImageLayout::eDepthAttachmentOptimal,
                   vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentWrite, Stage::eFragmentShader,
                   Access::eShaderSampledRead, vk::ImageAspectFlagBits::eDepth);
        shadowLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
        stats.shadowMapSize = shadowPlan.size;
    }

    // Record one frame's rendering (M5 unified path, shared by sandbox and
    // editor):
    //   1. shadow pass into the depth-only shadow map (if a light casts),
    //   2. scene pass into this slot's HDR target: sky background first
    //      (depth off), then meshes with the existing pipelines retargeted
    //      to the HDR format; clearColor shows when the sky is disabled,
    //   3. tone-map pass: fullscreen triangle sampling the HDR target into
    //      the final colour image (swapchain image in the sandbox, the
    //      offscreen viewport image in the editor).
    // The caller owns command-buffer begin/end, timestamps, and everything
    // after (present barrier, screenshot copy, ImGui). On return the final
    // colour image is in eColorAttachmentOptimal layout, exactly as the
    // pre-M5 single-pass version left it.
    //
    // colorInitialLayout/src stage/access describe where the final image
    // comes from: eUndefined for a freshly acquired swapchain image (source
    // stage matches the acquire semaphore wait), eShaderReadOnlyOptimal
    // for the viewport image ImGui sampled last frame, eUndefined on its
    // first use. The barrier into the final image is recorded just before
    // the tone-map pass; the shadow/HDR work before it does not touch the
    // final image, so it may run before the acquire wait completes.
    void recordScene(Frame& frame, vk::Extent2D extent, vk::Image colorImage,
                     vk::ImageView colorView, vk::Image depthImage, vk::ImageView depthView,
                     vk::ImageLayout colorInitialLayout,
                     vk::PipelineStageFlags2 colorSrcStage, vk::AccessFlags2 colorSrcAccess,
                     const FrameData& data) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const auto& commands = frame.commands;

        stats = {};
        stats.hdrEnabled = hdrEnabled;
        ensureHdrTarget(frame, extent);
        recordShadowPass(frame, data);

        // --- HDR scene pass -------------------------------------------------
        const bool hdrFirstUse = frame.hdrLayout == vk::ImageLayout::eUndefined;
        transition(commands, *frame.hdr.image, frame.hdrLayout,
                   vk::ImageLayout::eColorAttachmentOptimal,
                   hdrFirstUse ? Stage::eTopOfPipe : Stage::eFragmentShader,
                   hdrFirstUse ? Access::eNone : Access::eShaderSampledRead,
                   Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
        // Depth contents are always discarded (cleared), so eUndefined is
        // honest whatever layout the previous frame left it in.
        transition(commands, depthImage, vk::ImageLayout::eUndefined,
                   vk::ImageLayout::eDepthAttachmentOptimal,
                   Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentWrite,
                   Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite,
                   vk::ImageAspectFlagBits::eDepth);

        const auto& c = data.clearColor;
        const vk::RenderingAttachmentInfo hdrColor{
            .imageView = *frame.hdr.view,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            // Background when the sky is disabled; the sky pass covers
            // every pixel when it is enabled. Alpha forced to 1.
            .clearValue = vk::ClearValue{vk::ClearColorValue{
                std::array<float, 4>{c.r, c.g, c.b, 1.0f}}},
        };
        const vk::RenderingAttachmentInfo depth{
            .imageView = depthView,
            .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eDontCare,
            .clearValue = vk::ClearValue{vk::ClearDepthStencilValue{1.0f, 0}},
        };
        commands.beginRendering(vk::RenderingInfo{
            .renderArea = {{0, 0}, extent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &hdrColor,
            .pDepthAttachment = &depth,
        });

        // Negative height: the one and only Y-flip between Nebula's right-handed
        // world (+Y up) and Vulkan's framebuffer (+Y down). It applies to the
        // offscreen viewport too, so the image ImGui samples is upright.
        commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                             .y = static_cast<float>(extent.height),
                                             .width = static_cast<float>(extent.width),
                                             .height = -static_cast<float>(extent.height),
                                             .minDepth = 0.0f,
                                             .maxDepth = 1.0f});
        commands.setScissor(0, vk::Rect2D{{0, 0}, extent});
        commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                                    *frame.descriptors, nullptr);

        // Sky first with depth test/write off; meshes paint over it. The
        // fullscreen triangle assumes a positive-height viewport (uv 0,0 =
        // top-left, see fullscreen.vert), so flip the viewport for the sky
        // draw and flip it back for the meshes.
        if (data.environment.skyEnabled) {
            commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                                 .y = 0.0f,
                                                 .width = static_cast<float>(extent.width),
                                                 .height = static_cast<float>(extent.height),
                                                 .minDepth = 0.0f,
                                                 .maxDepth = 1.0f});
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *skyPipeline);
            commands.draw(3, 1, 0, 0);
            commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                                 .y = static_cast<float>(extent.height),
                                                 .width = static_cast<float>(extent.width),
                                                 .height = -static_cast<float>(extent.height),
                                                 .minDepth = 0.0f,
                                                 .maxDepth = 1.0f});
        }
        drawItems(commands, data, extent);
        commands.endRendering();

        transition(commands, *frame.hdr.image, vk::ImageLayout::eColorAttachmentOptimal,
                   vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eColorAttachmentOutput,
                   Access::eColorAttachmentWrite, Stage::eFragmentShader,
                   Access::eShaderSampledRead);
        frame.hdrLayout = vk::ImageLayout::eShaderReadOnlyOptimal;

        // --- Tone-map pass into the final image -----------------------------
        transition(commands, colorImage, colorInitialLayout,
                   vk::ImageLayout::eColorAttachmentOptimal, colorSrcStage, colorSrcAccess,
                   Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
        const vk::RenderingAttachmentInfo finalColor{
            .imageView = colorView,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{vk::ClearColorValue{
                std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}}},
        };
        commands.beginRendering(vk::RenderingInfo{
            .renderArea = {{0, 0}, extent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &finalColor,
        });
        // Positive height: the fullscreen triangle's uv (0,0) is the
        // framebuffer's top-left, matching how the HDR image's rows lie
        // (the mesh pass's negative viewport put world-up on row 0).
        commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                             .y = 0.0f,
                                             .width = static_cast<float>(extent.width),
                                             .height = static_cast<float>(extent.height),
                                             .minDepth = 0.0f,
                                             .maxDepth = 1.0f});
        commands.setScissor(0, vk::Rect2D{{0, 0}, extent});
        commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                                    *frame.descriptors, nullptr);
        commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *tonemapPipeline);
        commands.draw(3, 1, 0, 0);
        commands.endRendering();
    }

    void drawItems(const vk::raii::CommandBuffer& commands, const FrameData& data,
                   vk::Extent2D extent) {
        // stats was reset by recordScene; the shadow fields are already
        // filled by recordShadowPass and must survive this.
        stats.activeLights = static_cast<std::uint32_t>(
            std::min(data.lights.size(), FrameData::kMaxLights));
        stats.loadedMeshes = meshCache.size();
        stats.loadedTextures = textureCache.size();
        stats.textureBytes = 0;
        for (const auto& [id, texture] : textureCache) stats.textureBytes += texture.bytes;
        stats.meshBytes = 0;
        for (const auto& [id, mesh] : meshCache)
            stats.meshBytes += static_cast<std::size_t>(mesh.vertices.size + mesh.indices.size);
        // Last measured GPU time (read back from an earlier frame's
        // timestamps); false until the first results land, and forever on a
        // queue that cannot timestamp. Never an estimate.
        stats.gpuTimeAvailable = gpuTimeMeasured;
        stats.gpuFrameMs = gpuFrameMs;
        stats.viewportWidth = extent.width;
        stats.viewportHeight = extent.height;

        const Frustum frustum{data.projection * data.view};
        struct Queued {
            const DrawItem* item;
            float distance;
        };
        std::vector<Queued> opaque;
        std::vector<Queued> transparent;
        for (const DrawItem& item : data.items) {
            if (!item.mesh || item.mesh->vertices.empty()) continue;
            const Bounds bounds = item.mesh->bounds();
            const glm::vec3 center = glm::vec3{item.model * glm::vec4{bounds.center(), 1.0f}};
            const float scale = std::max({glm::length(glm::vec3{item.model[0]}),
                                          glm::length(glm::vec3{item.model[1]}),
                                          glm::length(glm::vec3{item.model[2]})});
            if (!frustum.intersectsSphere(center, bounds.radius() * scale)) {
                ++stats.culledItems;
                continue;
            }
            const float distance = glm::length(center - data.cameraPosition);
            (item.material.isTransparent() ? transparent : opaque).push_back({&item, distance});
        }
        // Transparent objects must draw back-to-front to blend correctly.
        std::ranges::sort(transparent, [](const Queued& a, const Queued& b) {
            return a.distance > b.distance;
        });

        const auto draw = [&](const DrawItem& item) {
            const GpuMesh& gpu = gpuMesh(item.mesh);
            const bool lines = item.mesh->topology == Topology::LineList;
            // Pipeline choice: lines and wireframe keep their debug
            // pipelines; transparent (Blend, or legacy alpha) blends with
            // no culling; opaque/mask double-sided materials get the
            // cull-none opaque variant; everything else is plain opaque.
            // Mask materials land in the opaque queues because
            // isTransparent() is false for them -- they depth-write and
            // discard in the shader instead of blending.
            const vk::raii::Pipeline& pipeline =
                lines ? linePipeline
                : data.wireframe && *wireframePipeline ? wireframePipeline
                : item.material.isTransparent() ? transparentPipeline
                : item.material.doubleSided ? opaqueDoubleSidedPipeline
                                              : opaquePipeline;
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
            commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 1,
                                        materialSet(item.material), nullptr);
            // Flags bitfield for mesh.frag: 1 = unlit, 2 = selected,
            // 4 = alpha-mask (params.w then carries the cutoff).
            const float flags = (item.material.unlit ? 1.0f : 0.0f) +
                                (item.selected ? 2.0f : 0.0f) +
                                (item.material.alphaMode == AlphaMode::Mask ? 4.0f : 0.0f);
            const PushConstants push{.model = item.model,
                                     .albedo = item.material.albedo,
                                     .emissive = {item.material.emissive,
                                                  item.material.emissiveIntensity},
                                     .params = {item.material.roughness, item.material.metallic,
                                                flags, item.material.alphaCutoff},
                                     .uvParams = {item.material.uvScale.x, item.material.uvScale.y,
                                                  item.material.normalScale,
                                                  item.material.aoStrength}};
            commands.pushConstants<PushConstants>(
                *pipelineLayout,
                vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, push);
            commands.bindVertexBuffers(0, *gpu.vertices.buffer, vk::DeviceSize{0});
            if (gpu.indexCount > 0) {
                commands.bindIndexBuffer(*gpu.indices.buffer, 0, vk::IndexType::eUint32);
                commands.drawIndexed(gpu.indexCount, 1, 0, 0, 0);
            } else {
                commands.draw(gpu.vertexCount, 1, 0, 0);
            }
            ++stats.drawCalls;
            stats.vertices += gpu.vertexCount;
            stats.triangles += static_cast<std::uint32_t>(item.mesh->triangleCount());
        };
        for (const Queued& queued : opaque) draw(*queued.item);
        for (const Queued& queued : transparent) draw(*queued.item);
        stats.loadedMeshes = meshCache.size();
        stats.meshBytes = 0;
        for (const auto& [id, mesh] : meshCache)
            stats.meshBytes += static_cast<std::size_t>(mesh.vertices.size + mesh.indices.size);
    }

    void saveScreenshot(const std::string& path, const GpuBuffer& buffer,
                        vk::Extent2D extent, vk::Format format) {
        const auto* pixels = static_cast<const std::uint8_t*>(
            buffer.memory.mapMemory(0, buffer.size));
        std::ofstream file{path, std::ios::binary};
        if (!file) {
            log::error("Screenshot: cannot open '{}'", path);
            buffer.memory.unmapMemory();
            return;
        }
        file << "P6\n" << extent.width << ' ' << extent.height << "\n255\n";
        const bool bgra = format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eB8G8R8A8Unorm;
        for (std::uint32_t i = 0; i < extent.width * extent.height; ++i) {
            const std::uint8_t* pixel = pixels + i * 4;
            const std::array<char, 3> rgb{static_cast<char>(pixel[bgra ? 2 : 0]),
                                          static_cast<char>(pixel[1]),
                                          static_cast<char>(pixel[bgra ? 0 : 2])};
            file.write(rgb.data(), 3);
        }
        buffer.memory.unmapMemory();
        log::info("Screenshot saved to {}", path);
    }

    // Upload new meshes/textures before recording; uploads submit their own
    // work and must never happen mid-recording.
    void prepareUploads(const FrameData& data) {
        // Destroy mesh buffers retired by a version bump (dynamic
        // cloth/soft meshes) once every frame that could read them has
        // finished: this call happens after the current slot's fence
        // wait, so an entry retired during the previous frame is safe.
        std::erase_if(retiredMeshes, [](RetiredMesh& retired) {
            return --retired.framesLeft <= 0;
        });
        for (const DrawItem& item : data.items) {
            if (item.mesh && !item.mesh->vertices.empty()) (void)gpuMesh(item.mesh);
            (void)materialSet(item.material);
        }
    }

    // --- GPU timestamp queries ---------------------------------------------
    // One pool per frame slot, two timestamps around the recorded work.
    // Results are read back when the slot is reused (its fence has already
    // signalled, so they are ready; the read is still non-blocking and a
    // not-ready result simply keeps the previous measurement).

    void readTimestamps(Frame& frame) {
        if (!frame.timestampsWritten || !*frame.timestamps) return;
        std::array<std::uint64_t, 2> values{};
        const vk::Result result = frame.timestamps.getResults(
            0, 2, sizeof(values), values.data(), sizeof(std::uint64_t),
            vk::QueryResultFlagBits::e64); // no eWait: never block on this
        if (result != vk::Result::eSuccess) return; // not ready yet; keep last
        std::uint64_t delta = values[1] - values[0];
        const std::uint32_t bits = context.timestampValidBits();
        if (bits < 64) delta &= (std::uint64_t{1} << bits) - 1; // wrap mask
        gpuFrameMs = static_cast<float>(static_cast<double>(delta) *
                                        static_cast<double>(context.timestampPeriod()) /
                                        1.0e6);
        gpuTimeMeasured = true;
        stats.gpuTimeAvailable = true;
        stats.gpuFrameMs = gpuFrameMs;
    }

    // Call just after commands.begin(): reset, then stamp the start.
    void beginTimestamps(const vk::raii::CommandBuffer& commands, Frame& frame) {
        if (!*frame.timestamps) return;
        commands.resetQueryPool(*frame.timestamps, 0, 2);
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *frame.timestamps, 0);
    }

    // Call just before commands.end().
    void endTimestamps(const vk::raii::CommandBuffer& commands, Frame& frame) {
        if (!*frame.timestamps) return;
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, *frame.timestamps,
                                 1);
        frame.timestampsWritten = true;
    }

    // --- Offscreen editor viewport target -----------------------------------
    // One colour image the scene renders into and ImGui samples as a
    // texture, plus one depth image per frame slot (two frames in flight
    // must never share a depth attachment). The colour image is shared
    // between slots: the layout barrier at the start of each scene pass
    // (source stage = fragment shader, where ImGui sampled it) orders the
    // write after the previous frame's sampling on the same queue.
    // Format matches the swapchain: the tone-map pipeline writes the
    // final image into both (the HDR scene pass is format-independent).

    [[nodiscard]] Extent viewportExtent() const { return viewportSize; }
    [[nodiscard]] bool viewportIsReady() const { return viewportReady; }

    // (Re)create the target at a new size. Waits for the GPU once: this is
    // a resize-time cost (the panel changed size), never per-frame. The
    // caller (editor layer) removes its ImGui descriptor for the old image
    // before calling and registers the new one after; viewportGeneration
    // lets it notice recreations it did not initiate (format change).
    void resizeViewport(Extent size) {
        const std::uint32_t maxDimension =
            context.physicalDevice().getProperties().limits.maxImageDimension2D;
        size.width = std::clamp(size.width, 1u, maxDimension);
        size.height = std::clamp(size.height, 1u, maxDimension);
        waitIdle();
        viewportView = nullptr;
        viewportImage = nullptr;
        viewportMemory = nullptr;
        for (auto& depth : viewportDepths) depth = ViewportDepth{};

        viewportFormat = swapchain ? swapchain->format() : pipelineFormat;
        viewportImage = vk::raii::Image(
            context.device(),
            vk::ImageCreateInfo{.imageType = vk::ImageType::e2D,
                                .format = viewportFormat,
                                .extent = {size.width, size.height, 1},
                                .mipLevels = 1,
                                .arrayLayers = 1,
                                .samples = vk::SampleCountFlagBits::e1,
                                .tiling = vk::ImageTiling::eOptimal,
                                .usage = vk::ImageUsageFlagBits::eColorAttachment |
                                         vk::ImageUsageFlagBits::eSampled,
                                .sharingMode = vk::SharingMode::eExclusive});
        const auto requirements = viewportImage.getMemoryRequirements();
        viewportMemory = vk::raii::DeviceMemory(
            context.device(),
            vk::MemoryAllocateInfo{
                .allocationSize = requirements.size,
                .memoryTypeIndex = findMemoryType(context.physicalDevice(),
                                                  requirements.memoryTypeBits,
                                                  vk::MemoryPropertyFlagBits::eDeviceLocal)});
        viewportImage.bindMemory(*viewportMemory, 0);
        viewportView = vk::raii::ImageView(
            context.device(),
            vk::ImageViewCreateInfo{.image = *viewportImage,
                                    .viewType = vk::ImageViewType::e2D,
                                    .format = viewportFormat,
                                    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1,
                                                         0, 1}});
        for (auto& depth : viewportDepths) {
            depth.image = vk::raii::Image(
                context.device(),
                vk::ImageCreateInfo{.imageType = vk::ImageType::e2D,
                                    .format = depthFormat,
                                    .extent = {size.width, size.height, 1},
                                    .mipLevels = 1,
                                    .arrayLayers = 1,
                                    .samples = vk::SampleCountFlagBits::e1,
                                    .tiling = vk::ImageTiling::eOptimal,
                                    .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment,
                                    .sharingMode = vk::SharingMode::eExclusive});
            const auto depthRequirements = depth.image.getMemoryRequirements();
            depth.memory = vk::raii::DeviceMemory(
                context.device(),
                vk::MemoryAllocateInfo{
                    .allocationSize = depthRequirements.size,
                    .memoryTypeIndex = findMemoryType(
                        context.physicalDevice(), depthRequirements.memoryTypeBits,
                        vk::MemoryPropertyFlagBits::eDeviceLocal)});
            depth.image.bindMemory(*depth.memory, 0);
            depth.view = vk::raii::ImageView(
                context.device(),
                vk::ImageViewCreateInfo{.image = *depth.image,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = depthFormat,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eDepth,
                                                             0, 1, 0, 1}});
        }
        if (!*viewportSampler) {
            // Clamp-to-edge (unlike the tiling texture sampler): the panel
            // shows exactly this image, edges must not wrap. No mips: the
            // image is re-rendered every frame at panel size.
            viewportSampler = vk::raii::Sampler(
                context.device(),
                vk::SamplerCreateInfo{
                    .magFilter = vk::Filter::eLinear,
                    .minFilter = vk::Filter::eLinear,
                    .mipmapMode = vk::SamplerMipmapMode::eNearest,
                    .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                    .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                    .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                    .maxLod = 0.0f,
                });
        }
        viewportSize = size;
        viewportLayout = vk::ImageLayout::eUndefined; // first use discards
        viewportReady = true;
        ++viewportGeneration;
        log::info("Renderer: viewport target {}x{}", size.width, size.height);
    }

    // Host-visible buffer a screenshot copy lands in, or nullopt (with a
    // warning) when the surface cannot be copied from.
    std::optional<GpuBuffer> makeScreenshotBuffer() {
        if (!swapchain->screenshotSupported()) {
            log::warn("Screenshot unsupported on this surface; skipping");
            return std::nullopt;
        }
        return createBuffer(
            context,
            static_cast<vk::DeviceSize>(swapchain->extent().width) * swapchain->extent().height *
                4,
            vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }

    // Record the copy of a rendered swapchain image into a screenshot
    // buffer and leave the image ready to present. The image must be in
    // eColorAttachmentOptimal layout when called.
    void recordScreenshotCopy(const vk::raii::CommandBuffer& commands, vk::Image image,
                              const GpuBuffer& buffer) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const vk::Extent2D extent = swapchain->extent();
        transition(commands, image, vk::ImageLayout::eColorAttachmentOptimal,
                   vk::ImageLayout::eTransferSrcOptimal, Stage::eColorAttachmentOutput,
                   Access::eColorAttachmentWrite, Stage::eTransfer, Access::eTransferRead);
        commands.copyImageToBuffer(
            image, vk::ImageLayout::eTransferSrcOptimal, *buffer.buffer,
            vk::BufferImageCopy{.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                .imageExtent = {extent.width, extent.height, 1}});
        transition(commands, image, vk::ImageLayout::eTransferSrcOptimal,
                   vk::ImageLayout::ePresentSrcKHR, Stage::eTransfer, Access::eTransferRead,
                   Stage::eColorAttachmentOutput, Access::eNone);
    }

    // Submit the recorded frame and present it. The caller has recorded,
    // ended, and reset the frame fence. Shared by draw() and the editor.
    void submitAndPresent(Frame& frame, std::uint32_t imageIndex) {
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
    }

    void draw(const FrameData& data) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        if (!ensureSwapchain()) return;

        const auto& device = context.device();
        Frame& frame = frames[frameIndex];
        constexpr auto forever = std::numeric_limits<std::uint64_t>::max();

        // 1. Wait until the GPU has finished the last use of this frame's resources.
        if (device.waitForFences(*frame.finished, vk::True, forever) != vk::Result::eSuccess) {
            throw std::runtime_error("Waiting for the frame fence failed");
        }
        readTimestamps(frame); // that frame's GPU time, now that it is done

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

        prepareUploads(data);

        // Reset only once we know work will be submitted, or the next wait deadlocks.
        device.resetFences(*frame.finished);

        // 3. Record the commands.
        writeUniform(frame, data);
        std::optional<GpuBuffer> screenshot;
        if (!screenshotPath.empty()) {
            screenshot = makeScreenshotBuffer();
            if (!screenshot) screenshotPath.clear();
        }
        frame.pool.reset();
        const auto& commands = frame.commands;
        commands.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        beginTimestamps(commands, frame);
        // Old contents are discarded (eUndefined). The source stage matches
        // the stage that waits on imageAvailable, so the transition happens
        // after the acquire.
        recordScene(frame, swapchain->extent(), swapchain->image(imageIndex),
                    swapchain->view(imageIndex), *frame.depthImage, *frame.depthView,
                    vk::ImageLayout::eUndefined, Stage::eColorAttachmentOutput, Access::eNone,
                    data);
        if (screenshot) {
            recordScreenshotCopy(commands, swapchain->image(imageIndex), *screenshot);
        } else {
            transition(commands, swapchain->image(imageIndex),
                       vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::ePresentSrcKHR,
                       Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite,
                       Stage::eColorAttachmentOutput, Access::eNone);
        }
        endTimestamps(commands, frame);
        commands.end();

        // 4. Submit and present.
        submitAndPresent(frame, imageIndex);

        if (screenshot) {
            // Debugging path: wait for this frame, then read the pixels back.
            if (device.waitForFences(*frame.finished, vk::True, forever) == vk::Result::eSuccess)
                saveScreenshot(screenshotPath, *screenshot, swapchain->extent(),
                               swapchain->format());
            screenshotPath.clear();
        }

        frameIndex = (frameIndex + 1) % kFramesInFlight;
    }

    const Window& window;
    bool vsync;
    // Destroyed bottom to top: pipelines/cache/swapchain, frames, then the
    // device in the context. Do not reorder without thinking.
    VulkanContext context;
    vk::Format depthFormat = vk::Format::eD32Sfloat;
    vk::raii::DescriptorSetLayout descriptorLayout{nullptr};
    vk::raii::DescriptorSetLayout materialLayout{nullptr};
    vk::raii::DescriptorPool descriptorPool{nullptr};
    vk::raii::DescriptorPool materialPool{nullptr};
    vk::raii::Sampler sampler{nullptr};
    vk::raii::Sampler shadowSampler{nullptr}; // clamp-to-border, white border
    vk::raii::Sampler hdrSampler{nullptr};    // clamp-to-edge, for tone mapping
    vk::raii::PipelineLayout pipelineLayout{nullptr};
    std::array<Frame, kFramesInFlight> frames;
    std::unique_ptr<Swapchain> swapchain;
    // pipelineFormat = final target format (swapchain/viewport, normally
    // sRGB); sceneFormat = HDR scene target format (RGBA16F, or the final
    // format in the LDR fallback). Mesh/sky pipelines use sceneFormat,
    // the tone-map pipeline uses pipelineFormat.
    vk::Format pipelineFormat = vk::Format::eUndefined;
    vk::Format sceneFormat = vk::Format::eUndefined;
    vk::Format shadowFormat = vk::Format::eUndefined; // undefined = no shadows
    bool hdrEnabled = false;
    bool hdrLinearFilter = false;
    bool shadowLinearFilter = false;
    vk::raii::Pipeline opaquePipeline{nullptr};
    vk::raii::Pipeline opaqueDoubleSidedPipeline{nullptr}; // opaque/mask + doubleSided
    vk::raii::Pipeline transparentPipeline{nullptr};
    vk::raii::Pipeline wireframePipeline{nullptr};
    vk::raii::Pipeline linePipeline{nullptr};
    vk::raii::Pipeline skyPipeline{nullptr};
    vk::raii::Pipeline tonemapPipeline{nullptr};
    vk::raii::Pipeline shadowPipeline{nullptr};
    // The one directional shadow map (shared across frame slots; see
    // createShadowMap) and this frame's plan for it, decided in
    // writeUniform and consumed by recordShadowPass.
    GpuImage shadowMap;
    std::uint32_t shadowMapSizeCurrent = 0;
    vk::ImageLayout shadowLayout = vk::ImageLayout::eUndefined;
    struct ShadowPlan {
        bool active = false;
        int lightIndex = -1;
        glm::mat4 viewProjection{1.0f};
        std::uint32_t size = 0;
    };
    ShadowPlan shadowPlan;
    bool warnedPointSpotShadow = false;
    bool warnedExtraShadowLight = false;
    std::unordered_map<std::uint64_t, GpuMesh> meshCache;
    // Replaced dynamic-mesh buffers awaiting safe destruction (see
    // gpuMesh). Bounded in practice: one entry per dynamic mesh per
    // frame, freed the next frame.
    struct RetiredMesh {
        GpuMesh mesh;
        int framesLeft = 1;
    };
    std::vector<RetiredMesh> retiredMeshes;
    std::unordered_map<std::uint64_t, GpuTexture> textureCache;
    std::unordered_map<std::string, vk::raii::DescriptorSet> materialSets;
    TexturePtr fallbackWhite;
    TexturePtr fallbackWhiteLinear;
    TexturePtr fallbackNormal;
    TexturePtr fallbackBlack;
    Extent swapchainWindowSize;
    std::size_t frameIndex = 0;
    bool outOfDate = false;
    RenderStats stats;
    std::string screenshotPath;
    // Last GPU timestamp measurement; copied into stats each frame.
    bool gpuTimeMeasured = false;
    float gpuFrameMs = 0.0f;
    // Offscreen editor viewport target (see resizeViewport). Destroyed
    // before the context because it is declared after it.
    struct ViewportDepth {
        vk::raii::Image image{nullptr};
        vk::raii::DeviceMemory memory{nullptr};
        vk::raii::ImageView view{nullptr};
    };
    vk::raii::Image viewportImage{nullptr};
    vk::raii::DeviceMemory viewportMemory{nullptr};
    vk::raii::ImageView viewportView{nullptr};
    vk::raii::Sampler viewportSampler{nullptr};
    std::array<ViewportDepth, kFramesInFlight> viewportDepths;
    Extent viewportSize; // remembered even when the image is dropped
    vk::Format viewportFormat = vk::Format::eUndefined;
    vk::ImageLayout viewportLayout = vk::ImageLayout::eUndefined;
    bool viewportReady = false;
    std::uint64_t viewportGeneration = 0; // bumps on every (re)creation
};


} // namespace nebula
