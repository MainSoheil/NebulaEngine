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
// Frame flow (M5 + M9 + M10), identical for the sandbox swapchain and
// the editor's offscreen viewport because both go through recordScene():
//   streaming copies (dynamic-mesh vertices ring -> device buffer)
//   -> compute dispatches (GPU particle simulation, one per system)
//   -> shadow passes (depth-only: up to 1 directional + 4 spot + 2
//      point cube maps, first castShadow lights in scene order win the
//      slots; instanced casters included, one draw per field per pass)
//   -> HDR scene pass (analytic sky, meshes, instanced fields,
//      particle billboards; RGBA16F target per frame slot, or an LDR
//      target in the final format as fallback). With MSAA on, the pass
//      renders into a multisampled colour+depth pair and resolves into
//      the HDR target in the same dynamic-rendering instance.
//   -> bloom chain (optional: bright-pass + separable blur at half
//      resolution, ping-ponging two per-slot targets)
//   -> tone-map pass (fullscreen triangle into the swapchain/viewport
//      image, compositing bloom before the curve; linear values,
//      hardware sRGB-encodes on write)
//   -> caller: present / screenshot / ImGui.
// Descriptors: set 0 = per-frame (uniform, directional shadow map, HDR
// target, 4 spot + 2 point shadow maps, bloom result), set 1 =
// per-material six maps, set 2 = per-instance storage buffer
// (instanced draws only). Particle rendering uses its own layout
// (set 0 = frame, set 1 = particle storage buffer), bloom its own
// source-image set, and compute its own again (particles + spawn
// counter + params).
//
// Synchronization reasoning for M9 (written down where the barriers
// are recorded; M10 later ran the Khronos validation layer with
// synchronization checks over it and reported no hazards -- see
// docs/VALIDATION.md):
// everything runs on one queue, submissions execute in order, but
// pipeline stages of consecutive submissions may overlap, so every
// cross-frame hazard gets an explicit barrier in recordScene:
//  - particle buffer: previous frame's vertex reads and compute writes
//    -> this frame's compute read/write; then compute write -> this
//    frame's vertex read. The spawn counter additionally orders the
//    previous atomic writes -> this frame's vkCmdFillBuffer zeroing ->
//    this frame's atomic claims.
//  - dynamic-mesh vertex buffers: previous vertex-input reads and
//    transfer writes -> this frame's transfer copy write -> this
//    frame's vertex-input reads (shadow pass first).
//  - host-written ring/params memory (coherent): one global barrier
//    host-write -> transfer/compute/vertex reads before any of it is
//    consumed. Coherent memory still needs the execution dependency.
// Resources replaced while frames are in flight (particle systems on
// seed/capacity change, dynamic meshes on resize) are retired and
// destroyed one prepareUploads() later, after both frame slots' fences
// have been waited on -- the M8 mechanism, reused.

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
#include "bloom.frag.spv.hpp"
#include "fullscreen.vert.spv.hpp"
#include "instanced.vert.spv.hpp"
#include "mesh.frag.spv.hpp"
#include "mesh.vert.spv.hpp"
#include "nbody.comp.spv.hpp"
#include "particles.comp.spv.hpp"
#include "particles.frag.spv.hpp"
#include "particles.vert.spv.hpp"
#include "shadow-instanced.vert.spv.hpp"
#include "shadow.vert.spv.hpp"
#include "sky.frag.spv.hpp"
#include "tonemap.frag.spv.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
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
    // M10 shadow slots + bloom. Spot/point params mirror shadowParams
    // (bias, normal bias, PCF radius texels, 1/map size); point range
    // is (near, far) for the receiver-depth comparison in mesh.frag.
    std::array<glm::mat4, kMaxSpotShadowLights> spotShadowViewProjection{};
    std::array<glm::vec4, kMaxSpotShadowLights> spotShadowParams{};
    std::array<glm::vec4, kMaxPointShadowLights> pointShadowParams{};
    std::array<glm::vec4, kMaxPointShadowLights> pointShadowRange{};
    // Shadow code per light (renderMath::assignShadowSlots encoding).
    std::array<glm::ivec4, 2> shadowSlots{};
    glm::vec4 bloomParams{0.0f}; // threshold, soft knee, intensity, enabled
};
static_assert(sizeof(FrameUniform) == 1440);

// Push constants for the shadow passes: model + the per-pass shadow
// camera, exactly filling the 128-byte range the mesh pass uses, so
// one pipeline layout serves directional, spot and point-cube passes
// with no uniform rewrite between them.
struct ShadowPushConstants {
    glm::mat4 model{1.0f};
    glm::mat4 shadowViewProjection{1.0f};
};
static_assert(sizeof(ShadowPushConstants) == 128);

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
                std::uint32_t mipLevels = 1, std::uint32_t layers = 1) {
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
        .subresourceRange = {aspect, 0, mipLevels, 0, layers},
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

// Particle compute parameters, mirrored by the Params block in
// particles.comp (std140, every member 16-byte aligned). The CPU
// resolves authored local-space values into simulation space each
// frame (see prepareParticles), so the shader needs no entity data.
struct ParticleParams {
    glm::mat4 emitterBasis{1.0f};   // rotation columns, local axes in sim space
    glm::vec4 emitterPosition{0.0f};
    glm::vec4 emitterDirection{0.0f, 1.0f, 0.0f, 0.0f}; // xyz normalised, w speed
    glm::vec4 boxExtents{0.0f};
    glm::vec4 gravityDrag{0.0f};    // xyz gravity, w drag
    glm::vec4 attractor{0.0f};      // xyz centre, w strength
    glm::vec4 repulsor{0.0f};       // xyz centre, w strength
    glm::vec4 sphere{0.0f};         // xyz centre, w radius
    glm::vec4 lifeParams{0.0f};     // lifetime, lifetimeJitter, speedJitter, cone rad
    glm::vec4 collideParams{0.0f};  // planeHeight, restitution, bounceFriction, shape
    std::array<std::uint32_t, 4> flags{}; // seed, looping, collidePlane, serialBase
};
static_assert(sizeof(ParticleParams) == 224);

// Push constants for the compute dispatch (particles.comp Push block).
struct ParticlePushConstants {
    float dt = 0.0f;
    std::uint32_t spawnBudget = 0;
    std::uint32_t particleCount = 0;
    std::uint32_t mode = 0; // 0 integrate, 1 initialise
};
static_assert(sizeof(ParticlePushConstants) == 16);

// Push constants for particle billboards (particles.vert Push block).
struct ParticleRenderPush {
    glm::mat4 model{1.0f};
    glm::vec4 startColor{1.0f};
    glm::vec4 endColor{1.0f};
    glm::vec4 sizeParams{0.0f}; // startSize, endSize, seed bits, selected
};
static_assert(sizeof(ParticleRenderPush) == 112);

// One GPU particle system: the simulation state buffer (32 bytes per
// particle: posAge + velLife), the atomic spawn counter, and per
// frame-slot parameter uniforms + compute descriptor sets (the CPU
// rewrites params each frame, so each slot needs its own copy -- the
// other slot's frame may still be reading its params on the GPU).
// The render descriptor set is shared: it only points at the state
// buffer, which both slots read (ordered by barriers, see above).
struct GpuParticleSystem {
    GpuBuffer particles;
    GpuBuffer counter;
    std::array<GpuBuffer, kFramesInFlight> params;
    std::array<void*, kFramesInFlight> paramsMapped{nullptr, nullptr};
    std::array<vk::raii::DescriptorSet, kFramesInFlight> computeSets{nullptr, nullptr};
    vk::raii::DescriptorSet renderSet{nullptr};
    std::uint32_t capacity = 0;
    std::uint32_t seed = 0;
    double spawnAccumulator = 0.0; // fractional emission remainder
    std::uint32_t spawnSerial = 0; // total respawn claims issued
    bool needsInit = true;
    std::uint64_t lastSeenFrame = 0;
};

// Push constants for the N-body dispatch (nbody.comp Push block).
struct NBodyPushConstants {
    float dt = 0.0f;
    std::uint32_t bodyCount = 0;
    float gravitationalConstant = 1.0f;
    float softeningSquared = 0.0f;
    float centralMass = 0.0f;
    float bodyMass = 0.0f;
};
static_assert(sizeof(NBodyPushConstants) == 24);

// One GPU N-body system: two state buffers ping-ponged per substep
// (read current, write other, swap), compute descriptor sets for both
// directions and billboard render sets for both buffers. State layout
// matches particles (32 bytes/body) so drawParticles' pipeline draws
// bodies with no extra shader; see NBody.hpp.
struct GpuNBodySystem {
    std::array<GpuBuffer, 2> state;
    std::array<vk::raii::DescriptorSet, 2> computeSets{nullptr, nullptr};
    std::array<vk::raii::DescriptorSet, 2> renderSets{nullptr, nullptr};
    std::uint32_t capacity = 0;
    std::uint32_t seed = 0;
    std::size_t current = 0; // buffer holding the latest state
    std::uint64_t lastSeenFrame = 0;
};

struct PreparedNBody {
    std::uint64_t id = 0;
    NBodyComponent config;
    glm::mat4 emitterWorld{1.0f};
    bool culled = false;
    float dtPerSubstep = 0.0f;
};

// A particle system prepared for this frame (prepareParticles ->
// recordCompute/drawParticles). config is the sanitized authored copy.
struct PreparedParticles {
    std::uint64_t id = 0;
    ParticleComponent config;
    glm::mat4 emitterWorld{1.0f};
    bool culled = false; // simulate anyway, skip the draw
    bool selected = false;
    std::uint32_t spawnBudget = 0;
    bool initialise = false;        // first frame: run the init dispatch
    std::uint32_t initialAlive = 0; // steady-state fill for the init dispatch
};

// An instanced item prepared for this frame: instance data already
// streamed into the frame slot's ring buffer, descriptor set pointing
// at that suballocation. item points into the FrameData, which outlives
// the frame recording.
struct PreparedInstanced {
    const InstancedDrawItem* item = nullptr;
    vk::DescriptorSet instanceSet{nullptr};
    std::uint32_t instanceCount = 0; // may be clamped to the storage range
    bool culled = false; // camera-culled: no scene draw, may still cast shadow
};

// One ring -> device-local copy to record at the start of the frame
// (dynamic-mesh vertex streaming).
struct PendingStreamCopy {
    vk::DeviceSize srcOffset = 0;
    vk::Buffer dst{nullptr};
    vk::DeviceSize size = 0;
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
    // MSAA scene targets (M10), per frame slot like the HDR target:
    // multisampled colour (resolves into hdr) + multisampled depth.
    // Only created while MSAA is on; recreated when extent, format or
    // sample count changes (the slot's fence has signalled, so no
    // waitIdle). Contents are discarded every frame (clear + resolve,
    // storeOp dontCare), so layouts are tracked only to give the
    // barriers honest source stages.
    GpuImage msaaColor;
    GpuImage msaaDepth;
    vk::Extent2D msaaExtent{0, 0};
    vk::Format msaaFormat = vk::Format::eUndefined;
    std::uint32_t msaaSamples = 1;
    vk::ImageLayout msaaColorLayout = vk::ImageLayout::eUndefined;
    vk::ImageLayout msaaDepthLayout = vk::ImageLayout::eUndefined;
    // Bloom targets (M10): two half-resolution images ping-ponged by
    // the bright/blur passes, plus the descriptor sets that read them
    // (bright reads hdr, blur H reads bloom[0], blur V reads bloom[1],
    // tone mapping reads bloom[0] through set 0 binding 9). Sets are
    // rewritten only when the targets are recreated, never mid-frame:
    // updating a descriptor set between draws of one command buffer
    // would be updating it while recorded work references it.
    std::array<GpuImage, 2> bloom;
    vk::Extent2D bloomExtent{0, 0};
    vk::Format bloomFormat = vk::Format::eUndefined;
    std::array<vk::ImageLayout, 2> bloomLayout{vk::ImageLayout::eUndefined,
                                               vk::ImageLayout::eUndefined};
    vk::raii::DescriptorSet bloomBrightSet{nullptr}; // source = hdr
    std::array<vk::raii::DescriptorSet, 2> bloomBlurSets{nullptr, nullptr};
    // Four timestamps: frame start, compute start, compute end, frame
    // end (M9 added the compute pair). Null when the queue family
    // cannot timestamp. One pool per frame slot, so reading results
    // never races the frame still using the other slot.
    vk::raii::QueryPool timestamps{nullptr};
    bool timestampsWritten = false; // results exist to read back
    // Streaming upload ring (M9): host-visible coherent buffer the CPU
    // writes dynamic-mesh vertices and instance data into each frame,
    // suballocated linearly and reset when the slot is reused (its
    // fence has signalled, so the GPU is done reading the old data).
    // Grows on demand; growth destroys the old buffer, which is safe
    // for the same fence reason. streamOffset is the write cursor.
    GpuBuffer stream;
    void* streamMapped = nullptr;
    std::size_t streamCapacity = 0;
    std::size_t streamOffset = 0;
    // Descriptor sets for this frame's instanced draws, allocated in
    // prepareUploads and freed wholesale by resetting the pool when
    // the slot is reused. Per-slot because the sets point into this
    // slot's ring buffer.
    vk::raii::DescriptorPool instancePool{nullptr};
};

} // namespace renderer_detail

// Src-only header with two includers; the using-directive keeps Impl's body
// readable instead of qualifying every helper with renderer_detail::.
using namespace renderer_detail;

struct Renderer::Impl {
    Impl(const Window& targetWindow, const RendererConfig& config)
        : window(targetWindow),
          vsync(config.vsync),
          context(targetWindow, config.validation, config.validationMessages) {
        depthFormat = chooseDepthFormat();
        chooseHdrFormat();
        chooseShadowFormat();
        createDescriptorLayout();
        createComputeResources();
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
                                                    .queryCount = 4});
            }
            // 256 instanced draws per frame is far beyond Nebula's
            // scale; exhaustion logs and skips the item (see
            // prepareInstanced).
            const vk::DescriptorPoolSize instancePoolSize{
                .type = vk::DescriptorType::eStorageBuffer, .descriptorCount = 256};
            frame.instancePool = vk::raii::DescriptorPool(
                device, vk::DescriptorPoolCreateInfo{.maxSets = 256,
                                                     .poolSizeCount = 1,
                                                     .pPoolSizes = &instancePoolSize});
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
            // Bloom source sets (bright + two blur reads) for this slot.
            auto bloomSets = vk::raii::DescriptorSets(
                device, vk::DescriptorSetAllocateInfo{
                            .descriptorPool = *bloomPool,
                            .descriptorSetCount = 3,
                            .pSetLayouts = std::array{*bloomLayout, *bloomLayout,
                                                      *bloomLayout}
                                               .data()});
            frame.bloomBrightSet = std::move(bloomSets[0]);
            frame.bloomBlurSets[0] = std::move(bloomSets[1]);
            frame.bloomBlurSets[1] = std::move(bloomSets[2]);
        }
        // Every shadow map exists from the start (default sizes) so the
        // descriptor bindings are always valid, even in frames where no
        // light casts a shadow and the shader never samples them. A map
        // is recreated (with a waitIdle, resize-style) only when a light
        // asks for another size. Spot/point defaults are smaller than
        // the directional 2048: they are placeholders until a caster
        // claims the slot, and four spot + two cube maps at full size
        // would pin ~100 MB for scenes that never use them.
        createFallbackCube();
        if (shadowFormat != vk::Format::eUndefined) {
            createShadowMap(2048);
            for (int slot = 0; slot < kMaxSpotShadowLights; ++slot)
                createSpotShadowMap(slot, 512);
            for (int slot = 0; slot < kMaxPointShadowLights; ++slot)
                createPointShadowMap(slot, 256);
        } else {
            bindShadowDescriptor(fallbackWhiteView());
            for (int slot = 0; slot < kMaxSpotShadowLights; ++slot)
                bindSpotShadowDescriptor(slot, fallbackWhiteView());
            for (int slot = 0; slot < kMaxPointShadowLights; ++slot)
                bindPointShadowDescriptor(slot, *fallbackCube.view);
        }
        // Bloom result binding starts on the white fallback; the first
        // bloom frame rewrites it to the real target (ensureBloomTargets).
        for (auto& frame : frames) bindBloomDescriptor(frame, fallbackWhiteView());
        // Start at the default post settings' MSAA count (clamped to
        // queried support) so the common case never recreates pipelines
        // on frame one; a scene asking for something else pays one
        // resize-style recreation in planPost.
        const vk::Format assumedSceneFormat =
            hdrEnabled ? vk::Format::eR16G16B16A16Sfloat : vk::Format::eB8G8R8A8Srgb;
        supportedMsaaMask = queryMsaaMask(assumedSceneFormat);
        currentMsaaSamples = static_cast<std::uint32_t>(renderMath::clampMsaaSamples(
            PostSettings{}.msaaSamples, supportedMsaaMask));
        createPipelines(vk::Format::eB8G8R8A8Srgb,
                        currentMsaaSamples); // rebuilt if the real format differs
        log::info("Renderer: HDR {} (scene format {}), shadows {} (depth format {}), "
                  "MSAA {}x (supported mask {:#x}), compute {} (particle workgroup {})",
                  hdrEnabled ? "on" : "off (LDR fallback)",
                  static_cast<int>(sceneFormat),
                  shadowFormat != vk::Format::eUndefined ? "on" : "off",
                  static_cast<int>(shadowFormat), currentMsaaSamples, supportedMsaaMask,
                  computeSupported ? "on" : "off (particles disabled)",
                  particleWorkgroupSize);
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
        log::warn("Renderer: no sampleable depth format; shadows disabled");
    }

    // Create an image + memory + view in one go (render targets only;
    // textures have their own upload path).
    GpuImage makeImage(vk::Format format, vk::Extent2D extent, vk::ImageUsageFlags usage,
                       vk::ImageAspectFlags aspect,
                       vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1,
                       std::uint32_t layers = 1, bool cube = false) {
        GpuImage result;
        result.image = vk::raii::Image(
            context.device(),
            vk::ImageCreateInfo{.flags = cube ? vk::ImageCreateFlagBits::eCubeCompatible
                                              : vk::ImageCreateFlags{},
                                .imageType = vk::ImageType::e2D,
                                .format = format,
                                .extent = {extent.width, extent.height, 1},
                                .mipLevels = 1,
                                .arrayLayers = layers,
                                .samples = samples,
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
                                    .viewType = cube ? vk::ImageViewType::eCube
                                                     : vk::ImageViewType::e2D,
                                    .format = format,
                                    .subresourceRange = {aspect, 0, 1, 0, layers}});
        return result;
    }

    static vk::SampleCountFlagBits sampleCountFlag(std::uint32_t samples) {
        switch (samples) {
        case 2: return vk::SampleCountFlagBits::e2;
        case 4: return vk::SampleCountFlagBits::e4;
        case 8: return vk::SampleCountFlagBits::e8;
        default: return vk::SampleCountFlagBits::e1;
        }
    }

    // Which MSAA sample counts this GPU can actually render the scene
    // with: device framebuffer limits intersected with the image-format
    // sample counts for the scene colour format (colour attachment) and
    // the depth format (depth attachment). Returned as the mask
    // renderMath::clampMsaaSamples consumes (bit s = s samples). A
    // format that rejects the query contributes only 1x -- MSAA off is
    // always the fallback, never a startup failure.
    std::uint32_t queryMsaaMask(vk::Format sceneColorFormat) const {
        const auto& gpu = context.physicalDevice();
        const auto limits = gpu.getProperties().limits;
        vk::SampleCountFlags supported = limits.framebufferColorSampleCounts &
                                         limits.framebufferDepthSampleCounts;
        const auto intersectFormat = [&](vk::Format format, vk::ImageUsageFlags usage) {
            try {
                const auto properties = gpu.getImageFormatProperties(
                    format, vk::ImageType::e2D, vk::ImageTiling::eOptimal, usage,
                    vk::ImageCreateFlags{});
                supported &= properties.sampleCounts;
            } catch (const vk::Error&) {
                supported &= vk::SampleCountFlagBits::e1;
            }
        };
        intersectFormat(sceneColorFormat, vk::ImageUsageFlagBits::eColorAttachment);
        intersectFormat(depthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment);
        std::uint32_t mask = 0;
        for (const std::uint32_t samples : {1u, 2u, 4u, 8u}) {
            if (supported & sampleCountFlag(samples)) mask |= 1u << samples;
        }
        return mask | (1u << 1); // 1x always works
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

    // Descriptor sets: set 0 is per-frame (one per frame in flight),
    // set 1 is per-material (six texture maps, cached by the combination
    // of texture ids). Splitting them means changing material never
    // rebinds frame data and vice versa. Set 0 carries everything the
    // passes share: binding 0 = frame uniform, 1 = directional shadow
    // map, 2 = HDR scene target, 3-6 = spot shadow maps, 7-8 = point
    // cube shadow maps, 9 = bloom result (all fragment samplers). One
    // binding per shadow slot instead of a sampler array: array
    // indexing by per-light slot would need the dynamic-indexing
    // feature, separate bindings work everywhere. Every pass binds
    // set 0; a binding a shader does not declare simply goes unread,
    // but every binding is always written (fallbacks), because a
    // statically-used descriptor must be valid even on paths the
    // uniform branch skips.
    void createDescriptorLayout() {
        std::array<vk::DescriptorSetLayoutBinding, 10> frameBindings{};
        frameBindings[0] = {.binding = 0,
                            .descriptorType = vk::DescriptorType::eUniformBuffer,
                            .descriptorCount = 1,
                            .stageFlags = vk::ShaderStageFlagBits::eVertex |
                                          vk::ShaderStageFlagBits::eFragment};
        for (std::uint32_t binding = 1; binding < frameBindings.size(); ++binding) {
            frameBindings[binding] = {
                .binding = binding,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment};
        }
        descriptorLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{
                .bindingCount = static_cast<std::uint32_t>(frameBindings.size()),
                .pBindings = frameBindings.data()});
        const std::array framePoolSizes{
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer,
                                   .descriptorCount = kFramesInFlight},
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eCombinedImageSampler,
                                   .descriptorCount = kFramesInFlight * 9},
        };
        // eFreeDescriptorSet: the per-frame sets are RAII objects whose
        // destructors call vkFreeDescriptorSets at shutdown; without
        // the flag that free is invalid (validation layer, M10).
        descriptorPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = kFramesInFlight,
                .poolSizeCount = static_cast<std::uint32_t>(framePoolSizes.size()),
                .pPoolSizes = framePoolSizes.data()});

        // Bloom source set (set 1 of the bloom pipeline layout): one
        // sampler, three sets per frame slot (bright reads the HDR
        // target, the blur passes read each other's targets).
        const vk::DescriptorSetLayoutBinding bloomBinding{
            .binding = 0,
            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eFragment};
        bloomLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{.bindingCount = 1,
                                              .pBindings = &bloomBinding});
        const vk::DescriptorPoolSize bloomPoolSize{
            .type = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = kFramesInFlight * 3};
        bloomPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = kFramesInFlight * 3,
                .poolSizeCount = 1,
                .pPoolSizes = &bloomPoolSize});
        const std::array bloomSetLayouts{*descriptorLayout, *bloomLayout};
        const vk::PushConstantRange bloomPush{
            .stageFlags = vk::ShaderStageFlagBits::eFragment,
            .offset = 0,
            .size = sizeof(glm::vec4)}; // mode + blur step (bloom.frag)
        bloomPipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{
                .setLayoutCount = static_cast<std::uint32_t>(bloomSetLayouts.size()),
                .pSetLayouts = bloomSetLayouts.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &bloomPush});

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

    // Compute + particle + instancing layouts and the compute pipeline
    // (M9). Capability is queried, not assumed: a graphics queue must
    // support compute per spec, but if the bit is absent (or the
    // workgroup limit is below the spec minimum) particle systems are
    // disabled with a log line and everything else renders normally.
    // That graceful disable is the documented fallback; a CPU particle
    // simulation was rejected because silently changing performance
    // characteristics by orders of magnitude is worse than an honest
    // "particles off on this device".
    void createComputeResources() {
        const std::uint32_t invocationLimit = context.maxComputeWorkGroupInvocations();
        computeSupported = context.computeSupported() && invocationLimit >= 32 &&
                           context.maxComputeWorkGroupCountX() > 0 &&
                           context.maxStorageBufferRange() >= 32 * 1024 &&
                           context.maintenance4Supported();
        if (context.computeSupported() && !context.maintenance4Supported()) {
            log::warn("Renderer: maintenance4 not supported; particles.comp "
                      "needs LocalSizeId, so GPU particles are disabled");
        }
        // 256 is a good occupancy/overhead balance on desktop GPUs;
        // clamp to the queried limit via specialization constant so
        // the same SPIR-V adapts (particles.comp local_size_x_id).
        particleWorkgroupSize = std::min(256u, std::max(invocationLimit, 1u));
        if (!computeSupported) {
            log::warn("Renderer: compute unavailable on this device/queue; "
                      "GPU particle systems are disabled");
        }

        const std::array computeBindings{
            vk::DescriptorSetLayoutBinding{
                .binding = 0,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute},
            vk::DescriptorSetLayoutBinding{
                .binding = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute},
            vk::DescriptorSetLayoutBinding{
                .binding = 2,
                .descriptorType = vk::DescriptorType::eUniformBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute},
        };
        computeLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{
                .bindingCount = static_cast<std::uint32_t>(computeBindings.size()),
                .pBindings = computeBindings.data()});
        const vk::DescriptorSetLayoutBinding particleRenderBinding{
            .binding = 0,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eVertex};
        particleRenderLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{.bindingCount = 1,
                                             .pBindings = &particleRenderBinding});
        const vk::DescriptorSetLayoutBinding instanceBinding{
            .binding = 0,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eVertex};
        instanceLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{.bindingCount = 1,
                                             .pBindings = &instanceBinding});

        const vk::PushConstantRange computePush{
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .offset = 0,
            .size = sizeof(ParticlePushConstants)};
        computePipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                         .pSetLayouts = &*computeLayout,
                                         .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &computePush});
        const std::array particleSetLayouts{*descriptorLayout, *particleRenderLayout};
        const vk::PushConstantRange particlePush{
            .stageFlags = vk::ShaderStageFlagBits::eVertex,
            .offset = 0,
            .size = sizeof(ParticleRenderPush)};
        particlePipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{
                .setLayoutCount = static_cast<std::uint32_t>(particleSetLayouts.size()),
                .pSetLayouts = particleSetLayouts.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &particlePush});
        // Instanced draws keep set 1 = material maps (mesh.frag is
        // reused unchanged) and add set 2 = instances (instanced.vert).
        const std::array instancedSetLayouts{*descriptorLayout, *materialLayout,
                                             *instanceLayout};
        const vk::PushConstantRange instancedPush{
            .stageFlags = vk::ShaderStageFlagBits::eVertex |
                          vk::ShaderStageFlagBits::eFragment,
            .offset = 0,
            .size = sizeof(PushConstants)};
        instancedPipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{
                .setLayoutCount = static_cast<std::uint32_t>(instancedSetLayouts.size()),
                .pSetLayouts = instancedSetLayouts.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &instancedPush});

        // Pools for particle-system descriptor sets. Systems are
        // created/destroyed as scenes change, hence eFreeDescriptorSet.
        // 64 systems is far beyond Nebula's scale; exhaustion logs and
        // skips the system (prepareParticles).
        const std::array computePoolSizes{
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBuffer,
                                   .descriptorCount = 128 * 2},
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer,
                                   .descriptorCount = 128},
        };
        computePool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = 128,
                .poolSizeCount = static_cast<std::uint32_t>(computePoolSizes.size()),
                .pPoolSizes = computePoolSizes.data()});
        const vk::DescriptorPoolSize particleRenderPoolSize{
            .type = vk::DescriptorType::eStorageBuffer, .descriptorCount = 64};
        particleRenderPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = 64,
                .poolSizeCount = 1,
                .pPoolSizes = &particleRenderPoolSize});

        // N-body compute layout: in/out storage buffers, parameters in
        // push constants (no uniform buffer needed).
        const std::array nbodyBindings{
            vk::DescriptorSetLayoutBinding{
                .binding = 0,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute},
            vk::DescriptorSetLayoutBinding{
                .binding = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute},
        };
        nbodyComputeLayout = vk::raii::DescriptorSetLayout(
            context.device(),
            vk::DescriptorSetLayoutCreateInfo{
                .bindingCount = static_cast<std::uint32_t>(nbodyBindings.size()),
                .pBindings = nbodyBindings.data()});
        const vk::PushConstantRange nbodyPush{
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .offset = 0,
            .size = sizeof(NBodyPushConstants)};
        nbodyPipelineLayout = vk::raii::PipelineLayout(
            context.device(),
            vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                         .pSetLayouts = &*nbodyComputeLayout,
                                         .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &nbodyPush});
        const vk::DescriptorPoolSize nbodyPoolSize{
            .type = vk::DescriptorType::eStorageBuffer, .descriptorCount = 128};
        nbodyPool = vk::raii::DescriptorPool(
            context.device(),
            vk::DescriptorPoolCreateInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = 64,
                .poolSizeCount = 1,
                .pPoolSizes = &nbodyPoolSize});
        // The N-body kernel's shared tile is a compile-time 256, so it
        // needs a 256-invocation workgroup (particles adapt instead).
        nbodySupported = computeSupported && invocationLimit >= 256;
        if (computeSupported && !nbodySupported) {
            log::warn("Renderer: maxComputeWorkGroupInvocations {} < 256; "
                      "GPU N-body disabled (particles still available)",
                      invocationLimit);
        }

        if (!computeSupported) return;
        const auto computeModule = shaderModule(kParticlesCompSpv, sizeof(kParticlesCompSpv));
        const vk::SpecializationMapEntry workgroupEntry{
            .constantID = 0, .offset = 0, .size = sizeof(std::uint32_t)};
        const vk::SpecializationInfo specialization{
            .mapEntryCount = 1,
            .pMapEntries = &workgroupEntry,
            .dataSize = sizeof(particleWorkgroupSize),
            .pData = &particleWorkgroupSize};
        particleComputePipeline = vk::raii::Pipeline(
            context.device(), nullptr,
            vk::ComputePipelineCreateInfo{
                .stage = vk::PipelineShaderStageCreateInfo{
                    .stage = vk::ShaderStageFlagBits::eCompute,
                    .module = *computeModule,
                    .pName = "main",
                    .pSpecializationInfo = &specialization},
                .layout = *computePipelineLayout});
        if (nbodySupported) {
            const auto nbodyModule = shaderModule(kNBodyCompSpv, sizeof(kNBodyCompSpv));
            nbodyComputePipeline = vk::raii::Pipeline(
                context.device(), nullptr,
                vk::ComputePipelineCreateInfo{
                    .stage = vk::PipelineShaderStageCreateInfo{
                        .stage = vk::ShaderStageFlagBits::eCompute,
                        .module = *nbodyModule,
                        .pName = "main"},
                    .layout = *nbodyPipelineLayout});
        }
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
        // Cube shadow maps: clamp-to-edge (a cube direction is never
        // "outside", so the white-border trick does not apply; PCF taps
        // crossing a face edge sample the neighbouring face).
        cubeShadowSampler = vk::raii::Sampler(
            context.device(),
            vk::SamplerCreateInfo{
                .magFilter = shadowFilter,
                .minFilter = shadowFilter,
                .mipmapMode = vk::SamplerMipmapMode::eNearest,
                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                .maxLod = 0.0f,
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
                                            bool depthWrite, vk::CullModeFlags cull,
                                            const std::uint32_t* vertexCode = kMeshVertSpv,
                                            std::size_t vertexBytes = sizeof(kMeshVertSpv),
                                            vk::PipelineLayout layout = nullptr,
                                            std::uint32_t samples = 1) {
        const auto vertexModule = shaderModule(vertexCode, vertexBytes);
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
        const vk::PipelineMultisampleStateCreateInfo multisample{
            .rasterizationSamples = sampleCountFlag(samples)};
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
                .layout = layout ? layout : *pipelineLayout});
    }

    // Particle billboard pipeline (M9): no vertex input (corners from
    // gl_VertexIndex, particles from the storage buffer), depth-tested
    // against opaque geometry but never writing depth, blended into
    // the HDR target. Additive for glow, alpha for smoke; both are
    // unsorted (see ParticleBlendMode).
    vk::raii::Pipeline makeParticlePipeline(vk::Format colorFormat, bool additive,
                                            std::uint32_t samples = 1) {
        const auto vertexModule = shaderModule(kParticlesVertSpv, sizeof(kParticlesVertSpv));
        const auto fragmentModule =
            shaderModule(kParticlesFragSpv, sizeof(kParticlesFragSpv));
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
        const vk::PipelineMultisampleStateCreateInfo multisample{
            .rasterizationSamples = sampleCountFlag(samples)};
        const vk::PipelineDepthStencilStateCreateInfo depth{
            .depthTestEnable = vk::True,
            .depthWriteEnable = vk::False,
            .depthCompareOp = vk::CompareOp::eLess};
        const vk::PipelineColorBlendAttachmentState blendAttachment{
            .blendEnable = vk::True,
            .srcColorBlendFactor = vk::BlendFactor::eSrcAlpha,
            .dstColorBlendFactor =
                additive ? vk::BlendFactor::eOne : vk::BlendFactor::eOneMinusSrcAlpha,
            .colorBlendOp = vk::BlendOp::eAdd,
            .srcAlphaBlendFactor = vk::BlendFactor::eOne,
            .dstAlphaBlendFactor =
                additive ? vk::BlendFactor::eOne : vk::BlendFactor::eOneMinusSrcAlpha,
            .alphaBlendOp = vk::BlendOp::eAdd,
            .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA};
        const vk::PipelineColorBlendStateCreateInfo blending{
            .attachmentCount = 1, .pAttachments = &blendAttachment};
        const std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        const vk::PipelineDynamicStateCreateInfo dynamic{
            .dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size()),
            .pDynamicStates = dynamicStates.data()};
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
                .layout = *particlePipelineLayout});
    }

    // Fullscreen-triangle pipeline (sky, tone mapping): no vertex input,
    // no culling, no blending, depth test/write off. depthFormat is the
    // depth attachment format of the rendering instance it draws in
    // (eUndefined when there is none, as in the tone-map pass); dynamic
    // rendering requires the pipeline to declare it even when unused.
    vk::raii::Pipeline makeFullscreenPipeline(const std::uint32_t* fragmentCode,
                                              std::size_t fragmentBytes,
                                              vk::Format colorFormat,
                                              vk::Format depthAttachmentFormat,
                                              std::uint32_t samples = 1,
                                              vk::PipelineLayout layout = nullptr) {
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
        const vk::PipelineMultisampleStateCreateInfo multisample{
            .rasterizationSamples = sampleCountFlag(samples)};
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
                .layout = layout ? layout : *pipelineLayout});
    }

    // Depth-only shadow pipeline: vertex shader only, no colour
    // attachments, back-face culling with the same negative-viewport
    // winding convention as the mesh pass. Hardware depth bias stays off;
    // bias lives in the sampling shader (depth + normal bias), where the
    // light angle is known. Blend casters are excluded by the draw list
    // and Mask casters render solid (see castsShadow), which is why no
    // fragment shader is needed here yet.
    vk::raii::Pipeline makeShadowPipeline(
        const std::uint32_t* vertexCode = kShadowVertSpv,
        std::size_t vertexBytes = sizeof(kShadowVertSpv),
        vk::PipelineLayout layout = nullptr,
        vk::FrontFace frontFace = vk::FrontFace::eCounterClockwise) {
        const auto vertexModule = shaderModule(vertexCode, vertexBytes);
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
            .frontFace = frontFace,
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
                .layout = layout ? layout : *pipelineLayout});
    }

    // colorFormat is the FINAL target format (swapchain / editor viewport,
    // normally sRGB). Mesh + sky + particle pipelines render into the HDR
    // scene pass, so they take sceneFormat and the MSAA sample count;
    // tone-map writes the final image (colorFormat, 1x), bloom works on
    // the resolved HDR target (sceneFormat, 1x), shadow passes are
    // depth-only 1x. Rebuilt when the swapchain format changes or the
    // requested MSAA count changes -- both are resize-style events whose
    // callers waitIdle first, because destroying pipelines that
    // in-flight command buffers reference is not allowed.
    void createPipelines(vk::Format colorFormat, std::uint32_t samples) {
        pipelineFormat = colorFormat;
        sceneFormat = hdrEnabled ? vk::Format::eR16G16B16A16Sfloat : colorFormat;
        currentMsaaSamples = samples;
        supportedMsaaMask = queryMsaaMask(sceneFormat);
        const auto scene = [&](vk::PrimitiveTopology topology, vk::PolygonMode polygon,
                               bool blend, bool depthWrite, vk::CullModeFlags cull,
                               const std::uint32_t* vertexCode = kMeshVertSpv,
                               std::size_t vertexBytes = sizeof(kMeshVertSpv),
                               vk::PipelineLayout layout = nullptr) {
            return makePipeline(sceneFormat, topology, polygon, blend, depthWrite, cull,
                                vertexCode, vertexBytes, layout, samples);
        };
        opaquePipeline = scene(vk::PrimitiveTopology::eTriangleList,
                               vk::PolygonMode::eFill, false, true,
                               vk::CullModeFlagBits::eBack);
        // Double-sided opaque/mask materials (glTF doubleSided: foliage,
        // cloth, thin shells): identical to opaque except back faces are
        // rasterised instead of culled; mesh.frag flips their normals.
        // Blend materials need no variant -- the transparent pipeline
        // already culls nothing.
        opaqueDoubleSidedPipeline = scene(
            vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eFill, false, true,
            vk::CullModeFlagBits::eNone);
        transparentPipeline = scene(vk::PrimitiveTopology::eTriangleList,
                                    vk::PolygonMode::eFill, true, false,
                                    vk::CullModeFlagBits::eNone);
        if (context.fillModeNonSolid()) {
            wireframePipeline = scene(vk::PrimitiveTopology::eTriangleList,
                                      vk::PolygonMode::eLine, false, true,
                                      vk::CullModeFlagBits::eNone);
        } else {
            log::warn("GPU does not support wireframe polygon mode; wireframe view disabled");
            wireframePipeline = nullptr;
        }
        linePipeline = scene(vk::PrimitiveTopology::eLineList, vk::PolygonMode::eFill,
                             true, false, vk::CullModeFlagBits::eNone);
        skyPipeline = makeFullscreenPipeline(kSkyFragSpv, sizeof(kSkyFragSpv), sceneFormat,
                                             depthFormat, samples);
        tonemapPipeline = makeFullscreenPipeline(kTonemapFragSpv, sizeof(kTonemapFragSpv),
                                                 colorFormat, vk::Format::eUndefined);
        bloomPipeline = makeFullscreenPipeline(kBloomFragSpv, sizeof(kBloomFragSpv),
                                               sceneFormat, vk::Format::eUndefined, 1,
                                               *bloomPipelineLayout);
        shadowPipeline = shadowFormat != vk::Format::eUndefined
                             ? makeShadowPipeline()
                             : vk::raii::Pipeline{nullptr};
        // Cube-face variants (M10): samplerCube's face orientation is
        // mirrored in Y relative to Nebula's negative-viewport mesh
        // pass, so point-shadow faces render with a positive-height
        // viewport instead -- which flips framebuffer winding, hence
        // clockwise front faces here. See recordShadowInstance.
        shadowCubePipeline =
            shadowFormat != vk::Format::eUndefined
                ? makeShadowPipeline(kShadowVertSpv, sizeof(kShadowVertSpv), nullptr,
                                     vk::FrontFace::eClockwise)
                : vk::raii::Pipeline{nullptr};
        // M9 pipelines. Particle billboards render into the HDR scene
        // pass like meshes (sceneFormat + MSAA), so they tone-map with
        // the rest of the frame in both the sandbox and the editor
        // viewport. Instanced variants reuse mesh.frag with
        // instanced.vert and the three-set layout.
        particleAdditivePipeline = makeParticlePipeline(sceneFormat, true, samples);
        particleAlphaPipeline = makeParticlePipeline(sceneFormat, false, samples);
        instancedOpaquePipeline = scene(
            vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eFill, false, true,
            vk::CullModeFlagBits::eBack, kInstancedVertSpv, sizeof(kInstancedVertSpv),
            *instancedPipelineLayout);
        instancedDoubleSidedPipeline = scene(
            vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eFill, false, true,
            vk::CullModeFlagBits::eNone, kInstancedVertSpv, sizeof(kInstancedVertSpv),
            *instancedPipelineLayout);
        instancedTransparentPipeline = scene(
            vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eFill, true, false,
            vk::CullModeFlagBits::eNone, kInstancedVertSpv, sizeof(kInstancedVertSpv),
            *instancedPipelineLayout);
        instancedLinePipeline = scene(
            vk::PrimitiveTopology::eLineList, vk::PolygonMode::eFill, true, false,
            vk::CullModeFlagBits::eNone, kInstancedVertSpv, sizeof(kInstancedVertSpv),
            *instancedPipelineLayout);
        instancedWireframePipeline =
            context.fillModeNonSolid()
                ? scene(vk::PrimitiveTopology::eTriangleList, vk::PolygonMode::eLine,
                        false, true, vk::CullModeFlagBits::eNone, kInstancedVertSpv,
                        sizeof(kInstancedVertSpv), *instancedPipelineLayout)
                : vk::raii::Pipeline{nullptr};
        shadowInstancedPipeline =
            shadowFormat != vk::Format::eUndefined
                ? makeShadowPipeline(kShadowInstancedVertSpv,
                                     sizeof(kShadowInstancedVertSpv),
                                     *instancedPipelineLayout)
                : vk::raii::Pipeline{nullptr};
        shadowCubeInstancedPipeline =
            shadowFormat != vk::Format::eUndefined
                ? makeShadowPipeline(kShadowInstancedVertSpv,
                                     sizeof(kShadowInstancedVertSpv),
                                     *instancedPipelineLayout,
                                     vk::FrontFace::eClockwise)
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
        const bool replacingExisting = it != meshCache.end();
        if (replacingExisting) {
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
        // A version bump that reaches here (count changed, or the ring
        // could not fit it) pays the synchronous staging upload: submit
        // + fence wait per mesh. Time it into the same accumulator the
        // streaming path uses, so stats.dynamicUploadCpuMs compares
        // the two paths honestly.
        const bool replacing = replacingExisting;
        const auto uploadStart = std::chrono::steady_clock::now();
        gpu.vertices = upload(mesh->vertices.data(), mesh->vertices.size() * sizeof(Vertex),
                              vk::BufferUsageFlagBits::eVertexBuffer);
        if (!mesh->indices.empty()) {
            gpu.indices = upload(mesh->indices.data(),
                                 mesh->indices.size() * sizeof(std::uint32_t),
                                 vk::BufferUsageFlagBits::eIndexBuffer);
        }
        if (replacing) {
            frameDynamicUploadMs += std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - uploadStart)
                                        .count();
            ++frameDynamicUploads;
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
            // Emissive fallback is white, not black (M10): the
            // emissive colour x intensity is the light source and the
            // map only modulates it, so an emissive material without
            // a map (the common case, and every .nebula scene file)
            // glows as authored instead of rendering black.
            material.emissiveMap ? &material.emissiveMap : &fallbackWhite,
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

    // --- Shadow maps + HDR/MSAA/bloom targets (M5 + M10) -------------------
    // Shadow maps are shared by both frames in flight: submissions on the
    // single queue execute in order, and the layout barriers in
    // recordShadowPasses order each frame's shadow writes after the
    // previous frame's sampling, so sharing cannot race. (Per-frame
    // copies would only multiply the memory.) Recreating one is a
    // resize-style event: the caller waitIdles first, then descriptors
    // for both frame slots are rewritten here.
    vk::ImageView fallbackWhiteView() { return *gpuTexture(fallbackWhite).view; }

    void bindFrameSampler(std::uint32_t binding, vk::Sampler samplerHandle,
                          vk::ImageView view) {
        for (auto& frame : frames) {
            const vk::DescriptorImageInfo imageInfo{
                .sampler = samplerHandle,
                .imageView = view,
                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
            context.device().updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                       .dstBinding = binding,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eCombinedImageSampler,
                                       .pImageInfo = &imageInfo},
                nullptr);
        }
    }

    void bindShadowDescriptor(vk::ImageView view) {
        bindFrameSampler(1, *shadowSampler, view);
    }
    void bindSpotShadowDescriptor(int slot, vk::ImageView view) {
        bindFrameSampler(static_cast<std::uint32_t>(3 + slot), *shadowSampler, view);
    }
    void bindPointShadowDescriptor(int slot, vk::ImageView view) {
        bindFrameSampler(static_cast<std::uint32_t>(7 + slot), *cubeShadowSampler, view);
    }
    void bindBloomDescriptor(Frame& frame, vk::ImageView view) {
        const vk::DescriptorImageInfo imageInfo{
            .sampler = *hdrSampler,
            .imageView = view,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
        context.device().updateDescriptorSets(
            vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                   .dstBinding = 9,
                                   .descriptorCount = 1,
                                   .descriptorType =
                                       vk::DescriptorType::eCombinedImageSampler,
                                   .pImageInfo = &imageInfo},
            nullptr);
    }

    // 1x1 white cube bound to the point-shadow bindings when shadows
    // are unavailable, so the samplerCube descriptors are always valid.
    // Transitioned to shader-read once here; never sampled in anger
    // (shadowSlots stay 0 when there is no shadow format).
    void createFallbackCube() {
        fallbackCube = makeImage(vk::Format::eR8G8B8A8Unorm, {1, 1},
                                 vk::ImageUsageFlagBits::eSampled,
                                 vk::ImageAspectFlagBits::eColor,
                                 vk::SampleCountFlagBits::e1, 6, true);
        runOnce([&](const vk::raii::CommandBuffer& commands) {
            transition(commands, *fallbackCube.image, vk::ImageLayout::eUndefined,
                       vk::ImageLayout::eShaderReadOnlyOptimal,
                       vk::PipelineStageFlagBits2::eTopOfPipe,
                       vk::AccessFlagBits2::eNone,
                       vk::PipelineStageFlagBits2::eFragmentShader,
                       vk::AccessFlagBits2::eShaderSampledRead,
                       vk::ImageAspectFlagBits::eColor, 1, 6);
        });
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
        log::info("Renderer: directional shadow map {}x{} (format {})", size, size,
                  static_cast<int>(shadowFormat));
    }

    void createSpotShadowMap(int slot, std::uint32_t size) {
        SpotShadowMap& map = spotShadowMaps[static_cast<std::size_t>(slot)];
        map = SpotShadowMap{};
        map.image = makeImage(shadowFormat, {size, size},
                              vk::ImageUsageFlagBits::eDepthStencilAttachment |
                                  vk::ImageUsageFlagBits::eSampled,
                              vk::ImageAspectFlagBits::eDepth);
        map.size = size;
        map.layout = vk::ImageLayout::eUndefined;
        bindSpotShadowDescriptor(slot, *map.image.view);
        log::info("Renderer: spot shadow map {} {}x{}", slot, size, size);
    }

    void createPointShadowMap(int slot, std::uint32_t size) {
        PointShadowMap& map = pointShadowMaps[static_cast<std::size_t>(slot)];
        map = PointShadowMap{};
        map.cube = makeImage(shadowFormat, {size, size},
                             vk::ImageUsageFlagBits::eDepthStencilAttachment |
                                 vk::ImageUsageFlagBits::eSampled,
                             vk::ImageAspectFlagBits::eDepth,
                             vk::SampleCountFlagBits::e1, 6, true);
        // One 2D view per face for rendering; the cube view (in
        // map.cube.view) is what mesh.frag samples.
        for (std::uint32_t face = 0; face < 6; ++face) {
            map.faceViews[face] = vk::raii::ImageView(
                context.device(),
                vk::ImageViewCreateInfo{.image = *map.cube.image,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = shadowFormat,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eDepth,
                                                             0, 1, face, 1}});
        }
        map.size = size;
        map.layout = vk::ImageLayout::eUndefined;
        bindPointShadowDescriptor(slot, *map.cube.view);
        log::info("Renderer: point shadow cube {} {}x{}x6", slot, size, size);
    }

    std::uint32_t clampShadowMapSize(int requested) const {
        const std::uint32_t maxDimension =
            context.physicalDevice().getProperties().limits.maxImageDimension2D;
        return std::clamp<std::uint32_t>(
            static_cast<std::uint32_t>(std::max(requested, 0)), 128u,
            std::min(8192u, maxDimension));
    }

    // Make this frame slot's HDR target match the extent being rendered.
    // Called from recordScene, after the slot's fence signalled, so
    // destroying the old image cannot race the GPU; the other slot has its
    // own target. Also (re)writes descriptor binding 2 and the bloom
    // bright-pass source set for this slot.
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
        const std::array writes{
            vk::WriteDescriptorSet{.dstSet = *frame.descriptors,
                                   .dstBinding = 2,
                                   .descriptorCount = 1,
                                   .descriptorType =
                                       vk::DescriptorType::eCombinedImageSampler,
                                   .pImageInfo = &imageInfo},
            vk::WriteDescriptorSet{.dstSet = *frame.bloomBrightSet,
                                   .dstBinding = 0,
                                   .descriptorCount = 1,
                                   .descriptorType =
                                       vk::DescriptorType::eCombinedImageSampler,
                                   .pImageInfo = &imageInfo},
        };
        context.device().updateDescriptorSets(writes, nullptr);
        log::debug("Renderer: HDR target {}x{} (format {})", extent.width, extent.height,
                   static_cast<int>(sceneFormat));
    }

    // Multisampled colour+depth pair for this slot (MSAA on only). Same
    // lifetime rules as the HDR target. The colour image needs no
    // sampled usage: it is resolved into the HDR target inside the
    // scene rendering instance and never read by a shader.
    void ensureMsaaTargets(Frame& frame, vk::Extent2D extent, std::uint32_t samples) {
        if (*frame.msaaColor.image && frame.msaaExtent == extent &&
            frame.msaaFormat == sceneFormat && frame.msaaSamples == samples)
            return;
        frame.msaaColor = GpuImage{};
        frame.msaaDepth = GpuImage{};
        frame.msaaColor = makeImage(sceneFormat, extent,
                                    vk::ImageUsageFlagBits::eColorAttachment,
                                    vk::ImageAspectFlagBits::eColor,
                                    sampleCountFlag(samples));
        frame.msaaDepth = makeImage(depthFormat, extent,
                                    vk::ImageUsageFlagBits::eDepthStencilAttachment,
                                    vk::ImageAspectFlagBits::eDepth,
                                    sampleCountFlag(samples));
        frame.msaaExtent = extent;
        frame.msaaFormat = sceneFormat;
        frame.msaaSamples = samples;
        frame.msaaColorLayout = vk::ImageLayout::eUndefined;
        frame.msaaDepthLayout = vk::ImageLayout::eUndefined;
        log::debug("Renderer: MSAA targets {}x{} {}x", extent.width, extent.height, samples);
    }

    // Half-resolution bloom ping-pong pair for this slot. Also rewrites
    // the blur source sets and the tone-map bloom binding (set 0
    // binding 9) for this slot. Same lifetime rules as the HDR target.
    void ensureBloomTargets(Frame& frame, vk::Extent2D extent) {
        const vk::Extent2D half{std::max(extent.width / 2, 1u),
                                std::max(extent.height / 2, 1u)};
        if (*frame.bloom[0].image && frame.bloomExtent == half &&
            frame.bloomFormat == sceneFormat)
            return;
        for (std::size_t i = 0; i < frame.bloom.size(); ++i) {
            frame.bloom[i] = GpuImage{};
            frame.bloom[i] = makeImage(sceneFormat, half,
                                       vk::ImageUsageFlagBits::eColorAttachment |
                                           vk::ImageUsageFlagBits::eSampled,
                                       vk::ImageAspectFlagBits::eColor);
            frame.bloomLayout[i] = vk::ImageLayout::eUndefined;
        }
        frame.bloomExtent = half;
        frame.bloomFormat = sceneFormat;
        for (std::size_t i = 0; i < frame.bloom.size(); ++i) {
            const vk::DescriptorImageInfo imageInfo{
                .sampler = *hdrSampler,
                .imageView = *frame.bloom[i].view,
                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
            context.device().updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *frame.bloomBlurSets[i],
                                       .dstBinding = 0,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eCombinedImageSampler,
                                       .pImageInfo = &imageInfo},
                nullptr);
        }
        bindBloomDescriptor(frame, *frame.bloom[0].view);
        log::debug("Renderer: bloom targets {}x{}", half.width, half.height);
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
            if (swapchain->format() != pipelineFormat) createPipelines(swapchain->format(), currentMsaaSamples);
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

    // Decide this frame's shadow passes (M10): slot assignment is pure
    // maths (renderMath::assignShadowSlots -- first castShadow lights
    // in scene order per type, caps 1 directional / 4 spot / 2 point);
    // here each winning light gets its shadow camera and, if its map
    // size changed, a recreated map. The directional camera auto-fits
    // the world AABB of everything that can cast or receive (opaque +
    // transparent triangle meshes, helpers excluded) unless the
    // light's shadowExtent overrides the half-extent; spot/point
    // cameras derive from position/direction/cone/range. Runs in
    // writeUniform, i.e. after the frame fence signalled; a size
    // change recreates the map with a waitIdle (resize-style, never
    // per frame unless the size really keeps changing).
    void planShadows(const FrameData& data, std::size_t lightCount) {
        shadowPlan = {};
        if (shadowFormat == vk::Format::eUndefined) return; // logged at startup
        shadowPlan.assignment = renderMath::assignShadowSlots(
            std::span<const Light>{data.lights.data(), lightCount});
        if (shadowPlan.assignment.dropped > 0 && !warnedExtraShadowLight) {
            warnedExtraShadowLight = true;
            log::warn("Renderer: {} shadow-casting light(s) exceed the shadow slot "
                      "caps ({} directional / {} spot / {} point, first in scene "
                      "order win); the rest are lit but unshadowed",
                      shadowPlan.assignment.dropped, kMaxDirectionalShadowLights,
                      kMaxSpotShadowLights, kMaxPointShadowLights);
        }
        for (std::size_t i = 0; i < lightCount; ++i) {
            const int code = shadowPlan.assignment.code[i];
            if (code == 0) continue;
            const Light& light = data.lights[i];
            const std::uint32_t size = clampShadowMapSize(light.shadowMapSize);
            if (code == 1) {
                if (size != shadowMapSizeCurrent) {
                    context.device().waitIdle(); // both slots sample the old map
                    createShadowMap(size);
                }
                glm::vec3 boundsMin{std::numeric_limits<float>::max()};
                glm::vec3 boundsMax{-std::numeric_limits<float>::max()};
                bool anyBounds = false;
                for (const DrawItem& item : data.items) {
                    if (!item.mesh || item.mesh->vertices.empty() ||
                        item.mesh->topology != Topology::TriangleList ||
                        item.material.unlit) {
                        continue;
                    }
                    const Bounds bounds = item.mesh->bounds();
                    for (int corner = 0; corner < 8; ++corner) {
                        const glm::vec3 local{(corner & 1) ? bounds.max.x : bounds.min.x,
                                              (corner & 2) ? bounds.max.y : bounds.min.y,
                                              (corner & 4) ? bounds.max.z : bounds.min.z};
                        const glm::vec3 world =
                            glm::vec3{item.model * glm::vec4{local, 1.0f}};
                        boundsMin = glm::min(boundsMin, world);
                        boundsMax = glm::max(boundsMax, world);
                    }
                    anyBounds = true;
                }
                // Instanced fields contribute their bounds sphere (the
                // same one frustum culling uses).
                for (const InstancedDrawItem& item : data.instancedItems) {
                    if (!item.castShadow || !item.mesh || item.mesh->vertices.empty() ||
                        item.material.isTransparent() || item.material.unlit) {
                        continue;
                    }
                    boundsMin = glm::min(boundsMin,
                                         item.boundsCenter - glm::vec3{item.boundsRadius});
                    boundsMax = glm::max(boundsMax,
                                         item.boundsCenter + glm::vec3{item.boundsRadius});
                    anyBounds = true;
                }
                if (!anyBounds) {
                    boundsMin = {-5.0f, -5.0f, -5.0f};
                    boundsMax = {5.0f, 5.0f, 5.0f};
                }
                // Small pad so casters on the bounds face do not sit
                // exactly on the shadow camera's near plane.
                boundsMin -= glm::vec3{0.05f};
                boundsMax += glm::vec3{0.05f};
                const auto camera = renderMath::fitDirectionalShadowCamera(
                    light.direction, boundsMin, boundsMax, light.shadowExtent);
                shadowPlan.directionalActive = true;
                shadowPlan.directionalLight = static_cast<int>(i);
                shadowPlan.directionalViewProjection = camera.viewProjection;
                shadowPlan.directionalSize = size;
            } else if (code >= 2 && code <= 5) {
                const int slot = code - 2;
                if (size != spotShadowMaps[static_cast<std::size_t>(slot)].size) {
                    context.device().waitIdle();
                    createSpotShadowMap(slot, size);
                }
                const auto camera = renderMath::fitSpotShadowCamera(
                    light.position, light.direction, light.outerAngleDegrees,
                    light.range);
                SpotShadowPlan& plan = shadowPlan.spot[static_cast<std::size_t>(slot)];
                plan.active = true;
                plan.lightIndex = static_cast<int>(i);
                plan.viewProjection = camera.viewProjection;
                plan.size = size;
            } else { // point cube slot
                const int slot = code - 6;
                if (size != pointShadowMaps[static_cast<std::size_t>(slot)].size) {
                    context.device().waitIdle();
                    createPointShadowMap(slot, size);
                }
                const auto camera =
                    renderMath::fitPointShadowCamera(light.position, light.range);
                PointShadowPlan& plan = shadowPlan.point[static_cast<std::size_t>(slot)];
                plan.active = true;
                plan.lightIndex = static_cast<int>(i);
                plan.viewProjection = camera.viewProjection;
                plan.size = size;
                plan.nearPlane = camera.nearPlane;
                plan.farPlane = camera.farPlane;
            }
        }
    }

    // Decide this frame's post chain (M10): sanitise the authored
    // settings, clamp MSAA to queried support, and recreate the scene
    // pipelines if the sample count changed (waitIdle, resize-style --
    // pipelines in flight must not be destroyed). Bloom runs when
    // enabled with non-zero intensity; recordScene does the passes.
    void planPost(const FrameData& data) {
        framePost = data.post.sanitized();
        const std::uint32_t samples = static_cast<std::uint32_t>(
            renderMath::clampMsaaSamples(framePost.msaaSamples, supportedMsaaMask));
        if (samples != static_cast<std::uint32_t>(framePost.msaaSamples) &&
            !warnedMsaaClamp) {
            warnedMsaaClamp = true;
            log::warn("Renderer: MSAA {}x requested but this GPU/format supports "
                      "at most {}x here; using {}x",
                      framePost.msaaSamples, samples, samples);
        }
        if (samples != currentMsaaSamples) {
            context.device().waitIdle(); // scene pipelines may be in flight
            createPipelines(pipelineFormat, samples);
            log::info("Renderer: MSAA {}x", samples);
        }
        frameBloomActive = framePost.bloomEnabled && framePost.bloomIntensity > 0.0f;
    }

    void writeUniform(Frame& frame, const FrameData& data) {
        const std::size_t count = std::min(data.lights.size(), FrameData::kMaxLights);
        planShadows(data, count);
        planPost(data);

        FrameUniform uniform;
        uniform.view = data.view;
        uniform.projection = data.projection;
        uniform.invViewProjection = glm::inverse(data.projection * data.view);
        uniform.shadowViewProjection = shadowPlan.directionalActive
                                           ? shadowPlan.directionalViewProjection
                                           : glm::mat4{1.0f};
        uniform.cameraPosition = {data.cameraPosition, 1.0f};
        uniform.ambient = {data.ambientLight, 1.0f};
        uniform.fog = {data.fogColor, data.fogDensity};
        uniform.lightCount = {static_cast<int>(count),
                              shadowPlan.directionalActive
                                  ? shadowPlan.directionalLight
                                  : -1,
                              data.environment.skyEnabled ? 1 : 0,
                              static_cast<int>(framePost.toneMapping)};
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
        const auto shadowParamsFor = [](const Light& light, std::uint32_t size) {
            return glm::vec4{light.shadowBias, light.shadowNormalBias,
                             std::max(light.shadowFilterRadius, 0.0f),
                             1.0f / static_cast<float>(std::max(size, 1u))};
        };
        if (shadowPlan.directionalActive) {
            const Light& light =
                data.lights[static_cast<std::size_t>(shadowPlan.directionalLight)];
            uniform.shadowParams = shadowParamsFor(light, shadowPlan.directionalSize);
        }
        for (int slot = 0; slot < kMaxSpotShadowLights; ++slot) {
            const SpotShadowPlan& plan = shadowPlan.spot[static_cast<std::size_t>(slot)];
            uniform.spotShadowViewProjection[static_cast<std::size_t>(slot)] =
                plan.active ? plan.viewProjection : glm::mat4{1.0f};
            if (plan.active) {
                uniform.spotShadowParams[static_cast<std::size_t>(slot)] = shadowParamsFor(
                    data.lights[static_cast<std::size_t>(plan.lightIndex)], plan.size);
            }
        }
        for (int slot = 0; slot < kMaxPointShadowLights; ++slot) {
            const PointShadowPlan& plan = shadowPlan.point[static_cast<std::size_t>(slot)];
            if (plan.active) {
                uniform.pointShadowParams[static_cast<std::size_t>(slot)] =
                    shadowParamsFor(
                        data.lights[static_cast<std::size_t>(plan.lightIndex)], plan.size);
                uniform.pointShadowRange[static_cast<std::size_t>(slot)] = {
                    plan.nearPlane, plan.farPlane, 0.0f, 0.0f};
            }
        }
        for (std::size_t i = 0; i < count; ++i)
            uniform.shadowSlots[i / 4][static_cast<int>(i % 4)] =
                shadowPlan.assignment.code[i];
        uniform.bloomParams = {framePost.bloomThreshold, framePost.bloomSoftKnee,
                               framePost.bloomIntensity,
                               frameBloomActive ? 1.0f : 0.0f};
        // The final image is normally sRGB-format, so the tone-map shader
        // writes linear values and hardware encodes. Only a UNORM surface
        // needs the shader-side gamma fallback.
        const bool outputSrgb = pipelineFormat == vk::Format::eB8G8R8A8Srgb ||
                                pipelineFormat == vk::Format::eR8G8B8A8Srgb;
        uniform.postParams = {framePost.exposure, outputSrgb ? 1.0f : 0.0f, 0.0f, 0.0f};
        std::memcpy(frame.uniformMapped, &uniform, sizeof(uniform));
    }

    // Draw every shadow caster once, from one shadow camera. The caller
    // has begun the depth-only rendering instance, set the viewport and
    // bound set 0. The shadow camera travels in push constants
    // (ShadowPushConstants), so this one path serves the directional
    // map, each spot slot and all six point-cube faces.
    void drawShadowCasters(Frame& frame, const FrameData& data,
                           const glm::mat4& viewProjection, bool cubeFace = false) {
        const auto& commands = frame.commands;
        commands.bindPipeline(vk::PipelineBindPoint::eGraphics,
                              cubeFace ? *shadowCubePipeline : *shadowPipeline);
        for (const DrawItem& item : data.items) {
            if (!castsShadow(item)) continue;
            const GpuMesh& gpu = gpuMesh(item.mesh); // uploaded in prepareUploads
            const ShadowPushConstants push{.model = item.model,
                                           .shadowViewProjection = viewProjection};
            commands.pushConstants<ShadowPushConstants>(
                *pipelineLayout,
                vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
                push);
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
        // Instanced casters: one draw per field, same depth-only
        // pipeline shape with the instance storage buffer at set 2.
        // Camera-culled fields still cast (prepared.culled is ignored
        // here): a field outside the frustum can throw a shadow in.
        if (*(cubeFace ? shadowCubeInstancedPipeline : shadowInstancedPipeline)) {
            for (const PreparedInstanced& prepared : preparedInstanced) {
                const InstancedDrawItem& item = *prepared.item;
                if (!item.castShadow || item.material.isTransparent() ||
                    item.material.unlit ||
                    item.mesh->topology != Topology::TriangleList) {
                    continue;
                }
                const GpuMesh& gpu = gpuMesh(item.mesh);
                commands.bindPipeline(
                    vk::PipelineBindPoint::eGraphics,
                    cubeFace ? *shadowCubeInstancedPipeline : *shadowInstancedPipeline);
                const std::array sets{materialSet(item.material), prepared.instanceSet};
                commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                            *instancedPipelineLayout, 1, sets, nullptr);
                const ShadowPushConstants push{.model = glm::mat4{1.0f},
                                               .shadowViewProjection = viewProjection};
                commands.pushConstants<ShadowPushConstants>(
                    *instancedPipelineLayout,
                    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
                    0, push);
                commands.bindVertexBuffers(0, *gpu.vertices.buffer, vk::DeviceSize{0});
                if (gpu.indexCount > 0) {
                    commands.bindIndexBuffer(*gpu.indices.buffer, 0,
                                             vk::IndexType::eUint32);
                    commands.drawIndexed(gpu.indexCount, prepared.instanceCount, 0, 0, 0);
                } else {
                    commands.draw(gpu.vertexCount, prepared.instanceCount, 0, 0);
                }
                ++stats.shadowDrawCalls;
                stats.shadowTriangles += static_cast<std::uint32_t>(item.mesh->triangleCount()) *
                                         prepared.instanceCount;
            }
        }
    }

    // One depth-only shadow rendering instance into `view` (a 2D map or
    // one cube face). 2D maps use negative viewport height, like the
    // mesh pass (RenderMath's clipToShadowUv and the sampling shader
    // assume it). Cube faces use positive height: Vulkan's cube-map
    // face orientation (spec table for samplerCube) is mirrored in Y
    // against the negative-viewport convention, so a face rendered
    // the mesh-pass way samples back vertically flipped -- shadows
    // land mirrored. Positive height plus the clockwise-front-face
    // cube pipelines (winding flips with the viewport) and
    // RenderMath's face up hints make render and sample agree;
    // verified on lavapipe (M10).
    void recordShadowInstance(Frame& frame, const FrameData& data, vk::ImageView view,
                              std::uint32_t size, const glm::mat4& viewProjection,
                              bool cubeFace = false) {
        const auto& commands = frame.commands;
        const vk::RenderingAttachmentInfo depth{
            .imageView = view,
            .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore, // sampled by the mesh pass
            .clearValue = vk::ClearValue{vk::ClearDepthStencilValue{1.0f, 0}},
        };
        const vk::Extent2D extent{size, size};
        commands.beginRendering(vk::RenderingInfo{
            .renderArea = {{0, 0}, extent},
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pDepthAttachment = &depth,
        });
        commands.setViewport(
            0, vk::Viewport{.x = 0.0f,
                            .y = cubeFace ? 0.0f : static_cast<float>(extent.height),
                            .width = static_cast<float>(extent.width),
                            .height = (cubeFace ? 1.0f : -1.0f) *
                                      static_cast<float>(extent.height),
                            .minDepth = 0.0f,
                            .maxDepth = 1.0f});
        commands.setScissor(0, vk::Rect2D{{0, 0}, extent});
        commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                                    *frame.descriptors, nullptr);
        drawShadowCasters(frame, data, viewProjection, cubeFace);
        commands.endRendering();
        stats.shadowMapSize = std::max(stats.shadowMapSize, size);
    }

    // Barrier a shadow map into depth-attachment layout for writing.
    // The source stage covers both previous uses: fragment sampling in
    // the mesh pass and the depth writes of the last shadow pass, so
    // this frame's writes order after both.
    void shadowMapToAttachment(Frame& frame, vk::Image image, vk::ImageLayout layout,
                               std::uint32_t layers) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const bool firstUse = layout == vk::ImageLayout::eUndefined;
        transition(frame.commands, image, layout,
                   vk::ImageLayout::eDepthAttachmentOptimal,
                   firstUse ? Stage::eTopOfPipe
                            : Stage::eFragmentShader | Stage::eLateFragmentTests,
                   firstUse ? Access::eNone
                            : Access::eShaderSampledRead |
                                  Access::eDepthStencilAttachmentWrite,
                   Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentRead |
                       Access::eDepthStencilAttachmentWrite,
                   vk::ImageAspectFlagBits::eDepth, 1, layers);
    }

    void shadowMapToShaderRead(Frame& frame, vk::Image image, std::uint32_t layers) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        transition(frame.commands, image, vk::ImageLayout::eDepthAttachmentOptimal,
                   vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eLateFragmentTests,
                   Access::eDepthStencilAttachmentWrite, Stage::eFragmentShader,
                   Access::eShaderSampledRead, vk::ImageAspectFlagBits::eDepth, 1,
                   layers);
    }

    // An unused shadow map still needs a defined layout: its descriptor
    // is bound every frame, and validation (correctly) wants the image
    // in shader-read layout even though the shader never samples it.
    void ensureShadowMapReadable(Frame& frame, vk::Image image, vk::ImageLayout& layout,
                                 std::uint32_t layers) {
        if (!image || layout == vk::ImageLayout::eShaderReadOnlyOptimal) return;
        transition(frame.commands, image, layout,
                   vk::ImageLayout::eShaderReadOnlyOptimal,
                   vk::PipelineStageFlagBits2::eTopOfPipe, vk::AccessFlagBits2::eNone,
                   vk::PipelineStageFlagBits2::eFragmentShader,
                   vk::AccessFlagBits2::eShaderSampledRead,
                   vk::ImageAspectFlagBits::eDepth, 1, layers);
        layout = vk::ImageLayout::eShaderReadOnlyOptimal;
    }

    // Record every shadow pass for this frame (M10): directional, then
    // spot slots, then point cube slots (six face instances each, one
    // pair of barriers around all six). Layout flow per map:
    // [undefined | shader-read] -> depth-attachment -> shader-read.
    void recordShadowPasses(Frame& frame, const FrameData& data) {
        stats.shadowDrawCalls = 0;
        stats.shadowTriangles = 0;
        stats.shadowMapSize = 0;
        stats.directionalShadowLights =
            static_cast<std::uint32_t>(shadowPlan.assignment.directional);
        stats.spotShadowLights = static_cast<std::uint32_t>(shadowPlan.assignment.spot);
        stats.pointShadowLights = static_cast<std::uint32_t>(shadowPlan.assignment.point);
        stats.shadowLights = stats.directionalShadowLights + stats.spotShadowLights +
                             stats.pointShadowLights;
        if (shadowFormat == vk::Format::eUndefined) return; // fallbacks bound
        if (shadowPlan.directionalActive) {
            shadowMapToAttachment(frame, *shadowMap.image, shadowLayout, 1);
            recordShadowInstance(frame, data, *shadowMap.view, shadowPlan.directionalSize,
                                 shadowPlan.directionalViewProjection);
            shadowMapToShaderRead(frame, *shadowMap.image, 1);
            shadowLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
        } else {
            ensureShadowMapReadable(frame, *shadowMap.image, shadowLayout, 1);
        }
        for (int slot = 0; slot < kMaxSpotShadowLights; ++slot) {
            SpotShadowMap& map = spotShadowMaps[static_cast<std::size_t>(slot)];
            const SpotShadowPlan& plan = shadowPlan.spot[static_cast<std::size_t>(slot)];
            if (plan.active) {
                shadowMapToAttachment(frame, *map.image.image, map.layout, 1);
                recordShadowInstance(frame, data, *map.image.view, plan.size,
                                     plan.viewProjection);
                shadowMapToShaderRead(frame, *map.image.image, 1);
                map.layout = vk::ImageLayout::eShaderReadOnlyOptimal;
            } else {
                ensureShadowMapReadable(frame, *map.image.image, map.layout, 1);
            }
        }
        for (int slot = 0; slot < kMaxPointShadowLights; ++slot) {
            PointShadowMap& map = pointShadowMaps[static_cast<std::size_t>(slot)];
            const PointShadowPlan& plan = shadowPlan.point[static_cast<std::size_t>(slot)];
            if (plan.active) {
                shadowMapToAttachment(frame, *map.cube.image, map.layout, 6);
                for (int face = 0; face < 6; ++face) {
                    recordShadowInstance(
                        frame, data, *map.faceViews[static_cast<std::size_t>(face)],
                        plan.size, plan.viewProjection[static_cast<std::size_t>(face)],
                        true);
                }
                shadowMapToShaderRead(frame, *map.cube.image, 6);
                map.layout = vk::ImageLayout::eShaderReadOnlyOptimal;
            } else {
                ensureShadowMapReadable(frame, *map.cube.image, map.layout, 6);
            }
        }
    }

    // Bloom chain (M10): bright-pass from the HDR target into bloom[0],
    // blur horizontally into bloom[1], blur vertically back into
    // bloom[0], which the tone-map pass composites (set 0 binding 9).
    // All at half resolution in sceneFormat. Each pass barriers its
    // destination [undefined | shader-read] -> colour-attachment ->
    // shader-read; the source is already shader-read (HDR after the
    // scene pass, the other bloom target after its own pass), and the
    // destination barrier's source stage (fragment sampling) orders
    // the write after the previous frame's reads of that target.
    void recordBloom(Frame& frame) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        if (!frameBloomActive) {
            // Tone mapping still binds bloom[0] (or the fallback); keep
            // its layout honest if a previous frame left it elsewhere.
            if (*frame.bloom[0].image &&
                frame.bloomLayout[0] != vk::ImageLayout::eShaderReadOnlyOptimal) {
                transition(frame.commands, *frame.bloom[0].image, frame.bloomLayout[0],
                           vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eTopOfPipe,
                           Access::eNone, Stage::eFragmentShader,
                           Access::eShaderSampledRead);
                frame.bloomLayout[0] = vk::ImageLayout::eShaderReadOnlyOptimal;
            }
            return;
        }
        const auto& commands = frame.commands;
        const auto recordPass = [&](std::size_t dest, vk::DescriptorSet sourceSet,
                                    glm::vec4 push) {
            const bool firstUse = frame.bloomLayout[dest] == vk::ImageLayout::eUndefined;
            transition(commands, *frame.bloom[dest].image, frame.bloomLayout[dest],
                       vk::ImageLayout::eColorAttachmentOptimal,
                       firstUse ? Stage::eTopOfPipe : Stage::eFragmentShader,
                       firstUse ? Access::eNone : Access::eShaderSampledRead,
                       Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
            const vk::RenderingAttachmentInfo color{
                .imageView = *frame.bloom[dest].view,
                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eClear,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .clearValue = vk::ClearValue{vk::ClearColorValue{
                    std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}}},
            };
            commands.beginRendering(vk::RenderingInfo{
                .renderArea = {{0, 0}, frame.bloomExtent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &color,
            });
            commands.setViewport(0, vk::Viewport{.x = 0.0f,
                                                 .y = 0.0f,
                                                 .width = static_cast<float>(
                                                     frame.bloomExtent.width),
                                                 .height = static_cast<float>(
                                                     frame.bloomExtent.height),
                                                 .minDepth = 0.0f,
                                                 .maxDepth = 1.0f});
            commands.setScissor(0, vk::Rect2D{{0, 0}, frame.bloomExtent});
            const std::array sets{*frame.descriptors, sourceSet};
            commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                        *bloomPipelineLayout, 0, sets, nullptr);
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *bloomPipeline);
            commands.pushConstants<glm::vec4>(*bloomPipelineLayout,
                                              vk::ShaderStageFlagBits::eFragment, 0,
                                              push);
            commands.draw(3, 1, 0, 0);
            commands.endRendering();
            transition(commands, *frame.bloom[dest].image,
                       vk::ImageLayout::eColorAttachmentOptimal,
                       vk::ImageLayout::eShaderReadOnlyOptimal,
                       Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite,
                       Stage::eFragmentShader, Access::eShaderSampledRead);
            frame.bloomLayout[dest] = vk::ImageLayout::eShaderReadOnlyOptimal;
        };
        const float radius = framePost.bloomRadius;
        recordPass(0, *frame.bloomBrightSet, {0.0f, 0.0f, 0.0f, 0.0f});
        recordPass(1, *frame.bloomBlurSets[0],
                   {1.0f, radius / static_cast<float>(frame.bloomExtent.width), 0.0f,
                    0.0f});
        recordPass(0, *frame.bloomBlurSets[1],
                   {1.0f, 0.0f, radius / static_cast<float>(frame.bloomExtent.height),
                    0.0f});
    }

    // Record one frame's rendering (M5 unified path, shared by sandbox and
    // editor):
    //   1. shadow passes into the depth-only shadow maps (per slot),
    //   2. scene pass into this slot's HDR target (via the MSAA pair +
    //      resolve when MSAA is on): sky background first (depth off),
    //      then meshes; clearColor shows when the sky is disabled,
    //   3. bloom chain at half resolution (when enabled),
    //   4. tone-map pass: fullscreen triangle sampling the HDR target into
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
        stats.computeSupported = computeSupported;
        stats.gpuComputeTimeAvailable = computeTimeMeasured;
        stats.gpuComputeMs = gpuComputeMs;
        stats.streamedBytes = frameStreamedBytes;
        stats.dynamicUploads = frameDynamicUploads;
        stats.dynamicUploadCpuMs = static_cast<float>(frameDynamicUploadMs);
        stats.particleSystems = static_cast<std::uint32_t>(preparedParticles.size());
        stats.nbodySystems = static_cast<std::uint32_t>(preparedNBody.size());
        for (const PreparedNBody& prepared : preparedNBody) {
            const auto it = nbodySystems.find(prepared.id);
            if (it != nbodySystems.end()) stats.nbodyBodies += it->second.capacity;
        }
        for (const PreparedParticles& prepared : preparedParticles) {
            const auto it = particleSystems.find(prepared.id);
            if (it != particleSystems.end()) stats.particleCapacity += it->second.capacity;
        }
        stats.msaaSamples = currentMsaaSamples;
        stats.bloomEnabled = frameBloomActive;
        ensureHdrTarget(frame, extent);
        if (currentMsaaSamples > 1) ensureMsaaTargets(frame, extent, currentMsaaSamples);
        if (frameBloomActive) {
            ensureBloomTargets(frame, extent);
            stats.bloomWidth = frame.bloomExtent.width;
            stats.bloomHeight = frame.bloomExtent.height;
        }
        recordStreamCopies(frame);
        recordCompute(frame);
        recordShadowPasses(frame, data);

        // --- HDR scene pass -------------------------------------------------
        // The HDR image is either the colour attachment itself (MSAA
        // off) or the resolve target (MSAA on); either way it transitions
        // to colour-attachment layout, ordering after the previous
        // frame's fragment reads (tone-map + bloom bright-pass).
        const bool hdrFirstUse = frame.hdrLayout == vk::ImageLayout::eUndefined;
        transition(commands, *frame.hdr.image, frame.hdrLayout,
                   vk::ImageLayout::eColorAttachmentOptimal,
                   hdrFirstUse ? Stage::eTopOfPipe : Stage::eFragmentShader,
                   hdrFirstUse ? Access::eNone : Access::eShaderSampledRead,
                   Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
        const bool msaa = currentMsaaSamples > 1;
        if (msaa) {
            // Contents are discarded (clear + resolve + dontCare store),
            // but the barriers still order this frame's writes after
            // the previous frame's resolve/depth writes on this slot.
            const bool colorFirstUse =
                frame.msaaColorLayout == vk::ImageLayout::eUndefined;
            transition(commands, *frame.msaaColor.image, frame.msaaColorLayout,
                       vk::ImageLayout::eColorAttachmentOptimal,
                       colorFirstUse ? Stage::eTopOfPipe
                                     : Stage::eColorAttachmentOutput,
                       colorFirstUse ? Access::eNone : Access::eColorAttachmentWrite,
                       Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
            const bool depthFirstUse =
                frame.msaaDepthLayout == vk::ImageLayout::eUndefined;
            transition(commands, *frame.msaaDepth.image, frame.msaaDepthLayout,
                       vk::ImageLayout::eDepthAttachmentOptimal,
                       depthFirstUse ? Stage::eTopOfPipe : Stage::eLateFragmentTests,
                       depthFirstUse ? Access::eNone
                                     : Access::eDepthStencilAttachmentWrite,
                       Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                       Access::eDepthStencilAttachmentRead |
                           Access::eDepthStencilAttachmentWrite,
                       vk::ImageAspectFlagBits::eDepth);
        } else {
            // Depth contents are always discarded (cleared), so
            // eUndefined is honest whatever layout the previous frame
            // left it in.
            transition(commands, depthImage, vk::ImageLayout::eUndefined,
                       vk::ImageLayout::eDepthAttachmentOptimal,
                       Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                       Access::eDepthStencilAttachmentWrite,
                       Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                       Access::eDepthStencilAttachmentRead |
                           Access::eDepthStencilAttachmentWrite,
                       vk::ImageAspectFlagBits::eDepth);
        }

        const auto& c = data.clearColor;
        const vk::ClearValue clearColor{vk::ClearColorValue{
            std::array<float, 4>{c.r, c.g, c.b, 1.0f}}};
        // Background when the sky is disabled; the sky pass covers every
        // pixel when it is enabled. Alpha forced to 1.
        const vk::RenderingAttachmentInfo hdrColor =
            msaa ? vk::RenderingAttachmentInfo{
                       .imageView = *frame.msaaColor.view,
                       .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                       .resolveMode = vk::ResolveModeFlagBits::eAverage,
                       .resolveImageView = *frame.hdr.view,
                       .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                       .loadOp = vk::AttachmentLoadOp::eClear,
                       .storeOp = vk::AttachmentStoreOp::eDontCare,
                       .clearValue = clearColor,
                   }
                 : vk::RenderingAttachmentInfo{
                       .imageView = *frame.hdr.view,
                       .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                       .loadOp = vk::AttachmentLoadOp::eClear,
                       .storeOp = vk::AttachmentStoreOp::eStore,
                       .clearValue = clearColor,
                   };
        const vk::RenderingAttachmentInfo depth{
            .imageView = msaa ? *frame.msaaDepth.view : depthView,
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
        // Particles last inside the HDR pass: additive glow accumulates
        // over opaque and transparent geometry alike, depth-tested
        // against both (transparent geometry does not write depth, so
        // particles behind glass still show through it -- the standard
        // unsorted-transparency compromise).
        drawParticles(commands, frame);
        drawNBody(commands, frame);
        commands.endRendering();

        transition(commands, *frame.hdr.image, vk::ImageLayout::eColorAttachmentOptimal,
                   vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eColorAttachmentOutput,
                   Access::eColorAttachmentWrite, Stage::eFragmentShader,
                   Access::eShaderSampledRead);
        frame.hdrLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
        if (currentMsaaSamples > 1) {
            frame.msaaColorLayout = vk::ImageLayout::eColorAttachmentOptimal;
            frame.msaaDepthLayout = vk::ImageLayout::eDepthAttachmentOptimal;
        }
        recordBloom(frame);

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

    // Record the dynamic-mesh streaming copies (ring -> device-local
    // vertex buffers) with their barriers. See the synchronization
    // notes at the top of this file.
    void recordStreamCopies(Frame& frame) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        if (pendingStreamCopies.empty()) return;
        const auto& commands = frame.commands;
        // Before: previous vertex-input reads (shadow + scene) and the
        // previous transfer write of each destination must finish
        // before this copy overwrites it; host ring writes must be
        // visible to the transfer read.
        std::vector<vk::BufferMemoryBarrier2> barriers;
        barriers.reserve(pendingStreamCopies.size());
        for (const PendingStreamCopy& copy : pendingStreamCopies) {
            barriers.push_back(vk::BufferMemoryBarrier2{
                .srcStageMask = Stage::eVertexInput | Stage::eTransfer,
                .srcAccessMask = Access::eVertexAttributeRead | Access::eTransferWrite,
                .dstStageMask = Stage::eTransfer,
                .dstAccessMask = Access::eTransferWrite,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .buffer = copy.dst,
                .offset = 0,
                .size = VK_WHOLE_SIZE});
        }
        const vk::MemoryBarrier2 hostBarrier{
            .srcStageMask = Stage::eHost,
            .srcAccessMask = Access::eHostWrite,
            .dstStageMask = Stage::eTransfer,
            .dstAccessMask = Access::eTransferRead};
        commands.pipelineBarrier2(vk::DependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &hostBarrier,
            .bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data()});
        for (const PendingStreamCopy& copy : pendingStreamCopies) {
            commands.copyBuffer(*frame.stream.buffer, copy.dst,
                                vk::BufferCopy{.srcOffset = copy.srcOffset,
                                               .dstOffset = 0,
                                               .size = copy.size});
        }
        // After: the copy writes must be visible to vertex-input reads
        // (the shadow pass is the first consumer).
        for (vk::BufferMemoryBarrier2& barrier : barriers) {
            barrier.srcStageMask = Stage::eTransfer;
            barrier.srcAccessMask = Access::eTransferWrite;
            barrier.dstStageMask = Stage::eVertexInput;
            barrier.dstAccessMask = Access::eVertexAttributeRead;
        }
        commands.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data()});
    }

    // Record the particle compute dispatches (M9) between the compute
    // timestamps. Always records the timestamps and the host-write
    // barrier (instance ring data and params uniforms are host-written
    // every frame), even with no particle systems.
    void recordCompute(Frame& frame) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        const auto& commands = frame.commands;
        if (*frame.timestamps)
            commands.writeTimestamp2(Stage::eComputeShader, *frame.timestamps, 1);

        // Host writes (ring instance data, particle params) -> shader
        // reads. Coherent memory makes the writes visible, but the
        // execution dependency still needs stating.
        const vk::MemoryBarrier2 hostBarrier{
            .srcStageMask = Stage::eHost,
            .srcAccessMask = Access::eHostWrite,
            .dstStageMask = Stage::eComputeShader | Stage::eVertexShader,
            .dstAccessMask = Access::eShaderRead | Access::eUniformRead};
        commands.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1,
                                                     .pMemoryBarriers = &hostBarrier});

        if (!preparedParticles.empty() && *particleComputePipeline) {
            // Zero the spawn counters first. Barrier 1 orders the
            // previous frame's atomic claims before the fill writes;
            // barrier 2 orders the fills and the previous frame's
            // particle-buffer reads/writes before this dispatch.
            std::vector<vk::BufferMemoryBarrier2> counterBarriers;
            std::vector<vk::BufferMemoryBarrier2> dispatchBarriers;
            for (const PreparedParticles& prepared : preparedParticles) {
                const GpuParticleSystem& system = particleSystems.at(prepared.id);
                counterBarriers.push_back(vk::BufferMemoryBarrier2{
                    .srcStageMask = Stage::eComputeShader,
                    .srcAccessMask = Access::eShaderWrite,
                    .dstStageMask = Stage::eTransfer,
                    .dstAccessMask = Access::eTransferWrite,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .buffer = *system.counter.buffer,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE});
                dispatchBarriers.push_back(vk::BufferMemoryBarrier2{
                    .srcStageMask = Stage::eTransfer,
                    .srcAccessMask = Access::eTransferWrite,
                    .dstStageMask = Stage::eComputeShader,
                    .dstAccessMask = Access::eShaderRead | Access::eShaderWrite,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .buffer = *system.counter.buffer,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE});
                dispatchBarriers.push_back(vk::BufferMemoryBarrier2{
                    .srcStageMask = Stage::eComputeShader | Stage::eVertexShader,
                    .srcAccessMask = Access::eShaderWrite | Access::eShaderRead,
                    .dstStageMask = Stage::eComputeShader,
                    .dstAccessMask = Access::eShaderRead | Access::eShaderWrite,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .buffer = *system.particles.buffer,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE});
            }
            commands.pipelineBarrier2(vk::DependencyInfo{
                .bufferMemoryBarrierCount =
                    static_cast<std::uint32_t>(counterBarriers.size()),
                .pBufferMemoryBarriers = counterBarriers.data()});
            for (const PreparedParticles& prepared : preparedParticles) {
                const GpuParticleSystem& system = particleSystems.at(prepared.id);
                commands.fillBuffer(*system.counter.buffer, 0, 4, 0);
            }
            commands.pipelineBarrier2(vk::DependencyInfo{
                .bufferMemoryBarrierCount =
                    static_cast<std::uint32_t>(dispatchBarriers.size()),
                .pBufferMemoryBarriers = dispatchBarriers.data()});

            commands.bindPipeline(vk::PipelineBindPoint::eCompute,
                                  *particleComputePipeline);
            for (const PreparedParticles& prepared : preparedParticles) {
                const GpuParticleSystem& system = particleSystems.at(prepared.id);
                const std::uint32_t groups =
                    particleWorkgroupCount(system.capacity, particleWorkgroupSize);
                commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                            *computePipelineLayout, 0,
                                            *system.computeSets[frameIndex], nullptr);
                if (prepared.initialise) {
                    const ParticlePushConstants push{.dt = 0.0f,
                                                     .spawnBudget = prepared.initialAlive,
                                                     .particleCount = system.capacity,
                                                     .mode = 1};
                    commands.pushConstants<ParticlePushConstants>(
                        *computePipelineLayout, vk::ShaderStageFlagBits::eCompute, 0,
                        push);
                    commands.dispatch(groups, 1, 1);
                    // Init writes -> integrate read/write, same buffer.
                    const vk::BufferMemoryBarrier2 initBarrier{
                        .srcStageMask = Stage::eComputeShader,
                        .srcAccessMask = Access::eShaderWrite,
                        .dstStageMask = Stage::eComputeShader,
                        .dstAccessMask = Access::eShaderRead | Access::eShaderWrite,
                        .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                        .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                        .buffer = *system.particles.buffer,
                        .offset = 0,
                        .size = VK_WHOLE_SIZE};
                    commands.pipelineBarrier2(vk::DependencyInfo{
                        .bufferMemoryBarrierCount = 1,
                        .pBufferMemoryBarriers = &initBarrier});
                }
                if (frameParticleDt > 0.0f) {
                    const ParticlePushConstants push{.dt = frameParticleDt,
                                                     .spawnBudget = prepared.spawnBudget,
                                                     .particleCount = system.capacity,
                                                     .mode = 0};
                    commands.pushConstants<ParticlePushConstants>(
                        *computePipelineLayout, vk::ShaderStageFlagBits::eCompute, 0,
                        push);
                    commands.dispatch(groups, 1, 1);
                }
            }
            // Compute writes -> billboard vertex reads this frame.
            std::vector<vk::BufferMemoryBarrier2> renderBarriers;
            for (const PreparedParticles& prepared : preparedParticles) {
                const GpuParticleSystem& system = particleSystems.at(prepared.id);
                renderBarriers.push_back(vk::BufferMemoryBarrier2{
                    .srcStageMask = Stage::eComputeShader,
                    .srcAccessMask = Access::eShaderWrite,
                    .dstStageMask = Stage::eVertexShader,
                    .dstAccessMask = Access::eShaderRead,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .buffer = *system.particles.buffer,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE});
            }
            commands.pipelineBarrier2(vk::DependencyInfo{
                .bufferMemoryBarrierCount =
                    static_cast<std::uint32_t>(renderBarriers.size()),
                .pBufferMemoryBarriers = renderBarriers.data()});
        }
        // N-body substeps: ping-pong dispatches with a compute ->
        // compute barrier between them (each substep reads the buffer
        // the previous one wrote). The pre-barrier orders the previous
        // frame's billboard reads and compute writes; the post-barrier
        // makes the final state visible to this frame's billboards.
        if (!preparedNBody.empty() && *nbodyComputePipeline) {
            std::vector<vk::BufferMemoryBarrier2> barriers;
            for (const PreparedNBody& prepared : preparedNBody) {
                const GpuNBodySystem& system = nbodySystems.at(prepared.id);
                for (const GpuBuffer& buffer : system.state) {
                    barriers.push_back(vk::BufferMemoryBarrier2{
                        .srcStageMask = Stage::eComputeShader | Stage::eVertexShader,
                        .srcAccessMask = Access::eShaderWrite | Access::eShaderRead,
                        .dstStageMask = Stage::eComputeShader,
                        .dstAccessMask = Access::eShaderRead | Access::eShaderWrite,
                        .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                        .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                        .buffer = *buffer.buffer,
                        .offset = 0,
                        .size = VK_WHOLE_SIZE});
                }
            }
            commands.pipelineBarrier2(vk::DependencyInfo{
                .bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size()),
                .pBufferMemoryBarriers = barriers.data()});
            commands.bindPipeline(vk::PipelineBindPoint::eCompute, *nbodyComputePipeline);
            for (const PreparedNBody& prepared : preparedNBody) {
                if (prepared.dtPerSubstep <= 0.0f) continue;
                GpuNBodySystem& system = nbodySystems.at(prepared.id);
                const NBodyPushConstants push{
                    .dt = prepared.dtPerSubstep,
                    .bodyCount = system.capacity,
                    .gravitationalConstant = prepared.config.gravitationalConstant,
                    .softeningSquared =
                        prepared.config.softening * prepared.config.softening,
                    .centralMass = prepared.config.centralMass,
                    .bodyMass = prepared.config.bodyMass};
                const std::uint32_t groups =
                    particleWorkgroupCount(system.capacity, 256);
                for (int substep = 0; substep < prepared.config.substeps; ++substep) {
                    commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                                *nbodyPipelineLayout, 0,
                                                *system.computeSets[system.current],
                                                nullptr);
                    commands.pushConstants<NBodyPushConstants>(
                        *nbodyPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, push);
                    commands.dispatch(groups, 1, 1);
                    system.current = 1 - system.current;
                    if (substep + 1 < prepared.config.substeps) {
                        std::array<vk::BufferMemoryBarrier2, 2> stepBarriers{};
                        for (std::size_t i = 0; i < 2; ++i) {
                            stepBarriers[i] = vk::BufferMemoryBarrier2{
                                .srcStageMask = Stage::eComputeShader,
                                .srcAccessMask = Access::eShaderWrite,
                                .dstStageMask = Stage::eComputeShader,
                                .dstAccessMask =
                                    Access::eShaderRead | Access::eShaderWrite,
                                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                                .buffer = *system.state[i].buffer,
                                .offset = 0,
                                .size = VK_WHOLE_SIZE};
                        }
                        commands.pipelineBarrier2(vk::DependencyInfo{
                            .bufferMemoryBarrierCount = 2,
                            .pBufferMemoryBarriers = stepBarriers.data()});
                    }
                }
            }
            std::vector<vk::BufferMemoryBarrier2> renderBarriers;
            for (const PreparedNBody& prepared : preparedNBody) {
                const GpuNBodySystem& system = nbodySystems.at(prepared.id);
                renderBarriers.push_back(vk::BufferMemoryBarrier2{
                    .srcStageMask = Stage::eComputeShader,
                    .srcAccessMask = Access::eShaderWrite,
                    .dstStageMask = Stage::eVertexShader,
                    .dstAccessMask = Access::eShaderRead,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .buffer = *system.state[system.current].buffer,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE});
            }
            commands.pipelineBarrier2(vk::DependencyInfo{
                .bufferMemoryBarrierCount =
                    static_cast<std::uint32_t>(renderBarriers.size()),
                .pBufferMemoryBarriers = renderBarriers.data()});
        }
        if (*frame.timestamps)
            commands.writeTimestamp2(Stage::eComputeShader, *frame.timestamps, 2);
    }

    // Instanced fields for one transparency queue. One draw call per
    // field regardless of instance count -- that is the point, and
    // stats.instancedDrawCalls / instancedInstances prove it.
    void drawInstanced(const vk::raii::CommandBuffer& commands, const FrameData& data,
                       bool transparentPass) {
        for (const PreparedInstanced& prepared : preparedInstanced) {
            const InstancedDrawItem& item = *prepared.item;
            if (item.material.isTransparent() != transparentPass) continue;
            if (prepared.culled) {
                ++stats.culledItems;
                continue;
            }
            const GpuMesh& gpu = gpuMesh(item.mesh);
            const bool lines = item.mesh->topology == Topology::LineList;
            const vk::raii::Pipeline& pipeline =
                lines ? instancedLinePipeline
                : data.wireframe && *instancedWireframePipeline
                    ? instancedWireframePipeline
                : item.material.isTransparent() ? instancedTransparentPipeline
                : item.material.doubleSided ? instancedDoubleSidedPipeline
                                            : instancedOpaquePipeline;
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
            const std::array sets{materialSet(item.material), prepared.instanceSet};
            commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                        *instancedPipelineLayout, 1, sets, nullptr);
            const float flags = (item.material.unlit ? 1.0f : 0.0f) +
                                (item.selected ? 2.0f : 0.0f) +
                                (item.material.alphaMode == AlphaMode::Mask ? 4.0f : 0.0f);
            const PushConstants push{.model = glm::mat4{1.0f},
                                     .albedo = item.material.albedo,
                                     .emissive = {item.material.emissive,
                                                  item.material.emissiveIntensity},
                                     .params = {item.material.roughness,
                                                item.material.metallic, flags,
                                                item.material.alphaCutoff},
                                     .uvParams = {item.material.uvScale.x,
                                                  item.material.uvScale.y,
                                                  item.material.normalScale,
                                                  item.material.aoStrength}};
            commands.pushConstants<PushConstants>(
                *instancedPipelineLayout,
                vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
                push);
            commands.bindVertexBuffers(0, *gpu.vertices.buffer, vk::DeviceSize{0});
            if (gpu.indexCount > 0) {
                commands.bindIndexBuffer(*gpu.indices.buffer, 0, vk::IndexType::eUint32);
                commands.drawIndexed(gpu.indexCount, prepared.instanceCount, 0, 0, 0);
            } else {
                commands.draw(gpu.vertexCount, prepared.instanceCount, 0, 0);
            }
            ++stats.drawCalls;
            ++stats.instancedDrawCalls;
            stats.instancedInstances += prepared.instanceCount;
            stats.vertices += gpu.vertexCount * prepared.instanceCount;
            stats.triangles += static_cast<std::uint32_t>(item.mesh->triangleCount()) *
                               prepared.instanceCount;
        }
    }

    // Particle billboards: one instanced draw per system, capacity
    // instances (dead particles collapse in the vertex shader).
    // Set 0 is rebound here even though recordScene bound it for the
    // mesh pass: particlePipelineLayout's push-constant range (vertex
    // only, smaller) differs from pipelineLayout's, so the two layouts
    // are not compatible for set 0 and binding the particle pipeline
    // disturbs the earlier set-0 binding. The validation layer caught
    // this as "uses set 0 but that set is not bound" on every particle
    // frame (M10); lavapipe happened to render anyway. The instanced
    // layout shares pipelineLayout's exact push range, so its set 0
    // binding survives and needs no rebind.
    void drawParticles(const vk::raii::CommandBuffer& commands, const Frame& frame) {
        for (const PreparedParticles& prepared : preparedParticles) {
            if (prepared.culled) {
                ++stats.culledItems;
                continue;
            }
            const GpuParticleSystem& system = particleSystems.at(prepared.id);
            const vk::raii::Pipeline& pipeline =
                prepared.config.blendMode == ParticleBlendMode::Additive
                    ? particleAdditivePipeline
                    : particleAlphaPipeline;
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
            const std::array sets{*frame.descriptors, *system.renderSet};
            commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                        *particlePipelineLayout, 0, sets, nullptr);
            const ParticleRenderPush push{
                .model = prepared.config.worldSpace ? glm::mat4{1.0f}
                                                    : prepared.emitterWorld,
                .startColor = prepared.config.startColor,
                .endColor = prepared.config.endColor,
                .sizeParams = {prepared.config.startSize, prepared.config.endSize,
                               std::bit_cast<float>(prepared.config.seed),
                               prepared.selected ? 1.0f : 0.0f}};
            commands.pushConstants<ParticleRenderPush>(
                *particlePipelineLayout, vk::ShaderStageFlagBits::eVertex, 0, push);
            commands.draw(6, system.capacity, 0, 0);
            ++stats.drawCalls;
            ++stats.particleDrawCalls;
            stats.vertices += system.capacity * 6;
            stats.triangles += system.capacity * 2;
        }
    }

    // N-body bodies as additive billboards through the particle
    // pipeline (shared state layout; colour by initial radius).
    void drawNBody(const vk::raii::CommandBuffer& commands, const Frame& frame) {
        for (const PreparedNBody& prepared : preparedNBody) {
            if (prepared.culled) {
                ++stats.culledItems;
                continue;
            }
            const GpuNBodySystem& system = nbodySystems.at(prepared.id);
            commands.bindPipeline(vk::PipelineBindPoint::eGraphics,
                                  *particleAdditivePipeline);
            const std::array sets{*frame.descriptors,
                                  *system.renderSets[system.current]};
            commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                        *particlePipelineLayout, 0, sets, nullptr);
            const ParticleRenderPush push{
                .model = prepared.emitterWorld,
                .startColor = prepared.config.innerColor,
                .endColor = prepared.config.outerColor,
                .sizeParams = {prepared.config.particleSize,
                               prepared.config.particleSize,
                               std::bit_cast<float>(prepared.config.seed), 0.0f}};
            commands.pushConstants<ParticleRenderPush>(
                *particlePipelineLayout, vk::ShaderStageFlagBits::eVertex, 0, push);
            commands.draw(6, system.capacity, 0, 0);
            ++stats.drawCalls;
            stats.vertices += system.capacity * 6;
            stats.triangles += system.capacity * 2;
        }
    }

    void drawItems(const vk::raii::CommandBuffer& commands, const FrameData& data,
                   vk::Extent2D extent) {
        // stats was reset by recordScene; the shadow fields are already
        // filled by recordShadowPasses and must survive this.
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
        drawInstanced(commands, data, false);
        for (const Queued& queued : transparent) draw(*queued.item);
        drawInstanced(commands, data, true);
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

    // --- Streaming uploads (M9) -------------------------------------------
    // The ring buffer replaces the synchronous staging upload for the
    // per-frame data: dynamic-mesh vertices (cloth/soft) and instance
    // lists. Before M9 a version-bumped mesh paid upload(): create
    // staging buffer + device buffer, submit a copy, wait on a fence --
    // a full GPU round trip per dynamic mesh per frame, stalling the
    // CPU until the queue drained to that copy. Now the CPU memcpy's
    // into this frame slot's host-visible ring (no allocation, no
    // submit, no wait) and the copy into the persistent device-local
    // vertex buffer is recorded in the frame's own command buffer,
    // ordered by barriers. Instance data is read by the vertex shader
    // directly from the ring (storage buffer): one read per instance
    // per frame, so the host-visible placement costs little and saves
    // the copy entirely.
    //
    // prepareUploads runs after the current slot's fence wait in both
    // the sandbox and editor paths, which is what makes resetting the
    // ring cursor, resetting the instance descriptor pool and growing
    // the ring (destroying the old buffer) safe.

    void ensureStreamCapacity(Frame& frame, std::size_t needed) {
        if (frame.streamCapacity >= needed) return;
        std::size_t capacity = frame.streamCapacity == 0 ? std::size_t{1} << 20
                                                         : frame.streamCapacity * 2;
        while (capacity < needed) capacity *= 2;
        frame.stream = GpuBuffer{}; // old buffer: slot fence signalled, safe
        frame.streamMapped = nullptr;
        frame.stream = createBuffer(context, capacity,
                                    vk::BufferUsageFlagBits::eTransferSrc |
                                        vk::BufferUsageFlagBits::eStorageBuffer,
                                    vk::MemoryPropertyFlagBits::eHostVisible |
                                        vk::MemoryPropertyFlagBits::eHostCoherent);
        frame.streamMapped = frame.stream.memory.mapMemory(0, capacity);
        frame.streamCapacity = capacity;
        log::debug("Renderer: streaming ring grown to {} KiB", capacity / 1024);
    }

    // Suballocate from the ring. Capacity is pre-sized for the whole
    // frame (estimateStreamBytes), so this never grows mid-frame --
    // growing would invalidate descriptor sets and pending copies that
    // already point into the old buffer. Returns nullopt only if the
    // estimate was wrong, and callers fall back gracefully.
    std::optional<std::size_t> streamAlloc(Frame& frame, std::size_t bytes) {
        constexpr std::size_t alignment = 256;
        const std::size_t offset =
            (frame.streamOffset + alignment - 1) & ~(alignment - 1);
        if (offset + bytes > frame.streamCapacity) return std::nullopt;
        frame.streamOffset = offset + bytes;
        return offset;
    }

    // Bytes this frame will stream: version-bumped dynamic meshes with
    // unchanged counts, plus every instanced item's instance list.
    std::size_t estimateStreamBytes(const FrameData& data) const {
        std::size_t total = 0;
        const auto meshBytes = [this](const MeshPtr& mesh) -> std::size_t {
            if (!mesh || mesh->vertices.empty()) return 0;
            const auto it = meshCache.find(mesh->id());
            if (it == meshCache.end() || it->second.version == mesh->version())
                return 0;
            if (it->second.vertexCount != mesh->vertices.size() ||
                it->second.indexCount != mesh->indices.size())
                return 0; // resize: synchronous path, no ring space
            return mesh->vertices.size() * sizeof(Vertex) + 256;
        };
        for (const DrawItem& item : data.items) total += meshBytes(item.mesh);
        for (const InstancedDrawItem& item : data.instancedItems) {
            total += meshBytes(item.mesh);
            total += item.instances.size() * sizeof(InstanceData) + 256;
        }
        return total;
    }

    // Upload a mesh, streaming the vertices if this is a dynamic
    // (version-bumped, same-count) update.
    void streamOrUploadMesh(Frame& frame, const MeshPtr& mesh) {
        if (!mesh || mesh->vertices.empty()) return;
        const auto it = meshCache.find(mesh->id());
        if (it != meshCache.end() && it->second.version != mesh->version() &&
            it->second.vertexCount == mesh->vertices.size() &&
            it->second.indexCount == mesh->indices.size()) {
            const std::size_t bytes = mesh->vertices.size() * sizeof(Vertex);
            if (const auto offset = streamAlloc(frame, bytes)) {
                const auto start = std::chrono::steady_clock::now();
                std::memcpy(static_cast<char*>(frame.streamMapped) + *offset,
                            mesh->vertices.data(), bytes);
                frameDynamicUploadMs += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - start)
                                            .count();
                frameStreamedBytes += bytes;
                ++frameDynamicUploads;
                pendingStreamCopies.push_back(
                    {*offset, *it->second.vertices.buffer, bytes});
                it->second.version = mesh->version();
                it->second.source = mesh;
                return;
            }
            log::warn("Renderer: streaming ring too small for dynamic mesh '{}'; "
                      "falling back to synchronous upload",
                      mesh->name);
        }
        (void)gpuMesh(mesh);
    }

    void prepareInstancedItem(Frame& frame, const Frustum& frustum,
                              const InstancedDrawItem& item) {
        if (!item.mesh || item.mesh->vertices.empty() || item.instances.empty())
            return;
        // The descriptor range must fit maxStorageBufferRange; clamp
        // the drawn count rather than failing the whole field.
        const std::uint32_t maxInstances = static_cast<std::uint32_t>(
            context.maxStorageBufferRange() / sizeof(InstanceData));
        const std::uint32_t count = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(item.instances.size()),
            std::max(maxInstances, 1u));
        if (count < item.instances.size() && !warnedInstanceClamp) {
            warnedInstanceClamp = true;
            log::warn("Renderer: instanced field of {} exceeds the storage-buffer "
                      "range; drawing {} instances",
                      item.instances.size(), count);
        }
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(InstanceData);
        const auto offset = streamAlloc(frame, bytes);
        if (!offset) {
            log::error("Renderer: streaming ring too small for {} instances; "
                       "skipping instanced draw",
                       count);
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        std::memcpy(static_cast<char*>(frame.streamMapped) + *offset,
                    item.instances.data(), bytes);
        frameDynamicUploadMs += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
        frameStreamedBytes += bytes;
        ++frameDynamicUploads;
        try {
            auto sets = vk::raii::DescriptorSets(
                context.device(),
                vk::DescriptorSetAllocateInfo{.descriptorPool = *frame.instancePool,
                                              .descriptorSetCount = 1,
                                              .pSetLayouts = &*instanceLayout});
            vk::raii::DescriptorSet set = std::move(sets.front());
            const vk::DescriptorBufferInfo bufferInfo{.buffer = *frame.stream.buffer,
                                                      .offset = *offset,
                                                      .range = bytes};
            context.device().updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *set,
                                       .dstBinding = 0,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eStorageBuffer,
                                       .pBufferInfo = &bufferInfo},
                nullptr);
            const vk::DescriptorSet handle = *set;
            // The pool owns the set until reset; releasing the RAII
            // wrapper without freeing is exactly the pool-reset model.
            (void)set.release();
            preparedInstanced.push_back(
                {&item, handle, count,
                 !frustum.intersectsSphere(item.boundsCenter, item.boundsRadius)});
        } catch (const vk::OutOfPoolMemoryError&) {
            log::error("Renderer: instance descriptor pool exhausted; "
                       "skipping instanced draw");
        }
    }

    // Find or create the GPU system for one particle item. Recreated
    // (old buffers retired) when the seed changes or the clamped
    // capacity changes; parameter edits otherwise live-update through
    // the per-frame params uniform without resetting the simulation.
    GpuParticleSystem* ensureParticleSystem(const ParticleDrawItem& item,
                                            const ParticleComponent& config) {
        const std::uint32_t byStorage = static_cast<std::uint32_t>(
            context.maxStorageBufferRange() / 32); // 32 bytes per particle
        const std::uint64_t byWorkgroups =
            static_cast<std::uint64_t>(context.maxComputeWorkGroupCountX()) *
            particleWorkgroupSize;
        const std::uint32_t capacity = std::max(
            1u, std::min({config.maxParticles, byStorage,
                          static_cast<std::uint32_t>(
                              std::min<std::uint64_t>(byWorkgroups, 0xffffffffull))}));
        const auto existing = particleSystems.find(item.id);
        if (existing != particleSystems.end() && existing->second.seed == config.seed &&
            existing->second.capacity == capacity) {
            return &existing->second;
        }
        if (existing != particleSystems.end()) {
            retiredParticleSystems.push_back({std::move(existing->second), 1});
            particleSystems.erase(existing);
        }
        GpuParticleSystem system;
        system.capacity = capacity;
        system.seed = config.seed;
        system.particles = createBuffer(
            context, static_cast<vk::DeviceSize>(capacity) * 32,
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eDeviceLocal);
        system.counter = createBuffer(
            context, 16,
            vk::BufferUsageFlagBits::eStorageBuffer |
                vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eDeviceLocal);
        try {
            for (std::size_t slot = 0; slot < kFramesInFlight; ++slot) {
                system.params[slot] = createBuffer(
                    context, sizeof(ParticleParams),
                    vk::BufferUsageFlagBits::eUniformBuffer,
                    vk::MemoryPropertyFlagBits::eHostVisible |
                        vk::MemoryPropertyFlagBits::eHostCoherent);
                system.paramsMapped[slot] =
                    system.params[slot].memory.mapMemory(0, sizeof(ParticleParams));
                auto sets = vk::raii::DescriptorSets(
                    context.device(),
                    vk::DescriptorSetAllocateInfo{.descriptorPool = *computePool,
                                                  .descriptorSetCount = 1,
                                                  .pSetLayouts = &*computeLayout});
                system.computeSets[slot] = std::move(sets.front());
                const std::array bufferInfos{
                    vk::DescriptorBufferInfo{.buffer = *system.particles.buffer,
                                             .offset = 0,
                                             .range = VK_WHOLE_SIZE},
                    vk::DescriptorBufferInfo{.buffer = *system.counter.buffer,
                                             .offset = 0,
                                             .range = VK_WHOLE_SIZE},
                    vk::DescriptorBufferInfo{.buffer = *system.params[slot].buffer,
                                             .offset = 0,
                                             .range = sizeof(ParticleParams)},
                };
                std::array<vk::WriteDescriptorSet, 3> writes{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    writes[binding] = {
                        .dstSet = *system.computeSets[slot],
                        .dstBinding = binding,
                        .descriptorCount = 1,
                        .descriptorType = binding == 2
                                              ? vk::DescriptorType::eUniformBuffer
                                              : vk::DescriptorType::eStorageBuffer,
                        .pBufferInfo = &bufferInfos[binding]};
                }
                context.device().updateDescriptorSets(writes, nullptr);
            }
            auto renderSets = vk::raii::DescriptorSets(
                context.device(),
                vk::DescriptorSetAllocateInfo{.descriptorPool = *particleRenderPool,
                                              .descriptorSetCount = 1,
                                              .pSetLayouts = &*particleRenderLayout});
            system.renderSet = std::move(renderSets.front());
            const vk::DescriptorBufferInfo renderInfo{.buffer = *system.particles.buffer,
                                                      .offset = 0,
                                                      .range = VK_WHOLE_SIZE};
            context.device().updateDescriptorSets(
                vk::WriteDescriptorSet{.dstSet = *system.renderSet,
                                       .dstBinding = 0,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eStorageBuffer,
                                       .pBufferInfo = &renderInfo},
                nullptr);
        } catch (const vk::OutOfPoolMemoryError&) {
            log::error("Renderer: particle descriptor pool exhausted; "
                       "skipping particle system {}",
                       item.id);
            return nullptr;
        }
        if (capacity < config.maxParticles) {
            log::warn("Renderer: particle system {} capacity clamped {} -> {} by "
                      "device limits (storage range / workgroup count)",
                      item.id, config.maxParticles, capacity);
        }
        log::info("Renderer: particle system {} created, capacity {} ({} KiB state)",
                  item.id, capacity, capacity * 32 / 1024);
        return &particleSystems.emplace(item.id, std::move(system)).first->second;
    }

    void prepareParticles(const Frustum& frustum, const FrameData& data) {
        if (!data.particleSystems.empty() && !computeSupported) {
            if (!warnedComputeDisabled) {
                warnedComputeDisabled = true;
                log::warn("Renderer: {} particle system(s) requested but compute "
                          "is unavailable; particles disabled on this device",
                          data.particleSystems.size());
            }
            return;
        }
        // Clamp dt: a hitch (window drag, breakpoint) must not teleport
        // particles or burst-spawn a whole capacity at once.
        const float dt = std::isfinite(data.deltaTime)
                             ? std::clamp(data.deltaTime, 0.0f, 0.05f)
                             : 0.0f;
        frameParticleDt = dt;
        for (const ParticleDrawItem& item : data.particleSystems) {
            const ParticleComponent config = item.config.sanitized();
            GpuParticleSystem* system = ensureParticleSystem(item, config);
            if (!system) continue;
            system->lastSeenFrame = frameCounter;

            // Resolve authored local-space values into simulation
            // space. World-space systems simulate where they spawn
            // (trails behind a moving emitter); local-space systems
            // simulate around the origin and the billboard draw applies
            // the emitter world matrix.
            ParticleParams params;
            const glm::mat4& world = item.emitterWorld;
            glm::mat3 rotation{world};
            for (int column = 0; column < 3; ++column) {
                const float length = glm::length(rotation[column]);
                if (length > 1e-6f) rotation[column] /= length;
            }
            glm::vec3 direction = config.direction;
            if (config.worldSpace) {
                params.emitterBasis = glm::mat4{rotation};
                params.emitterPosition = {glm::vec3{world[3]}, 1.0f};
                direction = rotation * config.direction;
                const auto place = [&world](const glm::vec3& offset) {
                    return glm::vec3{world * glm::vec4{offset, 1.0f}};
                };
                params.attractor = {place(config.attractorOffset),
                                    config.attractorStrength};
                params.repulsor = {place(config.repulsorOffset),
                                   config.repulsorStrength};
                params.sphere = {place(config.sphereOffset), config.sphereRadius};
            } else {
                params.emitterBasis = glm::mat4{1.0f};
                params.emitterPosition = {0.0f, 0.0f, 0.0f, 1.0f};
                params.attractor = {config.attractorOffset, config.attractorStrength};
                params.repulsor = {config.repulsorOffset, config.repulsorStrength};
                params.sphere = {config.sphereOffset, config.sphereRadius};
            }
            const float directionLength = glm::length(direction);
            direction = directionLength > 1e-6f ? direction / directionLength
                                                : glm::vec3{0.0f, 1.0f, 0.0f};
            params.emitterDirection = {direction, config.speed};
            params.boxExtents = {config.boxExtents, 0.0f};
            params.gravityDrag = {config.gravity, config.drag};
            params.lifeParams = {config.lifetime, config.lifetimeJitter,
                                 config.speedJitter,
                                 glm::radians(config.coneAngleDegrees)};
            params.collideParams = {config.planeHeight, config.restitution,
                                    config.bounceFriction,
                                    static_cast<float>(static_cast<int>(config.shape))};
            params.flags = {config.seed, config.looping ? 1u : 0u,
                            config.collidePlane ? 1u : 0u, system->spawnSerial};
            std::memcpy(system->paramsMapped[frameIndex], &params, sizeof(params));

            PreparedParticles prepared;
            prepared.id = item.id;
            prepared.config = config;
            prepared.emitterWorld = item.emitterWorld;
            prepared.culled =
                !frustum.intersectsSphere(item.boundsCenter, item.boundsRadius);
            prepared.selected = item.selected;
            if (system->needsInit) {
                prepared.initialise = true;
                prepared.initialAlive = static_cast<std::uint32_t>(std::clamp(
                    std::round(config.estimatedAlive()), 0.0f,
                    static_cast<float>(system->capacity)));
                system->needsInit = false;
            }
            if (dt > 0.0f && config.looping && config.emissionRate > 0.0f) {
                system->spawnAccumulator +=
                    static_cast<double>(config.emissionRate) * dt;
                const auto budget = static_cast<std::uint32_t>(std::min(
                    std::floor(system->spawnAccumulator),
                    static_cast<double>(system->capacity)));
                system->spawnAccumulator -= budget;
                system->spawnAccumulator =
                    std::min(system->spawnAccumulator,
                             static_cast<double>(system->capacity));
                prepared.spawnBudget = budget;
                system->spawnSerial += budget;
            }
            preparedParticles.push_back(prepared);
        }
        // Purge systems whose entity disappeared (scene switch): after
        // ~10 s unseen, retire the buffers. Until then a returning
        // entity resumes its simulation where it left off.
        for (auto it = particleSystems.begin(); it != particleSystems.end();) {
            if (frameCounter - it->second.lastSeenFrame > 600) {
                retiredParticleSystems.push_back({std::move(it->second), 1});
                it = particleSystems.erase(it);
            } else {
                ++it;
            }
        }
    }

    GpuNBodySystem* ensureNBodySystem(const NBodyDrawItem& item,
                                      const NBodyComponent& config) {
        const std::uint32_t byStorage = static_cast<std::uint32_t>(
            context.maxStorageBufferRange() / 32);
        const std::uint64_t byWorkgroups =
            static_cast<std::uint64_t>(context.maxComputeWorkGroupCountX()) * 256u;
        const std::uint32_t capacity = std::max(
            1u, std::min({config.bodyCount, byStorage,
                          static_cast<std::uint32_t>(
                              std::min<std::uint64_t>(byWorkgroups, 0xffffffffull))}));
        const auto existing = nbodySystems.find(item.id);
        if (existing != nbodySystems.end() && existing->second.seed == config.seed &&
            existing->second.capacity == capacity) {
            return &existing->second;
        }
        if (existing != nbodySystems.end()) {
            retiredNBodySystems.push_back({std::move(existing->second), 1});
            nbodySystems.erase(existing);
        }
        GpuNBodySystem system;
        system.capacity = capacity;
        system.seed = config.seed;
        // Initial conditions on the CPU, uploaded once. The radius
        // fraction is remapped into [0.15, 0.8] and velocityMass.w set
        // to 1 so the shared billboard shader reads age/lifetime
        // sensibly (colour gradient without end fading); body mass is
        // uniform and travels in push constants instead.
        NBodyComponent initialConfig = config;
        initialConfig.bodyCount = capacity;
        std::vector<NBodyState> initial = generateNBodyInitialState(initialConfig);
        for (NBodyState& body : initial) {
            body.positionRadiusNorm.w = 0.15f + 0.65f * body.positionRadiusNorm.w;
            body.velocityMass.w = 1.0f;
        }
        system.state[0] = upload(initial.data(), initial.size() * sizeof(NBodyState),
                                 vk::BufferUsageFlagBits::eStorageBuffer);
        system.state[1] = createBuffer(
            context, static_cast<vk::DeviceSize>(capacity) * sizeof(NBodyState),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eDeviceLocal);
        try {
            for (std::size_t direction = 0; direction < 2; ++direction) {
                auto sets = vk::raii::DescriptorSets(
                    context.device(),
                    vk::DescriptorSetAllocateInfo{.descriptorPool = *nbodyPool,
                                                  .descriptorSetCount = 1,
                                                  .pSetLayouts = &*nbodyComputeLayout});
                system.computeSets[direction] = std::move(sets.front());
                const std::array bufferInfos{
                    vk::DescriptorBufferInfo{
                        .buffer = *system.state[direction].buffer,
                        .offset = 0,
                        .range = VK_WHOLE_SIZE},
                    vk::DescriptorBufferInfo{
                        .buffer = *system.state[1 - direction].buffer,
                        .offset = 0,
                        .range = VK_WHOLE_SIZE},
                };
                std::array<vk::WriteDescriptorSet, 2> writes{};
                for (std::uint32_t binding = 0; binding < 2; ++binding) {
                    writes[binding] = {.dstSet = *system.computeSets[direction],
                                       .dstBinding = binding,
                                       .descriptorCount = 1,
                                       .descriptorType =
                                           vk::DescriptorType::eStorageBuffer,
                                       .pBufferInfo = &bufferInfos[binding]};
                }
                context.device().updateDescriptorSets(writes, nullptr);
                auto renderSets = vk::raii::DescriptorSets(
                    context.device(),
                    vk::DescriptorSetAllocateInfo{.descriptorPool = *particleRenderPool,
                                                  .descriptorSetCount = 1,
                                                  .pSetLayouts = &*particleRenderLayout});
                system.renderSets[direction] = std::move(renderSets.front());
                const vk::DescriptorBufferInfo renderInfo{
                    .buffer = *system.state[direction].buffer,
                    .offset = 0,
                    .range = VK_WHOLE_SIZE};
                context.device().updateDescriptorSets(
                    vk::WriteDescriptorSet{.dstSet = *system.renderSets[direction],
                                           .dstBinding = 0,
                                           .descriptorCount = 1,
                                           .descriptorType =
                                               vk::DescriptorType::eStorageBuffer,
                                           .pBufferInfo = &renderInfo},
                    nullptr);
            }
        } catch (const vk::OutOfPoolMemoryError&) {
            log::error("Renderer: N-body descriptor pool exhausted; skipping system {}",
                       item.id);
            return nullptr;
        }
        if (capacity < config.bodyCount) {
            log::warn("Renderer: N-body system {} body count clamped {} -> {} by "
                      "device limits",
                      item.id, config.bodyCount, capacity);
        }
        log::info("Renderer: N-body system {} created, {} bodies ({} KiB x2 state)",
                  item.id, capacity, capacity * 32 / 1024);
        return &nbodySystems.emplace(item.id, std::move(system)).first->second;
    }

    void prepareNBody(const Frustum& frustum, const FrameData& data) {
        if (!data.nbodySystems.empty() && !nbodySupported) {
            if (!warnedNBodyDisabled) {
                warnedNBodyDisabled = true;
                log::warn("Renderer: {} N-body system(s) requested but compute "
                          "support is insufficient; N-body disabled",
                          data.nbodySystems.size());
            }
            return;
        }
        const float dt = std::isfinite(data.deltaTime)
                             ? std::clamp(data.deltaTime, 0.0f, 0.05f)
                             : 0.0f;
        for (const NBodyDrawItem& item : data.nbodySystems) {
            const NBodyComponent config = item.config.sanitized();
            GpuNBodySystem* system = ensureNBodySystem(item, config);
            if (!system) continue;
            system->lastSeenFrame = frameCounter;
            PreparedNBody prepared;
            prepared.id = item.id;
            prepared.config = config;
            prepared.emitterWorld = item.emitterWorld;
            prepared.culled =
                !frustum.intersectsSphere(item.boundsCenter, item.boundsRadius);
            prepared.dtPerSubstep =
                dt * config.timeScale / static_cast<float>(config.substeps);
            preparedNBody.push_back(prepared);
        }
        for (auto it = nbodySystems.begin(); it != nbodySystems.end();) {
            if (frameCounter - it->second.lastSeenFrame > 600) {
                retiredNBodySystems.push_back({std::move(it->second), 1});
                it = nbodySystems.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Upload new meshes/textures and prepare M9 work before recording;
    // synchronous uploads submit their own work and must never happen
    // mid-recording. Called after the current slot's fence wait.
    void prepareUploads(const FrameData& data) {
        // Destroy buffers retired by a replacement (dynamic-mesh
        // resize, particle seed/capacity change) once every frame that
        // could read them has finished: this call happens after the
        // current slot's fence wait, so an entry retired during the
        // previous frame is safe.
        std::erase_if(retiredMeshes, [](RetiredMesh& retired) {
            return --retired.framesLeft <= 0;
        });
        std::erase_if(retiredParticleSystems, [](RetiredParticles& retired) {
            return --retired.framesLeft <= 0;
        });
        std::erase_if(retiredNBodySystems, [](RetiredNBody& retired) {
            return --retired.framesLeft <= 0;
        });
        ++frameCounter;
        pendingStreamCopies.clear();
        preparedInstanced.clear();
        preparedParticles.clear();
        preparedNBody.clear();
        frameStreamedBytes = 0;
        frameDynamicUploads = 0;
        frameDynamicUploadMs = 0.0;
        frameParticleDt = 0.0f;

        Frame& frame = frames[frameIndex];
        ensureStreamCapacity(frame, estimateStreamBytes(data));
        frame.streamOffset = 0;
        frame.instancePool.reset(); // last use of this slot has finished

        const Frustum frustum{data.projection * data.view};
        for (const DrawItem& item : data.items) {
            streamOrUploadMesh(frame, item.mesh);
            (void)materialSet(item.material);
        }
        for (const InstancedDrawItem& item : data.instancedItems) {
            streamOrUploadMesh(frame, item.mesh);
            (void)materialSet(item.material);
            prepareInstancedItem(frame, frustum, item);
        }
        prepareParticles(frustum, data);
        prepareNBody(frustum, data);
    }

    // --- GPU timestamp queries ---------------------------------------------
    // One pool per frame slot, two timestamps around the recorded work.
    // Results are read back when the slot is reused (its fence has already
    // signalled, so they are ready; the read is still non-blocking and a
    // not-ready result simply keeps the previous measurement).

    void readTimestamps(Frame& frame) {
        if (!frame.timestampsWritten || !*frame.timestamps) return;
        std::array<std::uint64_t, 4> values{};
        const vk::Result result = frame.timestamps.getResults(
            0, 4, sizeof(values), values.data(), sizeof(std::uint64_t),
            vk::QueryResultFlagBits::e64); // no eWait: never block on this
        if (result != vk::Result::eSuccess) return; // not ready yet; keep last
        const auto toMs = [this](std::uint64_t begin, std::uint64_t end) {
            std::uint64_t delta = end - begin;
            const std::uint32_t bits = context.timestampValidBits();
            if (bits < 64) delta &= (std::uint64_t{1} << bits) - 1; // wrap mask
            return static_cast<float>(static_cast<double>(delta) *
                                      static_cast<double>(context.timestampPeriod()) /
                                      1.0e6);
        };
        gpuFrameMs = toMs(values[0], values[3]);
        gpuComputeMs = toMs(values[1], values[2]);
        gpuTimeMeasured = true;
        computeTimeMeasured = true;
        stats.gpuTimeAvailable = true;
        stats.gpuFrameMs = gpuFrameMs;
        stats.gpuComputeTimeAvailable = true;
        stats.gpuComputeMs = gpuComputeMs;
    }

    // Call just after commands.begin(): reset, then stamp the start.
    // Queries 1/2 (compute start/end) are stamped in recordCompute.
    void beginTimestamps(const vk::raii::CommandBuffer& commands, Frame& frame) {
        if (!*frame.timestamps) return;
        commands.resetQueryPool(*frame.timestamps, 0, 4);
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *frame.timestamps, 0);
    }

    // Call just before commands.end().
    void endTimestamps(const vk::raii::CommandBuffer& commands, Frame& frame) {
        if (!*frame.timestamps) return;
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, *frame.timestamps,
                                 3);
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
    // Bloom layout/pool must be declared before `frames`: the per-slot
    // bloom descriptor sets live in Frame, and RAII destruction runs in
    // reverse declaration order, so the sets must be freed while their
    // pool still exists (validation caught the opposite order).
    vk::raii::DescriptorSetLayout bloomLayout{nullptr};
    vk::raii::DescriptorPool bloomPool{nullptr};
    vk::raii::PipelineLayout bloomPipelineLayout{nullptr};
    vk::raii::Sampler sampler{nullptr};
    vk::raii::Sampler shadowSampler{nullptr}; // clamp-to-border, white border
    vk::raii::Sampler cubeShadowSampler{nullptr}; // clamp-to-edge, point cubes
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
    vk::raii::Pipeline bloomPipeline{nullptr};
    // MSAA (M10): supported mask from queryMsaaMask, the sample count
    // the scene pipelines were built with, and this frame's sanitised
    // post settings (decided in planPost, consumed by recordScene).
    std::uint32_t supportedMsaaMask = 1u << 1;
    std::uint32_t currentMsaaSamples = 1;
    PostSettings framePost;
    bool frameBloomActive = false;
    bool warnedMsaaClamp = false;
    vk::raii::Pipeline shadowPipeline{nullptr};
    vk::raii::Pipeline shadowCubePipeline{nullptr};
    // M9 compute/particles/instancing. Layouts and pools are
    // format-independent (created once); the graphics pipelines are
    // rebuilt with the rest in createPipelines.
    bool computeSupported = false;
    std::uint32_t particleWorkgroupSize = 256;
    vk::raii::DescriptorSetLayout computeLayout{nullptr};
    vk::raii::DescriptorSetLayout particleRenderLayout{nullptr};
    vk::raii::DescriptorSetLayout instanceLayout{nullptr};
    vk::raii::DescriptorPool computePool{nullptr};
    vk::raii::DescriptorPool particleRenderPool{nullptr};
    vk::raii::PipelineLayout computePipelineLayout{nullptr};
    vk::raii::PipelineLayout particlePipelineLayout{nullptr};
    vk::raii::PipelineLayout instancedPipelineLayout{nullptr};
    vk::raii::Pipeline particleComputePipeline{nullptr};
    vk::raii::Pipeline particleAdditivePipeline{nullptr};
    vk::raii::Pipeline particleAlphaPipeline{nullptr};
    vk::raii::Pipeline instancedOpaquePipeline{nullptr};
    vk::raii::Pipeline instancedDoubleSidedPipeline{nullptr};
    vk::raii::Pipeline instancedTransparentPipeline{nullptr};
    vk::raii::Pipeline instancedWireframePipeline{nullptr};
    vk::raii::Pipeline instancedLinePipeline{nullptr};
    vk::raii::Pipeline shadowInstancedPipeline{nullptr};
    vk::raii::Pipeline shadowCubeInstancedPipeline{nullptr};
    std::unordered_map<std::uint64_t, GpuParticleSystem> particleSystems;
    struct RetiredParticles {
        GpuParticleSystem system;
        int framesLeft = 1;
    };
    std::vector<RetiredParticles> retiredParticleSystems;
    // Per-frame prepared work, filled by prepareUploads and consumed
    // by recordScene. Pointers in preparedInstanced reference the
    // FrameData being recorded.
    std::vector<PreparedParticles> preparedParticles;
    std::vector<PreparedInstanced> preparedInstanced;
    std::vector<PendingStreamCopy> pendingStreamCopies;
    float frameParticleDt = 0.0f;
    std::uint64_t frameStreamedBytes = 0;
    std::uint32_t frameDynamicUploads = 0;
    double frameDynamicUploadMs = 0.0;
    std::uint64_t frameCounter = 0;
    bool warnedComputeDisabled = false;
    bool warnedInstanceClamp = false;
    bool warnedNBodyDisabled = false;
    bool nbodySupported = false;
    vk::raii::DescriptorSetLayout nbodyComputeLayout{nullptr};
    vk::raii::DescriptorPool nbodyPool{nullptr};
    vk::raii::PipelineLayout nbodyPipelineLayout{nullptr};
    vk::raii::Pipeline nbodyComputePipeline{nullptr};
    std::unordered_map<std::uint64_t, GpuNBodySystem> nbodySystems;
    struct RetiredNBody {
        GpuNBodySystem system;
        int framesLeft = 1;
    };
    std::vector<RetiredNBody> retiredNBodySystems;
    std::vector<PreparedNBody> preparedNBody;
    // Shadow maps (shared across frame slots; see createShadowMap) and
    // this frame's plan for them, decided in planShadows and consumed
    // by recordShadowPasses. One directional map, one 2D map per spot
    // slot, one cube (6 face views + cube sampling view) per point slot.
    GpuImage shadowMap;
    std::uint32_t shadowMapSizeCurrent = 0;
    vk::ImageLayout shadowLayout = vk::ImageLayout::eUndefined;
    struct SpotShadowMap {
        GpuImage image;
        std::uint32_t size = 0;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
    };
    std::array<SpotShadowMap, kMaxSpotShadowLights> spotShadowMaps;
    struct PointShadowMap {
        GpuImage cube; // view = cube sampling view
        std::array<vk::raii::ImageView, 6> faceViews{nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, nullptr};
        std::uint32_t size = 0;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
    };
    std::array<PointShadowMap, kMaxPointShadowLights> pointShadowMaps;
    GpuImage fallbackCube; // bound when shadows are unavailable
    struct SpotShadowPlan {
        bool active = false;
        int lightIndex = -1;
        glm::mat4 viewProjection{1.0f};
        std::uint32_t size = 0;
    };
    struct PointShadowPlan {
        bool active = false;
        int lightIndex = -1;
        std::array<glm::mat4, 6> viewProjection{};
        std::uint32_t size = 0;
        float nearPlane = 0.0f;
        float farPlane = 0.0f;
    };
    struct ShadowPlan {
        renderMath::ShadowSlotAssignment assignment;
        bool directionalActive = false;
        int directionalLight = -1;
        glm::mat4 directionalViewProjection{1.0f};
        std::uint32_t directionalSize = 0;
        std::array<SpotShadowPlan, kMaxSpotShadowLights> spot;
        std::array<PointShadowPlan, kMaxPointShadowLights> point;
    };
    ShadowPlan shadowPlan;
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
    bool computeTimeMeasured = false;
    float gpuComputeMs = 0.0f;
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
