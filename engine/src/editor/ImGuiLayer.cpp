#include "nebula/editor/EditorUi.hpp"

#include "nebula/core/Log.hpp"
#include "nebula/platform/Window.hpp"
#include "nebula/renderer/FrameData.hpp"
#include "platform/sdl/VulkanBridge.hpp"
#include "renderer/vulkan/RendererImpl.hpp"

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

// Dear ImGui integration (M4). This file is the one place where ImGui, SDL
// and Vulkan meet; the public header (EditorUi.hpp) exposes none of them.
//
// Frame flow and ownership:
// - The editor app builds panels between beginFrame() and render().
// - render() records ONE command buffer: scene into the renderer's
//   offscreen viewport image, barrier to shader-read, ImGui draw data into
//   the swapchain image (dynamic rendering, no render pass), barrier to
//   present. Submission/present reuse the renderer's frame slots, fences
//   and semaphores, so editor and sandbox frames synchronise identically.
// - Window and Renderer must outlive EditorUi: the backends hold the SDL
//   window and Vulkan device, and the viewport image belongs to the
//   renderer. Destroy EditorUi first.
namespace nebula {
namespace {

// The Vulkan backend reports errors through a plain function pointer with
// no user data. Throwing is right while running (never swallow a Vulkan
// error), but a throw out of backend shutdown inside ~EditorUi would
// terminate the process, so shutdown flips this flag to log-only first.
// One EditorUi (one ImGui context) exists at a time, so a file-scope flag
// is honest rather than a limitation.
std::atomic<bool> g_backendShuttingDown{false};

void checkVkResult(VkResult result) {
    if (result == VK_SUCCESS) return;
    log::error("ImGui Vulkan backend: VkResult {}", static_cast<int>(result));
    if (!g_backendShuttingDown.load())
        throw std::runtime_error("Dear ImGui Vulkan backend failed (see log)");
}

struct LoaderState {
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    VkInstance instance;
};

// Function loader for ImGui_ImplVulkan_LoadFunctions: everything resolves
// through the loader SDL opened, so we still never link vulkan-1. The
// backend asks for the KHR dynamic-rendering entry points; when the device
// extension is unavailable those names may not resolve, so fall back to
// the identical core Vulkan 1.3 functions (same signatures, feature
// already enabled through the 1.3 feature struct).
PFN_vkVoidFunction loadVulkanFunction(const char* name, void* userData) {
    const auto* state = static_cast<const LoaderState*>(userData);
    if (PFN_vkVoidFunction function = state->getInstanceProcAddr(state->instance, name))
        return function;
    const std::string_view requested{name};
    if (requested == "vkCmdBeginRenderingKHR")
        return state->getInstanceProcAddr(state->instance, "vkCmdBeginRendering");
    if (requested == "vkCmdEndRenderingKHR")
        return state->getInstanceProcAddr(state->instance, "vkCmdEndRendering");
    return nullptr;
}

} // namespace

struct EditorUi::Impl {
    Impl(Window& targetWindow, Renderer::Impl* rendererImpl)
        : window(targetWindow), renderer(rendererImpl) {}

    // Apply a pending viewport size and keep the ImGui descriptor in sync
    // with the renderer's viewport image. Called from beginFrame() (and
    // from render() only to create the very first target), so the
    // descriptor the panels put into this frame's draw data is never the
    // one being freed: recreating after ImGui::Render() would leave draw
    // commands referencing a destroyed image view. The one-frame latency
    // the header promises is preserved — a size reported while building
    // panels applies at the next beginFrame(), and the image is simply
    // stretched for that one frame.
    void applyPendingViewport() {
        if (window.minimized() || window.pixelSize().width == 0) return;
        Extent desired = pendingViewport;
        if (desired.width == 0 || desired.height == 0) desired = renderer->viewportExtent();
        if ((desired.width == 0 || desired.height == 0) && renderer->swapchain) {
            const vk::Extent2D extent = renderer->swapchain->extent();
            desired = {extent.width, extent.height};
        }
        if (desired.width == 0 || desired.height == 0) return;

        const bool needsRecreate =
            !renderer->viewportIsReady() || desired != renderer->viewportExtent();
        const bool descriptorStale =
            viewportDescriptor != VK_NULL_HANDLE &&
            descriptorGeneration != renderer->viewportGeneration;
        if (!needsRecreate && !descriptorStale && viewportDescriptor != VK_NULL_HANDLE) return;

        // Resize-time only: wait for the GPU, drop the old descriptor, then
        // recreate the image and register the new one. Order matters — the
        // descriptor must not outlive the image view it references.
        renderer->waitIdle();
        if (viewportDescriptor != VK_NULL_HANDLE) {
            ImGui_ImplVulkan_RemoveTexture(viewportDescriptor);
            viewportDescriptor = VK_NULL_HANDLE;
        }
        if (needsRecreate) renderer->resizeViewport(desired);
        viewportDescriptor = ImGui_ImplVulkan_AddTexture(
            static_cast<VkSampler>(*renderer->viewportSampler),
            static_cast<VkImageView>(*renderer->viewportView),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        if (viewportDescriptor == VK_NULL_HANDLE)
            throw std::runtime_error("ImGui_ImplVulkan_AddTexture failed for the viewport");
        descriptorGeneration = renderer->viewportGeneration;
    }

    Window& window;
    Renderer::Impl* renderer; // owned by Renderer, which outlives EditorUi
    bool contextCreated = false;
    bool sdlBackend = false;
    bool vulkanBackend = false;
    bool inFrame = false;
    Extent pendingViewport; // panel size reported via setViewportExtent()
    VkDescriptorSet viewportDescriptor = VK_NULL_HANDLE;
    std::uint64_t descriptorGeneration = 0;
    // The backend keeps a pointer to this format inside its copy of
    // PipelineRenderingCreateInfo, so it must outlive the backend.
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    std::string screenshotPath;
};

EditorUi::EditorUi(Window& window, Renderer& renderer)
    : impl_(std::make_unique<Impl>(window, renderer.impl_.get())) {
    Renderer::Impl& impl = *impl_->renderer;
    try {
        // The backend needs the swapchain format and image count up front.
        // Starting minimized is survivable: fall back to the format the
        // renderer itself assumes before its first swapchain, and the
        // usual image count. If the real swapchain later turns out to use
        // a different format, render() logs it (the ImGui pipeline would
        // need rebuilding, which the backend cannot do in place).
        const bool haveSwapchain = impl.ensureSwapchain();
        impl_->colorFormat = static_cast<VkFormat>(
            haveSwapchain ? impl.swapchain->format() : vk::Format::eB8G8R8A8Srgb);
        const std::uint32_t imageCount =
            haveSwapchain ? std::max(2u, impl.swapchain->imageCount()) : 2u;
        if (!haveSwapchain)
            log::warn("EditorUi: no swapchain yet (minimized?); assuming format "
                      "B8G8R8A8Srgb for the ImGui pipeline");

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        impl_->contextCreated = true;
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        // Deliberately no ImGuiConfigFlags_ViewportsEnable: panels stay
        // inside the one SDL window, so there is exactly one swapchain and
        // one present path to reason about.
        ImGui::StyleColorsDark();
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 4.0f;
        style.FrameRounding = 3.0f;
        style.GrabRounding = 3.0f;
        style.ScrollbarRounding = 3.0f;

        LoaderState loader{platform::vulkanGetInstanceProcAddr(),
                           static_cast<VkInstance>(*impl.context.instance())};
        if (!ImGui_ImplVulkan_LoadFunctions(&loadVulkanFunction, &loader))
            throw std::runtime_error("ImGui_ImplVulkan_LoadFunctions failed");

        if (!ImGui_ImplSDL3_InitForVulkan(window.sdlHandle()))
            throw std::runtime_error("ImGui_ImplSDL3_InitForVulkan failed");
        impl_->sdlBackend = true;

        ImGui_ImplVulkan_InitInfo info{};
        info.Instance = loader.instance;
        info.PhysicalDevice = static_cast<VkPhysicalDevice>(*impl.context.physicalDevice());
        info.Device = static_cast<VkDevice>(*impl.context.device());
        info.QueueFamily = impl.context.queueFamily();
        info.Queue = static_cast<VkQueue>(*impl.context.queue());
        info.DescriptorPoolSize = 64; // font atlas + viewport + headroom
        info.MinImageCount = 2;
        info.ImageCount = imageCount;
        info.UseDynamicRendering = true;
        info.PipelineRenderingCreateInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
        info.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        info.PipelineRenderingCreateInfo.pColorAttachmentFormats = &impl_->colorFormat;
        info.CheckVkResultFn = &checkVkResult;
        if (!ImGui_ImplVulkan_Init(&info))
            throw std::runtime_error("ImGui_ImplVulkan_Init failed");
        impl_->vulkanBackend = true;

        // Every raw SDL event also goes to ImGui (mouse, keyboard, text,
        // resize). Cleared first thing in the destructor.
        window.setEventCallback([](const void* event) {
            ImGui_ImplSDL3_ProcessEvent(static_cast<const SDL_Event*>(event));
        });
        log::info("EditorUi: Dear ImGui {} with docking, dynamic rendering {}",
                  IMGUI_VERSION,
                  impl.context.dynamicRenderingExtension() ? "(KHR extension)"
                                                           : "(core 1.3 entry points)");
    } catch (...) {
        // A throwing constructor never runs the destructor: unwind whatever
        // was initialised, in reverse order, then rethrow.
        g_backendShuttingDown.store(true);
        window.setEventCallback({});
        if (impl_->vulkanBackend) ImGui_ImplVulkan_Shutdown();
        if (impl_->sdlBackend) ImGui_ImplSDL3_Shutdown();
        if (impl_->contextCreated) ImGui::DestroyContext();
        g_backendShuttingDown.store(false);
        throw;
    }
}

EditorUi::~EditorUi() {
    // Clear the event callback before anything else: no SDL event may reach
    // a backend that is shutting down. Then wait for the GPU (in-flight
    // frames may still sample the viewport image and font atlas), remove
    // the viewport descriptor, and shut the backends down in reverse
    // initialisation order. The viewport image itself belongs to the
    // renderer and is destroyed with it, after EditorUi.
    impl_->window.setEventCallback({});
    g_backendShuttingDown.store(true);
    try {
        impl_->renderer->waitIdle();
    } catch (const vk::SystemError&) {
        // Device already lost: nothing to wait for, destructors must not throw.
    }
    if (impl_->viewportDescriptor != VK_NULL_HANDLE && impl_->vulkanBackend)
        ImGui_ImplVulkan_RemoveTexture(impl_->viewportDescriptor);
    if (impl_->vulkanBackend) ImGui_ImplVulkan_Shutdown();
    if (impl_->sdlBackend) ImGui_ImplSDL3_Shutdown();
    if (impl_->contextCreated) ImGui::DestroyContext();
    g_backendShuttingDown.store(false);
}

void EditorUi::beginFrame() {
    if (impl_->inFrame) {
        log::error("EditorUi::beginFrame called twice without render(); ignoring");
        return;
    }
    // Resize the viewport target before panels build, so the texture id
    // they read this frame is the live one (see applyPendingViewport).
    impl_->applyPendingViewport();
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    impl_->inFrame = true;
}

void EditorUi::render(const FrameData& sceneFrame) {
    using Stage = vk::PipelineStageFlagBits2;
    using Access = vk::AccessFlagBits2;
    if (!impl_->inFrame) {
        log::error("EditorUi::render called without beginFrame(); ignoring");
        return;
    }
    impl_->inFrame = false;
    // Always end the ImGui frame, even when nothing will be presented:
    // leaving it open would corrupt the next beginFrame().
    ImGui::Render();
    ImDrawData* drawData = ImGui::GetDrawData();

    Renderer::Impl& impl = *impl_->renderer;
    if (impl_->window.minimized() || !impl.ensureSwapchain()) {
        // Minimized / zero extent: frame skipped, nothing presented. A
        // pending screenshot and viewport size stay pending for the first
        // presented frame.
        return;
    }
    if (static_cast<VkFormat>(impl.swapchain->format()) != impl_->colorFormat) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            log::error("EditorUi: swapchain format changed after ImGui init; "
                       "the UI pipeline format no longer matches");
        }
    }
    // First frame only: no descriptor exists yet, so creating the target
    // now cannot invalidate draw data (panels saw texture id 0 and drew
    // nothing for the viewport; next frame they get the real id).
    if (impl_->viewportDescriptor == VK_NULL_HANDLE) impl_->applyPendingViewport();
    if (!impl.viewportIsReady()) return; // cannot happen after the above

    const auto& device = impl.context.device();
    auto& frame = impl.frames[impl.frameIndex];
    constexpr auto forever = std::numeric_limits<std::uint64_t>::max();

    if (device.waitForFences(*frame.finished, vk::True, forever) != vk::Result::eSuccess)
        throw std::runtime_error("Waiting for the frame fence failed");
    impl.readTimestamps(frame);

    std::uint32_t imageIndex = 0;
    try {
        const auto acquired = impl.swapchain->handle().acquireNextImage(forever,
                                                                        *frame.imageAvailable);
        if (acquired.result == vk::Result::eSuboptimalKHR) impl.outOfDate = true;
        imageIndex = acquired.value;
    } catch (const vk::OutOfDateKHRError&) {
        impl.outOfDate = true; // recreated by ensureSwapchain() next frame
        return;
    }

    impl.prepareUploads(sceneFrame);
    device.resetFences(*frame.finished);
    impl.writeUniform(frame, sceneFrame);

    std::optional<renderer_detail::GpuBuffer> screenshot;
    if (!impl_->screenshotPath.empty()) {
        screenshot = impl.makeScreenshotBuffer();
        if (!screenshot) impl_->screenshotPath.clear();
    }

    frame.pool.reset();
    const auto& commands = frame.commands;
    commands.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    impl.beginTimestamps(commands, frame);

    // 1. Scene into the offscreen viewport image. Source stage/access
    //    describe last frame's ImGui sampling (fragment shader), or
    //    nothing on first use.
    const Extent viewport = impl.viewportExtent();
    const bool firstUse = impl.viewportLayout == vk::ImageLayout::eUndefined;
    const auto& viewportDepth = impl.viewportDepths[impl.frameIndex];
    impl.recordScene(frame, vk::Extent2D{viewport.width, viewport.height}, *impl.viewportImage,
                     *impl.viewportView, *viewportDepth.image, *viewportDepth.view,
                     impl.viewportLayout,
                     firstUse ? Stage::eTopOfPipe : Stage::eFragmentShader,
                     firstUse ? Access::eNone : Access::eShaderSampledRead, sceneFrame);
    renderer_detail::transition(commands, *impl.viewportImage,
                                vk::ImageLayout::eColorAttachmentOptimal,
                                vk::ImageLayout::eShaderReadOnlyOptimal,
                                Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite,
                                Stage::eFragmentShader, Access::eShaderSampledRead);
    impl.viewportLayout = vk::ImageLayout::eShaderReadOnlyOptimal;

    // 2. ImGui into the swapchain image. Contents discarded, cleared dark
    //    behind the panels; no depth attachment (ImGui does not use one).
    const vk::Image swapchainImage = impl.swapchain->image(imageIndex);
    renderer_detail::transition(commands, swapchainImage, vk::ImageLayout::eUndefined,
                                vk::ImageLayout::eColorAttachmentOptimal,
                                Stage::eColorAttachmentOutput, Access::eNone,
                                Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite);
    const vk::RenderingAttachmentInfo color{
        .imageView = impl.swapchain->view(imageIndex),
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eClear,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue = vk::ClearValue{vk::ClearColorValue{
            std::array<float, 4>{0.02f, 0.02f, 0.03f, 1.0f}}},
    };
    commands.beginRendering(vk::RenderingInfo{
        .renderArea = {{0, 0}, impl.swapchain->extent()},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color,
    });
    ImGui_ImplVulkan_RenderDrawData(drawData, static_cast<VkCommandBuffer>(*commands));
    commands.endRendering();

    if (screenshot) {
        impl.recordScreenshotCopy(commands, swapchainImage, *screenshot);
    } else {
        renderer_detail::transition(commands, swapchainImage,
                                    vk::ImageLayout::eColorAttachmentOptimal,
                                    vk::ImageLayout::ePresentSrcKHR,
                                    Stage::eColorAttachmentOutput,
                                    Access::eColorAttachmentWrite,
                                    Stage::eColorAttachmentOutput, Access::eNone);
    }
    impl.endTimestamps(commands, frame);
    commands.end();

    impl.submitAndPresent(frame, imageIndex);

    if (screenshot) {
        if (device.waitForFences(*frame.finished, vk::True, forever) == vk::Result::eSuccess)
            impl.saveScreenshot(impl_->screenshotPath, *screenshot, impl.swapchain->extent(),
                                impl.swapchain->format());
        impl_->screenshotPath.clear();
    }
    impl.frameIndex = (impl.frameIndex + 1) % renderer_detail::kFramesInFlight;
}

void EditorUi::requestScreenshot(std::string path) {
    impl_->screenshotPath = std::move(path);
}

std::uint64_t EditorUi::viewportTextureId() const {
    // VkDescriptorSet is the ImTextureID for this backend.
    return static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(impl_->viewportDescriptor));
}

Extent EditorUi::viewportExtent() const {
    return impl_->renderer->viewportExtent();
}

void EditorUi::setViewportExtent(Extent extent) {
    impl_->pendingViewport = extent;
}

bool EditorUi::wantCaptureMouse() const {
    return impl_->contextCreated && ImGui::GetIO().WantCaptureMouse;
}

bool EditorUi::wantCaptureKeyboard() const {
    return impl_->contextCreated && ImGui::GetIO().WantCaptureKeyboard;
}

float EditorUi::displayScale() const {
    return impl_->window.displayScale();
}

} // namespace nebula
