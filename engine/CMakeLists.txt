add_library(nebula_engine STATIC
    src/core/Application.cpp
    src/core/FixedTimestep.cpp
    src/core/Log.cpp
    src/platform/sdl/VulkanBridge.cpp
    src/platform/sdl/Window.cpp
    src/renderer/vulkan/Renderer.cpp
    src/renderer/vulkan/Swapchain.cpp
    src/renderer/vulkan/VulkanContext.cpp
)
add_library(nebula::engine ALIAS nebula_engine)

target_include_directories(nebula_engine
    PUBLIC include
    PRIVATE src
)

# PRIVATE: code that uses the engine cannot include SDL or Vulkan headers by accident.
target_link_libraries(nebula_engine
    PUBLIC  nebula_glm
    PRIVATE SDL3::SDL3 nebula_vulkan
)

nebula_set_warnings(nebula_engine)
