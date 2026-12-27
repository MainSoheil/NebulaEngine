nebula_add_shader("${CMAKE_SOURCE_DIR}/assets/shaders/mesh.vert" kMeshVertSpv)
nebula_add_shader("${CMAKE_SOURCE_DIR}/assets/shaders/mesh.frag" kMeshFragSpv)

add_library(nebula_engine STATIC
    src/core/Application.cpp
    src/core/FixedTimestep.cpp
    src/core/Log.cpp
    src/editor/Editor.cpp
    src/platform/sdl/VulkanBridge.cpp
    src/platform/sdl/Window.cpp
    src/renderer/Frustum.cpp
    src/renderer/Mesh.cpp
    src/renderer/Texture.cpp
    src/renderer/vulkan/Renderer.cpp
    src/renderer/vulkan/Swapchain.cpp
    src/renderer/vulkan/VulkanContext.cpp
    src/scene/Camera.cpp
    src/scene/Scene.cpp
    src/scene/SceneSerializer.cpp
    src/scene/Transform.cpp
    ${NEBULA_SHADER_HEADERS}
)
add_library(nebula::engine ALIAS nebula_engine)

target_include_directories(nebula_engine
    PUBLIC include
    PRIVATE src "${NEBULA_SHADER_DIR}" "${CMAKE_SOURCE_DIR}/third_party/stb"
)

# PRIVATE: code that uses the engine cannot include SDL or Vulkan headers by accident.
target_link_libraries(nebula_engine
    PUBLIC  nebula_glm
    PRIVATE SDL3::SDL3 nebula_vulkan
)

nebula_set_warnings(nebula_engine)
