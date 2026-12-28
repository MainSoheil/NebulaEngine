nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/mesh.vert" kMeshVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/mesh.frag" kMeshFragSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/fullscreen.vert" kFullscreenVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/sky.frag" kSkyFragSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/tonemap.frag" kTonemapFragSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/bloom.frag" kBloomFragSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/shadow.vert" kShadowVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/particles.comp" kParticlesCompSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/particles.vert" kParticlesVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/particles.frag" kParticlesFragSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/instanced.vert" kInstancedVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/shadow-instanced.vert" kShadowInstancedVertSpv)
nebula_add_shader("${NEBULA_SOURCE_DIR}/assets/shaders/nbody.comp" kNBodyCompSpv)

add_library(nebula_engine STATIC
    src/assets/ModelImporter.cpp
    src/core/Application.cpp
    src/core/FixedTimestep.cpp
    src/core/Log.cpp
    src/editor/Editor.cpp
    src/editor/Gizmo.cpp
    src/physics/Deformable.cpp
    src/physics/Physics.cpp
    src/physics/PhysicsScene.cpp
    src/platform/sdl/VulkanBridge.cpp
    src/platform/sdl/Window.cpp
    src/renderer/Frustum.cpp
    src/renderer/Instancing.cpp
    src/renderer/NBody.cpp
    src/renderer/Particles.cpp
    src/renderer/Mesh.cpp
    src/renderer/Texture.cpp
    src/renderer/Validation.cpp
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
    PRIVATE src "${NEBULA_SHADER_DIR}" "${NEBULA_SOURCE_DIR}/third_party/stb"
            "${NEBULA_SOURCE_DIR}/third_party/cgltf"
)

# PRIVATE: code that uses the engine cannot include SDL or Vulkan headers by accident.
target_link_libraries(nebula_engine
    PUBLIC  nebula_glm
    PRIVATE SDL3::SDL3 nebula_vulkan
)

if(NEBULA_BUILD_EDITOR)
    # The ImGui integration (EditorUi) is part of the engine only when the
    # editor is built; without it the engine has no ImGui dependency at all.
    target_sources(nebula_engine PRIVATE src/editor/ImGuiLayer.cpp)
    target_link_libraries(nebula_engine PRIVATE nebula_imgui)
endif()

nebula_set_warnings(nebula_engine)
