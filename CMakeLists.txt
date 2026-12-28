cmake_minimum_required(VERSION 3.25)

project(Nebula VERSION 0.10.0 LANGUAGES CXX)

# Nebula's own root, correct even when Nebula is a subproject
# (examples/minimal, examples/physics-orbit) where CMAKE_SOURCE_DIR
# points at the example. M10 fix: the examples did not build before.
set(NEBULA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# "MinGW Makefiles" is single-config: without this an unspecified build has no -g and no -O.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(NEBULA_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(NEBULA_BUILD_SANDBOX "Build the sandbox editor/demo" ${PROJECT_IS_TOP_LEVEL})
option(NEBULA_BUILD_EDITOR "Build the Dear ImGui visual editor" ${PROJECT_IS_TOP_LEVEL})

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

include(cmake/NebulaDependencies.cmake)
include(cmake/NebulaTargets.cmake)
include(cmake/NebulaShaders.cmake)

if(NEBULA_BUILD_EDITOR)
    # Dear ImGui, vendored unmodified (see third_party/imgui/README-nebula.md).
    # Only the core and the SDL3 + Vulkan backends are compiled. SYSTEM
    # includes and -w: vendored code is not held to Nebula's warning set.
    add_library(nebula_imgui STATIC
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
        third_party/imgui/backends/imgui_impl_sdl3.cpp
        third_party/imgui/backends/imgui_impl_vulkan.cpp
    )
    add_library(nebula::imgui ALIAS nebula_imgui)
    target_include_directories(nebula_imgui SYSTEM PUBLIC
        "${NEBULA_SOURCE_DIR}/third_party/imgui"
        "${NEBULA_SOURCE_DIR}/third_party/imgui/backends"
    )
    # The Vulkan backend loads function pointers through SDL's loader
    # (ImGui_ImplVulkan_LoadFunctions) instead of linking the Vulkan loader,
    # like the rest of Nebula. PUBLIC so includers of imgui_impl_vulkan.h
    # see the same configuration.
    target_compile_definitions(nebula_imgui PUBLIC IMGUI_IMPL_VULKAN_NO_PROTOTYPES)
    target_link_libraries(nebula_imgui PRIVATE SDL3::SDL3 nebula_vulkan)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(nebula_imgui PRIVATE -w)
    elseif(MSVC)
        target_compile_options(nebula_imgui PRIVATE /W0)
    endif()
endif()

add_subdirectory(engine)
if(NEBULA_BUILD_SANDBOX)
    add_subdirectory(sandbox)
endif()
# The editor application lives in editor/; the EXISTS guard keeps an
# editor-ON configure working in a tree where it has not landed yet.
if(NEBULA_BUILD_EDITOR AND EXISTS "${NEBULA_SOURCE_DIR}/editor/CMakeLists.txt")
    add_subdirectory(editor)
endif()

if(NEBULA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
