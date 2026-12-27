# Third-party dependencies. No machine-specific paths belong in this file:
# they come from CMakePresets.json (CMAKE_PREFIX_PATH) and the VULKAN_SDK environment variable.

# --- SDL3 --------------------------------------------------------------------
find_package(SDL3 3.2 CONFIG REQUIRED)
message(STATUS "Nebula: SDL3 ${SDL3_VERSION} from ${SDL3_DIR}")

# The Vulkan SDK's Include folder can contain its own SDL3/ headers. Keeping SDL's
# headers on -I (not -isystem) makes the compiler search them first, so headers
# always match the SDL3 library we link. (SDL's package does this too; we don't rely on it.)
set_property(TARGET SDL3::Headers PROPERTY SYSTEM OFF)

# --- Vulkan (headers only) ---------------------------------------------------
# We never link vulkan-1: SDL loads the loader DLL at runtime and hands us
# vkGetInstanceProcAddr. This avoids the MSVC .lib vs MinGW .dll.a problem entirely.
find_package(Vulkan REQUIRED)
if(Vulkan_VERSION VERSION_LESS 1.3)
    message(FATAL_ERROR "Nebula needs Vulkan headers 1.3 or newer, found ${Vulkan_VERSION}")
endif()
message(STATUS "Nebula: Vulkan headers ${Vulkan_VERSION} from ${Vulkan_INCLUDE_DIRS}")

add_library(nebula_vulkan INTERFACE)
target_link_libraries(nebula_vulkan INTERFACE Vulkan::Headers)
target_compile_definitions(nebula_vulkan INTERFACE
    VK_NO_PROTOTYPES                    # a direct vkXxx() call becomes a compile error
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS   # allows C++20 designated initializers
    VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0 # SDL loads the DLL; we pass the function pointer in
)

# --- GLM ----------------------------------------------------------------------
# Shipped inside the Vulkan SDK ("GLM headers" component). Header only.
find_path(NEBULA_GLM_INCLUDE_DIR glm/glm.hpp
    HINTS ${Vulkan_INCLUDE_DIRS} ENV VULKAN_SDK ${CMAKE_PREFIX_PATH}
    PATH_SUFFIXES Include include
)
if(NOT NEBULA_GLM_INCLUDE_DIR)
    message(FATAL_ERROR "glm/glm.hpp not found. On Windows install the GLM component of the "
                        "Vulkan SDK and check VULKAN_SDK; on Linux install libglm-dev. "
                        "Or pass -DNEBULA_GLM_INCLUDE_DIR=<dir>.")
endif()

add_library(nebula_glm INTERFACE)
target_include_directories(nebula_glm SYSTEM INTERFACE "${NEBULA_GLM_INCLUDE_DIR}")
# These change matrix behaviour, so they must be identical in every translation unit.
target_compile_definitions(nebula_glm INTERFACE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE   # Vulkan clip-space depth is [0, 1], not OpenGL's [-1, 1]
)
