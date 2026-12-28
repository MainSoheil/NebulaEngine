# Compile GLSL shaders to SPIR-V with glslc and embed them as C++ byte arrays.
# Embedding means the executable works from any working directory and never
# fails to find its shaders; the .vert/.frag sources stay the editable truth.
#
# glslc comes from the Vulkan SDK (Bin/glslc.exe on Windows) or the system
# package manager on Linux (shaderc / glslang-tools provide it).

find_program(NEBULA_GLSLC
    NAMES glslc glslc.exe
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
)
if(NOT NEBULA_GLSLC)
    message(FATAL_ERROR
        "glslc not found. It ships with the Vulkan SDK (check VULKAN_SDK) "
        "or install shaderc/glslang-tools on Linux.")
endif()
message(STATUS "Nebula: glslc at ${NEBULA_GLSLC}")

set(NEBULA_SHADER_DIR "${CMAKE_BINARY_DIR}/generated/shaders")
file(MAKE_DIRECTORY "${NEBULA_SHADER_DIR}")

# nebula_add_shader(<source> <array-name>) -> generated header in NEBULA_SHADER_HEADERS
function(nebula_add_shader source array_name)
    get_filename_component(file_name "${source}" NAME)
    set(spv "${NEBULA_SHADER_DIR}/${file_name}.spv")
    set(header "${NEBULA_SHADER_DIR}/${file_name}.spv.hpp")
    add_custom_command(
        OUTPUT "${header}"
        COMMAND "${NEBULA_GLSLC}" --target-env=vulkan1.3 -O "${source}" -o "${spv}"
        COMMAND "${CMAKE_COMMAND}"
                -DINPUT=${spv} -DOUTPUT=${header} -DNAME=${array_name}
                -P "${NEBULA_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        DEPENDS "${source}" "${NEBULA_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        COMMENT "Compiling shader ${file_name}"
        VERBATIM
    )
    set(NEBULA_SHADER_HEADERS ${NEBULA_SHADER_HEADERS} "${header}" PARENT_SCOPE)
endfunction()
