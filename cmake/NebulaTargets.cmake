# Small helpers shared by all Nebula targets.

function(nebula_set_warnings target)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
    endif()
endfunction()

# Call on every executable.
function(nebula_setup_executable target)
    nebula_set_warnings(${target})

    if(MINGW)
        # Statically link libstdc++, libgcc and winpthread. Otherwise the exe can pick up
        # an older copy of these DLLs from another program on PATH and fail to start.
        # SDL3 stays a DLL because it is linked through its import library.
        target_link_options(${target} PRIVATE -static)
    endif()

    if(WIN32)
        # Put SDL3.dll next to the exe.
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:${target}> $<TARGET_FILE_DIR:${target}>
            COMMAND_EXPAND_LISTS
        )
    endif()
endfunction()
