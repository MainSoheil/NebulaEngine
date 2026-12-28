# Nebula visual editor (M4): Dear ImGui panels over nebula::Editor logic.
# A console executable on purpose (no WIN32 flag): log and validation output
# must stay visible, exactly like the sandbox.
#
# nebula_imgui is provided by the engine build when NEBULA_BUILD_EDITOR is on;
# it carries the ImGui headers and the SDL3/Vulkan backends. This target only
# adds the panel/application code in src/main.cpp.
add_executable(nebula_editor src/main.cpp)
target_link_libraries(nebula_editor PRIVATE nebula::engine nebula_imgui)
nebula_setup_executable(nebula_editor)
