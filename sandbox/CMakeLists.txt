# A console executable on purpose (no WIN32 flag): log and validation output must be visible.
add_executable(nebula_sandbox src/main.cpp)
target_link_libraries(nebula_sandbox PRIVATE nebula::engine)
nebula_setup_executable(nebula_sandbox)
