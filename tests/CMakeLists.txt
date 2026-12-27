# Tests cover logic that needs no window and no GPU.
add_executable(nebula_tests core/FixedTimestepTests.cpp)
target_link_libraries(nebula_tests PRIVATE nebula::engine)
nebula_setup_executable(nebula_tests)
add_test(NAME nebula_tests COMMAND nebula_tests)

add_executable(nebula_engine_tests engine/EngineTests.cpp)
target_link_libraries(nebula_engine_tests PRIVATE nebula::engine)
nebula_setup_executable(nebula_engine_tests)
add_test(NAME nebula_engine_tests COMMAND nebula_engine_tests)
