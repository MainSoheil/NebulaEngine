cmake_minimum_required(VERSION 3.25)

project(Nebula VERSION 0.3.0 LANGUAGES CXX)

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

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

include(cmake/NebulaDependencies.cmake)
include(cmake/NebulaTargets.cmake)
include(cmake/NebulaShaders.cmake)

add_subdirectory(engine)
if(NEBULA_BUILD_SANDBOX)
    add_subdirectory(sandbox)
endif()

if(NEBULA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
