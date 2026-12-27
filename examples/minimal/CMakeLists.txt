cmake_minimum_required(VERSION 3.25)
project(NebulaMinimalExample LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point this at your Nebula checkout if it is not two directories up:
#   cmake -S . -B build -DNEBULA_DIR=C:/path/to/NebulaEngine
set(NEBULA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "Nebula Engine source directory")

set(NEBULA_BUILD_TESTS OFF)
set(NEBULA_BUILD_SANDBOX OFF)
add_subdirectory("${NEBULA_DIR}" nebula-build)

add_executable(minimal_example main.cpp)
target_link_libraries(minimal_example PRIVATE nebula::engine)
