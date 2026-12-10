cmake_minimum_required(VERSION 3.20)
project(level_zero_external_mmap_probe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_path(LEVEL_ZERO_INCLUDE_DIR
    NAMES level_zero/ze_api.h
    REQUIRED
)
find_library(LEVEL_ZERO_LOADER
    NAMES ze_loader
    REQUIRED
)

add_executable(l0_external_mmap_probe main.cpp)
target_include_directories(l0_external_mmap_probe PRIVATE ${LEVEL_ZERO_INCLUDE_DIR})
target_link_libraries(l0_external_mmap_probe PRIVATE ${LEVEL_ZERO_LOADER})
target_compile_options(l0_external_mmap_probe PRIVATE -Wall -Wextra -Wpedantic)
