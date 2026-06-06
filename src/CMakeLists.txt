cmake_minimum_required(VERSION 3.10)
project(LightFieldProject LANGUAGES CXX CUDA)

set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-13")
set(CMAKE_CUDA_ARCHITECTURES 86)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDA REQUIRED)
if(NOT CUDA_FOUND)
    message(FATAL_ERROR "CUDA not found. Please install CUDA.")
endif()

set(SOURCE_FILES
    LightFieldLoader.cpp
    main.cpp
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CUDA_SOURCE_FILES dct_kernel.cu)

add_executable(${PROJECT_NAME} ${SOURCE_FILES} ${CUDA_SOURCE_FILES})

target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -O3
        -lnvToolsExt
    >
)

# CUDA settings
set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_ARCHITECTURES native)
