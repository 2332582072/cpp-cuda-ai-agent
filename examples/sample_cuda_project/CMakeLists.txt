cmake_minimum_required(VERSION 3.18)
project(sample_cuda_project LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDA REQUIRED)
find_package(Threads REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/src)

add_executable(sample_app
    src/main.cu
    src/fft_pipeline.cu
    src/udp_receiver.cpp
    src/shared_memory.cpp
    src/i2c_controller.cpp
)

target_link_libraries(sample_app
    ${CUDA_LIBRARIES}
    ${CUDA_cufft_LIBRARY}
    Threads::Threads
    pthread
    rt
)
