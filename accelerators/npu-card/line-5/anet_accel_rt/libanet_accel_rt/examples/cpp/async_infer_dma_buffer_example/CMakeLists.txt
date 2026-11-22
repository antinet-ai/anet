cmake_minimum_required(VERSION 3.5.0)

project(anet_accel_rt-examples-cpp-async-infer-dma-buffer)

if (NOT UNIX)
    message(FATAL_ERROR "The Async Infer using DMA Buffer Example is only available on UNIX systems")
endif()

find_package(AnetAccelRT 5 REQUIRED)

add_executable(cpp_async_infer_dma_buffer_example async_infer_dma_buffer_example.cpp)
target_link_libraries(cpp_async_infer_dma_buffer_example PRIVATE AnetAccelRT::libanet_accel_rt)

set_target_properties(cpp_async_infer_dma_buffer_example PROPERTIES CXX_STANDARD 17)
