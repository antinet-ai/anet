cmake_minimum_required(VERSION 3.5.0)

project(anet_accel_rt-examples-generative-vlm)

find_package(AnetAccelRT 5 REQUIRED)

add_executable(vlm_example vlm_example.cpp)

target_link_libraries(vlm_example PRIVATE AnetAccelRT::libanet_accel_rt)

if (WIN32)
    target_compile_options(vlm_example PRIVATE
        /wd4201 /wd4251
    )
endif()

set_target_properties(vlm_example PROPERTIES CXX_STANDARD 17)