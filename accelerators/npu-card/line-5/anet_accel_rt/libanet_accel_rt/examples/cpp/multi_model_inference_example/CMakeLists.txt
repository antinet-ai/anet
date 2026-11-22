cmake_minimum_required(VERSION 3.5.0)

project(anet_accel_rt-examples-cpp-multi-model-inference)

find_package(AnetAccelRT 5 REQUIRED)

add_executable(cpp_multi_model_inference_example multi_model_inference_example.cpp)
target_link_libraries(cpp_multi_model_inference_example PRIVATE AnetAccelRT::libanet_accel_rt)

if (WIN32)
    target_compile_options(cpp_multi_model_inference_example PRIVATE
        /wd4201 /wd4251
    )
endif()

set_target_properties(cpp_multi_model_inference_example PROPERTIES CXX_STANDARD 17)
