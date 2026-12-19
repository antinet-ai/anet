cmake_minimum_required(VERSION 3.5.0)

project(anet_accel_rt-examples-generative-chat)

find_package(AnetAccelRT 5 REQUIRED)

add_executable(chat_example chat.cpp)

target_link_libraries(chat_example PRIVATE AnetAccelRT::libanet_accel_rt)

if (WIN32)
    target_compile_options(chat_example PRIVATE
        /wd4201 /wd4251
    )
endif()

set_target_properties(chat_example PROPERTIES CXX_STANDARD 17)