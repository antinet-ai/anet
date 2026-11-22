cmake_minimum_required(VERSION 3.5.0)

find_package(Threads REQUIRED)
set(THREADS_PREFER_PTHREAD_FLAG ON)

find_package(AnetAccelRT 4.24.0 EXACT REQUIRED)

add_executable(cpp_switch_network_groups_manually_example switch_network_groups_manually_example.cpp)
target_link_libraries(cpp_switch_network_groups_manually_example PRIVATE AnetAccelRT::libanet_accel_rt Threads::Threads)

if(WIN32)
    target_compile_options(cpp_switch_network_groups_manually_example PRIVATE
        /DWIN32_LEAN_AND_MEAN
        /DNOMINMAX                  # NOMINMAX is required in order to play nice with std::min/std::max (otherwise Windows.h defines it's own)
        /wd4201 /wd4251
    )
endif()

set_target_properties(cpp_switch_network_groups_manually_example PROPERTIES CXX_STANDARD 14)