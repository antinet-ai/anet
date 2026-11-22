cmake_minimum_required(VERSION 3.5.0)

if(ANET_ACCEL_BUILD_GSTREAMER)
    add_subdirectory(gstreamer)
endif()

option(ANET_ACCEL_BUILD_PYANET_ACCEL_RT_INTERNAL OFF)
if(ANET_ACCEL_BUILD_PYANET_ACCEL_RT_INTERNAL)
    add_subdirectory(python/src/internal/)
endif()
