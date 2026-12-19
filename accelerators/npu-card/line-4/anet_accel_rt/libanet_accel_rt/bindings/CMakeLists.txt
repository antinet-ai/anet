cmake_minimum_required(VERSION 3.5.0)

# QNX currently doesnt support GStreamer
if(ANET_ACCEL_BUILD_GSTREAMER AND NOT CMAKE_SYSTEM_NAME STREQUAL QNX)
    add_subdirectory(gstreamer)
endif()

option(ANET_ACCEL_BUILD_PYANET_ACCEL_RT_INTERNAL OFF)
option(ANET_ACCEL_BUILD_RAW_CONNECTION OFF)
if(ANET_ACCEL_BUILD_RAW_CONNECTION OR ANET_ACCEL_BUILD_PYANET_ACCEL_RT_INTERNAL)
    add_subdirectory(python/src/internal/)
endif()
