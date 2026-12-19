cmake_minimum_required(VERSION 3.5.0)

set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/network_rate_calculator.cpp
)

set(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES} ${SRC_FILES} PARENT_SCOPE)
