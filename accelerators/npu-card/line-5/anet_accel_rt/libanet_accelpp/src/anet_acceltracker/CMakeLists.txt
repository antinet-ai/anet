cmake_minimum_required(VERSION 3.11)

set(ANET_ACCELTRACKER_SOURCES
    anet_acceltracker.cpp
    tracklet.cpp
    kalman_filter.cpp
    tracker_core.cpp
    association.cpp
)

add_library(anet_acceltracker_internal OBJECT ${ANET_ACCELTRACKER_SOURCES})
target_include_directories(anet_acceltracker_internal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../libanet_accel_rt/include
)
target_link_libraries(anet_acceltracker_internal PRIVATE Eigen3::Eigen tl::expected)
set_target_properties(anet_acceltracker_internal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(anet_acceltracker_internal PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
target_compile_definitions(anet_acceltracker_internal PRIVATE _ANET_ACCELPP_EXPORTING)
disable_exceptions(anet_acceltracker_internal)
