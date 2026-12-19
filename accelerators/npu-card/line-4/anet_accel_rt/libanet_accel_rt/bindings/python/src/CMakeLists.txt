cmake_minimum_required(VERSION 3.5.0)
project(pyanet_accel_rt)

find_program(CCACHE_PROGRAM ccache)
find_program(CLACHE_PROGRAM clcache)

if(CCACHE_PROGRAM)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
elseif(CLCACHE_PROGRAM)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CLCACHE_PROGRAM}")
endif()

if(WIN32)
    find_program(SCCACHE sccache)
    if(SCCACHE)
        set(CMAKE_C_COMPILER_LAUNCHER ${SCCACHE})
        set(CMAKE_CXX_COMPILER_LAUNCHER ${SCCACHE})
        set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)
        cmake_policy(SET CMP0141 NEW)
    endif()
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.9")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

set(ANET_ACCEL_RT_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../anet_accel_rt/")
set(ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS ${ANET_ACCEL_RT_COMMON_DIR}/cmake/external/)
set(ANET_ACCEL_EXTERNAL_DIR ${ANET_ACCEL_RT_COMMON_DIR}/external) # used in pybind11.cmake

if(UNIX)
    # PYTHON_MODULE_EXTENSION does not take the CMAKE_SYSTEM_PROCESSOR into account so it needs to be added manually
    string(REGEX REPLACE "\\." "" PYBIND11_PYTHON_VERSION_NO_DOT ${PYBIND11_PYTHON_VERSION})
    set(PYTHON_MODULE_EXTENSION ".cpython-${PYBIND11_PYTHON_VERSION_NO_DOT}-${CMAKE_SYSTEM_PROCESSOR}-linux-gnu.so")
endif()

get_filename_component(
    ANET_ACCEL_PYANET_ACCEL_RT_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../platform/anet_accel_platform/pyanet_accel_rt/"
    ABSOLUTE
)

option(LIBANET_ACCEL_RT_PATH "Path to libanet_accel_rt to link against" "")
option(ANET_ACCEL_RT_INCLUDE_DIR "Path to include dir of libanet_accel_rt" "")

include(GNUInstallDirs)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/pybind11.cmake)
include_directories(${ANET_ACCEL_RT_COMMON_DIR})

pybind11_add_module(_pyanet_accel_rt
    pyanet_accel_rt.cpp
    device_api.cpp
    vdevice_api.cpp
    infer_model_api.cpp
    network_group_api.cpp
    hef_api.cpp
    vstream_api.cpp
    quantization_api.cpp
)

set_target_properties(_pyanet_accel_rt PROPERTIES
    CXX_STANDARD              14
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    C_VISIBILITY_PRESET       hidden
    CXX_VISIBILITY_PRESET     hidden
)

if(LIBANET_ACCEL_RT_PATH AND ANET_ACCEL_RT_INCLUDE_DIR)
    message(STATUS "Will link against given libanet_accel_rt: ${LIBANET_ACCEL_RT_PATH}")
    message(STATUS "Will include given include dir:     ${ANET_ACCEL_RT_INCLUDE_DIR}")

    target_link_libraries(_pyanet_accel_rt PRIVATE ${LIBANET_ACCEL_RT_PATH})
    include_directories(${ANET_ACCEL_RT_INCLUDE_DIR})
    target_compile_definitions(
        _pyanet_accel_rt
        PUBLIC
        ANET_ACCEL_RT_MAJOR_VERSION=4
        ANET_ACCEL_RT_MINOR_VERSION=24
        ANET_ACCEL_RT_REVISION_VERSION=0
    )
    set_target_properties(
        _pyanet_accel_rt
        PROPERTIES
        INSTALL_RPATH "${LIBANET_ACCEL_RT_PATH}"
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
elseif(LIBANET_ACCEL_RT_PATH OR ANET_ACCEL_RT_INCLUDE_DIR)
    message(FATAL_ERROR "Both LIBANET_ACCEL_RT_PATH and ANET_ACCEL_RT_INCLUDE_DIR must be defined or none of them. LIBANET_ACCEL_RT_PATH: '${LIBANET_ACCEL_RT_PATH}', ANET_ACCEL_RT_INCLUDE_DIR: '${ANET_ACCEL_RT_INCLUDE_DIR}'")
else()
    find_package(AnetAccelRT 4.24.0 EXACT REQUIRED)
    target_link_libraries(_pyanet_accel_rt PRIVATE AnetAccelRT::libanet_accel_rt)
endif()

if(WIN32)
    target_link_libraries(_pyanet_accel_rt PRIVATE Ws2_32)
    target_compile_options(_pyanet_accel_rt PRIVATE
        /DWIN32_LEAN_AND_MEAN
        /DNOMINMAX                  # NOMINMAX is required in order to play nice with std::min/std::max (otherwise Windows.h defines it's own)
        /wd4201                     # Anonymous union/struct
        /wd4251                     # C++ ABI with STL
    )
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL Android)
    # TODO: HRT-14770 fix android build
    target_link_libraries(_pyanet_accel_rt PRIVATE rt)
endif()

install(
    TARGETS _pyanet_accel_rt
    LIBRARY DESTINATION ${ANET_ACCEL_PYANET_ACCEL_RT_DIR}
)
