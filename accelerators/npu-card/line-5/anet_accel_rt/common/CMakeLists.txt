cmake_minimum_required(VERSION 3.5.0)

include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/spdlog.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/readerwriterqueue.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/xxhash.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/common_compiler_options.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/protobuf.cmake) # Required for generative serializer

set(ANET_ACCEL_RT_COMMON_CPP_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/barrier.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/file_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/filesystem_common.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/event_internal.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fork_support.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/buffer_pool.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/generative/session_wrapper/session_wrapper.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/device_measurements.cpp
)

add_subdirectory(generative/serializer)
add_subdirectory(generative/config)
set(GENERATIVE_SCHEME_CPP_SOURCES ${GENERATIVE_SCHEME_CPP_SOURCES} PARENT_SCOPE)

if(WIN32)
    add_subdirectory(os/windows)
elseif(UNIX)
    add_subdirectory(os/linux)
else()
    message(FATAL_ERROR "Unexpeced host, stopping build")
endif()

# Create static library anet_accel_rt_common
add_library(anet_accel_rt_common STATIC ${ANET_ACCEL_RT_COMMON_CPP_SOURCES})
target_include_directories(anet_accel_rt_common
    PUBLIC
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_INC_DIR}>
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_COMMON_DIR}>
    $<BUILD_INTERFACE:${COMMON_INC_DIR}>
)

target_link_libraries(anet_accel_rt_common
    PUBLIC
    spdlog::spdlog
    readerwriterqueue
    xxhash
)

set_target_properties(anet_accel_rt_common PROPERTIES
    CXX_STANDARD              17
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(anet_accel_rt_common PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
disable_exceptions(anet_accel_rt_common)
exclude_archive_libs_symbols(anet_accel_rt_common)


if(WIN32)
    target_link_libraries(anet_accel_rt_common PRIVATE
        Ws2_32                  # Winsock2 API
        Iphlpapi                # IP Helper API (i.e GetIpNetTable)
        Shlwapi                 # Shell API (i.e PathIsDirectoryA)
    )
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL Android)
    # TODO: HRT-14770 fix android build
    target_link_libraries(anet_accel_rt_common PRIVATE
        rt                       # Used for shm api (i.e shm_open)
    )
endif()
