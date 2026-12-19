cmake_minimum_required(VERSION 3.5.0)

option(ANET_ACCEL_BUILD_EMULATOR "Build anet_accel_rt for emulator" OFF)
option(ANET_ACCEL_BUILD_UT "Build Unit Tests" OFF)
option(ANET_ACCEL_INTERNAL_BUILD "Build internal anet_accel_rt componments" OFF)
option(ANET_ACCEL_BUILD_GSTREAMER "Compile gstreamer plugins" OFF)
option(ANET_ACCEL_BUILD_EXAMPLES "Build examples" OFF)
option(ANET_ACCEL_OFFLINE_COMPILATION "Don't download external dependencies" OFF)
option(ANET_ACCEL_BUILD_SERVICE "Build anet_accel_rt service" OFF)
option(ANET_ACCEL_COMPILE_WARNING_AS_ERROR "Add compilation flag for treating compilation warnings as errors" OFF)
option(ANET_ACCEL_SUPPORT_PACKAGING "Create AnetAccelRT package (internal)" OFF)
option(ANET_ACCEL_BUILD_DOC "Build doc" OFF)

if (ANET_ACCEL_COMPILE_WARNING_AS_ERROR)
    if(WIN32)
        set(ANET_ACCEL_RT_COMPILE_OPTIONS ${ANET_ACCEL_RT_COMPILE_OPTIONS} /WX)
    elseif(UNIX)
        set(ANET_ACCEL_RT_COMPILE_OPTIONS ${ANET_ACCEL_RT_COMPILE_OPTIONS} -Werror)
    else()
        message(FATAL_ERROR "Unexpeced host, stopping build")
    endif()
endif()

# Flag for emulator (FPGA/Veloce)
if(ANET_ACCEL_BUILD_EMULATOR)
    message(WARNING "AnetAccelRT is building with Emulator flag on")
    set(ANET_ACCEL_RT_COMPILE_OPTIONS ${ANET_ACCEL_RT_COMPILE_OPTIONS} -DANET_ACCEL_EMULATOR)
endif()

# Set firmware version
add_definitions( -DFIRMWARE_VERSION_MAJOR=4 )
add_definitions( -DFIRMWARE_VERSION_MINOR=24 )
add_definitions( -DFIRMWARE_VERSION_REVISION=0 )
if(ANET_ACCEL_BUILD_SERVICE)
    add_definitions( -DANET_ACCEL_SUPPORT_MULTI_PROCESS )
endif()

# TODO: temporary hack to support offline builds. Remove ANET_ACCEL_OFFLINE_COMPILATION and use FETCHCONTENT_FULLY_DISCONNECTED
if(ANET_ACCEL_OFFLINE_COMPILATION)
    set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE INTERNAL "")
    set(ANET_ACCEL_OFFLINE_COMPILATION OFF CACHE INTERNAL "")
endif()

# TODO: move protobuf and grpc to inner cmake files
# Antinet builds offline from pinned sources fetched outside the source tree (specs/0082 HLO-3).
set(ANET_ACCEL_EXTERNAL_DIR ${CMAKE_CURRENT_LIST_DIR}/external CACHE PATH "Folder holding each external as <name>-src")
set(ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS ${CMAKE_CURRENT_LIST_DIR}/cmake/external/)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/protobuf.cmake)
if(ANET_ACCEL_BUILD_SERVICE)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/grpc.cmake)
endif()

set(ANET_ACCEL_RT_INC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/libanet_accel_rt/include)
set(ANET_ACCEL_RT_SRC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/libanet_accel_rt/src)
set(ANET_ACCEL_RT_COMMON_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/)
set(COMMON_INC_DIR ${PROJECT_SOURCE_DIR}/common/include)
set(DRIVER_INC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/drivers/common)
set(RPC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/rpc)
set(HRPC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/hrpc)
set(HRPC_PROTOCOL_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/hrpc_protocol)
set(ANET_ACCEL_RT_SERVICE_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/anet_accel_rt_service)

if(ANET_ACCEL_BUILD_SERVICE)
    add_subdirectory(rpc)
endif()

add_subdirectory(common)
add_subdirectory(hrpc)
add_subdirectory(hrpc_protocol)
add_subdirectory(libanet_accel_rt)
add_subdirectory(anet_accel_rtcli)
if(ANET_ACCEL_INTERNAL_BUILD)
    add_subdirectory(tools)
    add_subdirectory(internals)
endif()

if(ANET_ACCEL_BUILD_SERVICE)
    add_subdirectory(anet_accel_rt_service)
endif()

if(ANET_ACCEL_WIN_DRIVER)
    add_subdirectory(drivers/win)
endif()

if(ANET_ACCEL_SUPPORT_PACKAGING)
    add_subdirectory(packaging)
endif()

# Compile PCIe Driver if QNX
if(CMAKE_SYSTEM_NAME STREQUAL QNX)
    add_subdirectory(drivers/qnx)
endif()
