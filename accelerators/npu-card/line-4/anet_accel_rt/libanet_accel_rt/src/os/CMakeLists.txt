cmake_minimum_required(VERSION 3.5.0)

if(WIN32)
    set(ANET_ACCEL_OS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/windows")
    set(ANET_ACCEL_FULL_OS_DIR ${ANET_ACCEL_OS_DIR})
elseif(UNIX)
    set(ANET_ACCEL_OS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/posix")
    if (CMAKE_SYSTEM_NAME STREQUAL QNX)
        set(ANET_ACCEL_FULL_OS_DIR ${ANET_ACCEL_OS_DIR}/qnx)
    else()
        set(ANET_ACCEL_FULL_OS_DIR ${ANET_ACCEL_OS_DIR}/linux)
    endif()
else()
    message(FATAL_ERROR "Unexpeced platform target, stopping build")
endif()
# This is needed for anet_accel_rtcli CMakeLists. PARENT_SCOPE is added in a different set because
# adding it to the definitions of ANET_ACCEL_OS_DIR above will make the variable empty in the current scope.
set(ANET_ACCEL_OS_DIR ${ANET_ACCEL_OS_DIR} PARENT_SCOPE)
set(ANET_ACCEL_FULL_OS_DIR ${ANET_ACCEL_FULL_OS_DIR} PARENT_SCOPE)


if(WIN32)
    add_subdirectory(windows)
elseif(UNIX)
    add_subdirectory(posix)
else()
    message(FATAL_ERROR "Unexpeced platform target, stopping build")
endif()

set(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES} ${SRC_FILES} PARENT_SCOPE)