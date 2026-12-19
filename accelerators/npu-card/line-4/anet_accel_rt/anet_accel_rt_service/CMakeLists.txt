cmake_minimum_required(VERSION 3.5.0)

if(WIN32)
    set(ANET_ACCEL_RT_SERVICE_OS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/windows")
elseif(UNIX)
    set(ANET_ACCEL_RT_SERVICE_OS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/unix")
else()
    message(FATAL_ERROR "Unexpeced platform target, stopping build")
endif()

add_executable(anet_accel_rt_service
    anet_accel_rt_rpc_service.cpp
    cng_buffer_pool.cpp
    service_resource_manager.hpp
    ${ANET_ACCEL_RT_SERVICE_OS_DIR}/anet_accel_rt_service.cpp
)
target_compile_options(anet_accel_rt_service PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
set_property(TARGET anet_accel_rt_service PROPERTY CXX_STANDARD 14)
target_link_libraries(anet_accel_rt_service
    libanet_accel_rt
    anet_accel_rt_common
    grpc++_unsecure
    anet_accel_rt_rpc_grpc_proto
)

target_include_directories(anet_accel_rt_service
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ANET_ACCEL_RT_INC_DIR}
    ${ANET_ACCEL_RT_SRC_DIR}
    ${COMMON_INC_DIR}
    ${RPC_DIR}
)
disable_exceptions(anet_accel_rt_service)

set(SYSTEMD_UNIT_DIR "lib/systemd/system/")
if(NOT CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(SYSTEMD_UNIT_DIR ${CMAKE_INSTALL_PREFIX}/${SYSTEMD_UNIT_DIR})
endif()

if (UNIX)
    # Install service's environment variables file
    set(ENV_VARS_FILE_DIR ${CMAKE_INSTALL_SYSCONFDIR}/default/)
    set(ANET_ACCEL_RT_SERVICE_ENV_VARS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/anet_accel_rt_service)
    install(
        FILES "${ANET_ACCEL_RT_SERVICE_ENV_VARS_FILE}"
        DESTINATION "${ENV_VARS_FILE_DIR}"
        CONFIGURATIONS Release
        COMPONENT anet_accel_rt_service
    )

    # Install systemd unit file
    set(ANET_ACCEL_RT_SERVICE_UNIT_FILE ${CMAKE_CURRENT_SOURCE_DIR}/anet_accel_rt.service)
    install(
        FILES "${ANET_ACCEL_RT_SERVICE_UNIT_FILE}"
        DESTINATION "${SYSTEMD_UNIT_DIR}"
        CONFIGURATIONS Release
        COMPONENT anet_accel_rt_service
    )
endif()

install(
    TARGETS anet_accel_rt_service
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    CONFIGURATIONS Release
)

set(DAEMON_PID_DIR "/run/anet_accel")
add_definitions(-DANET_ACCEL_DAEMON_PID_DIR="${DAEMON_PID_DIR}")
add_definitions(-DANET_ACCEL_DAEMON_PID_FILE="${DAEMON_PID_DIR}/anet_accel_rt_service.pid")

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    # Create empty directory for anet_accel_rt log file
    set(ANET_ACCEL_RT_LOG_DIR "/var/log/anet_accel")
    install(DIRECTORY DESTINATION ${ANET_ACCEL_RT_LOG_DIR})

    # Create empty directory for default PID file
    install(DIRECTORY DESTINATION ${DAEMON_PID_DIR})
endif()
