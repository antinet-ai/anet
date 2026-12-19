cmake_minimum_required(VERSION 3.5.0)

include(GNUInstallDirs)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/cli11.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/json.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/dotwriter.cmake)

# Include tokenizers when client tokenizer is enabled
if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/tokenizers.cmake)
endif()

set(ANET_ACCEL_RTCLI_CPP_FILES
    anet_accel_rtcli.cpp
    command.cpp
    scan_command.cpp
    run_command.cpp
    inference_progress.cpp
    power_measurement_command.cpp
    fw_control_command.cpp
    infer_stats_printer.cpp
    board_config_command.cpp
    common.cpp
    benchmark_command.cpp
    parse_hef_command.cpp
    memory_requirements_command.cpp
    graph_printer.cpp
    mon_command.cpp
    anet_accel_monitor/anet_accel_monitor.cpp
    anet_accel_monitor/monitor_common.cpp
    anet_accel_monitor/integrated_monitor.cpp
    anet_accel_monitor/accelerator_monitor.cpp
    logs_command.cpp

    run2/run2_command.cpp
    run2/network_runner.cpp
    run2/live_stats.cpp
    run2/timer_live_track.cpp
    run2/network_live_track.cpp
    run2/measurement_live_track.cpp
    run2/io_wrappers.cpp
    download_action_list_command.cpp
    )

if(UNIX)
    # Unix only modules
    set(ANET_ACCEL_RTCLI_CPP_FILES ${ANET_ACCEL_RTCLI_CPP_FILES}
        measure_nnc_performance_command.cpp
        )
endif()

# 'config_definitions_json_file' is used in generate_definitions_json_str.in for configure_file()
file(READ "${PROJECT_SOURCE_DIR}/common/config_definitions.json" config_definitions_json_file)
set(config_definitions_header ${CMAKE_CURRENT_BINARY_DIR}/definitions_json.auto.hpp)
set(CONFIG_DEFENITIONS_IN ${PROJECT_SOURCE_DIR}/anet_accel_rt/anet_accel_rtcli/generate_definitions_json_str.in)
configure_file(${CONFIG_DEFENITIONS_IN} ${config_definitions_header})

add_executable(anet_accel_rtcli
    ${config_definitions_header}
    ${ANET_ACCEL_RTCLI_CPP_FILES}
    ${PROJECT_SOURCE_DIR}/common/src/firmware_header_utils.c
    ${PROJECT_SOURCE_DIR}/common/src/md5.c
    ${ANET_ACCEL_RT_SRC_DIR}/net_flow/pipeline/pipeline.cpp # TODO: link dynamically with libanet_accel_rt
)

target_compile_options(anet_accel_rtcli PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
set_property(TARGET anet_accel_rtcli PROPERTY CXX_STANDARD 17)

# Link with a relative libanet_accel_rt
set_property(TARGET anet_accel_rtcli PROPERTY INSTALL_RPATH "$ORIGIN")
set_property(TARGET anet_accel_rtcli APPEND PROPERTY INSTALL_RPATH "\$ORIGIN/../lib/")

target_link_libraries(anet_accel_rtcli
    libanet_accel_rt
    CLI11::CLI11
    nlohmann_json
    anet_accel_rt_common
    DotWriter
    scheduler_mon_proto
    profiler_proto)

if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    target_link_libraries(anet_accel_rtcli tokenizers_cpp)
endif()

if(WIN32)
    target_link_libraries(anet_accel_rtcli winmm.lib) # Used for timeBeginPeriod, timeEndPeriod
endif()

target_include_directories(anet_accel_rtcli
    PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR} # CMAKE_CURRENT_BINARY_DIR is necessary for config_definitions_header
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ANET_ACCEL_RT_COMMON_DIR}
    ${COMMON_INC_DIR}
    ${ANET_ACCEL_RT_SRC_DIR}
)

install(TARGETS anet_accel_rtcli
   RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
