cmake_minimum_required(VERSION 3.5.0)

include(GNUInstallDirs)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

set(ANET_ACCEL_RT_SERVER_USB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/usb)

set(ANET_ACCEL_RT_SERVER_SOURCES
    anet_accel_rt_server.cpp
    cng_buffer_pool.cpp
    ${HRPC_CPP_SOURCES}
    ${HRPC_PROTOCOL_CPP_SOURCES}
    ${HRPC_SERVER_CPP_SOURCES}
    ${DRIVER_OS_DIR}/driver_os_specific.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/pcie_session.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/memory/descriptor_list.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/memory/mapped_buffer.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/memory/dma_able_buffer.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/driver/anet_accel_rt_driver.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/channel/interrupts_dispatcher.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/channel/transfer_splitter.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/channel/boundary_channel.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/channel/channels_group.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/vdma/memory/cma_buffer.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/utils/pool_allocator.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/utils/buffer_storage.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/device_common/pcie_utils.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/device_common/usb/usb_utils_common.cpp
    ${ANET_ACCEL_RT_SRC_DIR}/device_common/usb/usb_utils_nolibusb.cpp
    ${ANET_ACCEL_RT_SERVER_USB_DIR}/usb_functionfs_configure.cpp
)

if (ANET_ACCEL_BUILD_GENERATIVE_SERVER)
    if (WIN32)
        message(FATAL_ERROR "Compilation of Generative Server is not supported on Windows")
    endif()

    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/eigen.cmake)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/tokenizers.cmake)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/json.cmake)

    add_subdirectory(generative)
    list(APPEND ANET_ACCEL_RT_SERVER_SOURCES
        ${GENERATIVE_SCHEME_CPP_SOURCES}
        ${ANET_ACCEL_RT_GENERATIVE_SOURCES}
    )
endif()

add_executable(anet_accel_rt_server ${ANET_ACCEL_RT_SERVER_SOURCES} server_main.cpp)

target_include_directories(anet_accel_rt_server PRIVATE
    ${ANET_ACCEL_RT_SRC_DIR}
    ${COMMON_INC_DIR}
    ${DRIVER_INC_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(anet_accel_rt_server PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
set_property(TARGET anet_accel_rt_server PROPERTY CXX_STANDARD 17)
set_property(TARGET anet_accel_rt_server PROPERTY INSTALL_RPATH "$ORIGIN" "../lib/") # Link with a relative libanet_accel_rt

target_link_libraries(anet_accel_rt_server PRIVATE
    libanet_accel_rt
    Threads::Threads
    rpc_proto
    anet_accel_rt_common
    aio
)

if (ANET_ACCEL_BUILD_GENERATIVE_SERVER)
    target_include_directories(anet_accel_rt_server PRIVATE
        ${ANET_ACCEL_RT_GENERATIVE_INCLUDE_DIR}
        ${ANET_ACCEL_RT_TOKENIZER_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_compile_definitions(anet_accel_rt_server PRIVATE ANET_ACCEL_GENERATIVE_SERVER)

    target_link_libraries(anet_accel_rt_server PRIVATE
        generative_scheme_proto
        generative_config
        tokenizers_cpp
        eigen
        nlohmann_json
    )
endif()
