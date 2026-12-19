cmake_minimum_required(VERSION 3.5.0)

option(ANET_ACCEL_BUILD_CLIENT_TOKENIZER "Build with client-side tokenization support to optimize memory usage on device. Enables running large models on small-memory devices by moving tokenization to host. Requires cargo and rustup to be installed" OFF)

find_package(Threads REQUIRED)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/common_compiler_options.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/eigen.cmake)
include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/stb.cmake)
include(generative/llm/minja_wrapper/minja_wrapper.cmake)
if(ANET_ACCEL_BUILD_USB)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/libusb.cmake)
    include(${CMAKE_SOURCE_DIR}/cmake/usb_fw_version.cmake)
endif()

# Include tokenizers when client tokenizer is enabled
if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/tokenizers.cmake)
endif()

FUNCTION(relative_to_absolute_paths output)
    SET(listVar "")
    FOREACH(rel_path ${ARGN})
        get_filename_component(abs_path "${rel_path}" ABSOLUTE)
        LIST(APPEND listVar ${abs_path})
    ENDFOREACH(rel_path)
    SET(${output} "${listVar}" PARENT_SCOPE)
ENDFUNCTION(relative_to_absolute_paths)

set(ANET_ACCEL_RT_CPP_SOURCES
    anet_accel_rt.cpp
    anet_accel_rt_defaults.cpp
)

add_subdirectory(utils)
add_subdirectory(os)
add_subdirectory(device_common)
add_subdirectory(device)
add_subdirectory(vdevice)
add_subdirectory(transform)
add_subdirectory(stream_common)
add_subdirectory(vdma)
add_subdirectory(hef)
add_subdirectory(network_group)
add_subdirectory(core_op)
add_subdirectory(net_flow)
add_subdirectory(rpc_callbacks)
add_subdirectory(generative)
add_subdirectory(perfetto)

set(common_dir "${PROJECT_SOURCE_DIR}/common/src")
set(COMMON_C_SOURCES
    ${common_dir}/firmware_status.c
    ${common_dir}/md5.c
    ${common_dir}/firmware_header_utils.c
)

# Global var to be used by test projects to compile anet_accel_rt sources
relative_to_absolute_paths(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES})
relative_to_absolute_paths(C_OS_SOURCES ${C_OS_SOURCES})
relative_to_absolute_paths(COMMON_C_SOURCES ${COMMON_C_SOURCES})
relative_to_absolute_paths(DRIVER_OS_DIR ${DRIVER_OS_DIR})
relative_to_absolute_paths(ANET_ACCEL_DRIVER_SRC_FILES ${ANET_ACCEL_DRIVER_SRC_FILES})
set(DRIVER_OS_DIR ${DRIVER_OS_DIR} CACHE INTERNAL "Absolute Full path of driver os-dir")
set(ANET_ACCEL_DRIVER_SRC_FILES ${ANET_ACCEL_DRIVER_SRC_FILES} CACHE INTERNAL "Absolute Full path of driver src files")
set(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES} CACHE INTERNAL "Absolute paths of anet_accel_rt's cpp source files")
set(COMMON_C_SOURCES ${COMMON_C_SOURCES} CACHE INTERNAL "Absolute paths of common source files")
set(ANET_ACCEL_RT_SRCS_ABS
    ${ANET_ACCEL_RT_CPP_SOURCES}
    ${COMMON_C_SOURCES}
    ${HRPC_CPP_SOURCES}
    ${HRPC_PROTOCOL_CPP_SOURCES}
    ${HRPC_CLIENT_CPP_SOURCES}
    ${GENERATIVE_SCHEME_CPP_SOURCES}
    CACHE INTERNAL "All absolute paths of anet_accel_rt's source files"
)

SET_SOURCE_FILES_PROPERTIES(${C_SOURCES} PROPERTIES LANGUAGE CXX)
add_library(libanet_accel_rt SHARED ${ANET_ACCEL_RT_SRCS_ABS})

get_property(PERFETTO_DEFS GLOBAL PROPERTY PERFETTO_COMPILE_DEFS)
target_compile_definitions(libanet_accel_rt PRIVATE ${PERFETTO_DEFS})

# Include libraries
if(WIN32)
    set_property(TARGET libanet_accel_rt PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
else()
    target_link_libraries(libanet_accel_rt PRIVATE
        m # libmath
        atomic
    )

    set(THREADS_PREFER_PTHREAD_FLAG ON)
    # Hack to support cross-compilation - https://stackoverflow.com/a/49086560
    set(THREADS_PTHREAD_ARG "0" CACHE STRING "Result from TRY_RUN" FORCE)
endif()

target_link_libraries(libanet_accel_rt PRIVATE Threads::Threads)
target_link_libraries(libanet_accel_rt PRIVATE hef_proto)
target_link_libraries(libanet_accel_rt PRIVATE profiler_proto)
target_link_libraries(libanet_accel_rt PRIVATE scheduler_mon_proto)
target_link_libraries(libanet_accel_rt PRIVATE anet_accel_rt_common)
target_link_libraries(libanet_accel_rt PRIVATE Eigen3::Eigen)
target_link_libraries(libanet_accel_rt PRIVATE stb)
target_link_libraries(libanet_accel_rt PRIVATE rpc_proto)
target_link_libraries(libanet_accel_rt PRIVATE generative_scheme_proto)
target_link_libraries(libanet_accel_rt PRIVATE minja_wrapper)
if(ANET_ACCEL_BUILD_USB)
    target_link_libraries(libanet_accel_rt PRIVATE LibUSB::LibUSB)
    target_include_directories(libanet_accel_rt PRIVATE ${CMAKE_BINARY_DIR}/generated/loader_protocol)
endif()

# Link tokenizers when client tokenizer is enabled
if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    target_link_libraries(libanet_accel_rt PRIVATE tokenizers_cpp)
    target_link_libraries(libanet_accel_rt PRIVATE generative_config)
endif()

if(ENABLE_PERFETTO)
    target_link_libraries(libanet_accel_rt PRIVATE perfetto)
endif()

set(ANET_ACCEL_RT_PUBLIC_HEADERS
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_rt.h
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/platform.h

    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_rt.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/buffer.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/device.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/event.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/expected.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_rt_common.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/hef.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/network_group.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/stream.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/transform.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/vstream.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/inference_pipeline.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/infer_model.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/runtime_statistics.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/vdevice.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/quantization.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_rt_defaults.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/dma_mapped_buffer.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_session.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/anet_accel_gst_tensor_metadata.hpp

    # Generative
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/generative/common.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/generative/llm/llm.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/generative/vlm/vlm.hpp
    ${ANET_ACCEL_RT_INC_DIR}/anet_accel/generative/speech2text/speech2text.hpp
)

set_target_properties(libanet_accel_rt PROPERTIES
    PUBLIC_HEADER "${ANET_ACCEL_RT_PUBLIC_HEADERS}"
    PREFIX ""
    VERSION ${ANET_ACCEL_RT_MAJOR_VERSION}.${ANET_ACCEL_RT_MINOR_VERSION}.${ANET_ACCEL_RT_REVISION_VERSION}
    # SOVERSION ${ANET_ACCEL_RT_MAJOR_VERSION}

    CXX_STANDARD              17
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    C_VISIBILITY_PRESET       hidden
    CXX_VISIBILITY_PRESET     hidden
    # VISIBILITY_INLINES_HIDDEN YES
)

target_compile_options(libanet_accel_rt PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
disable_exceptions(libanet_accel_rt)
exclude_archive_libs_symbols(libanet_accel_rt)

target_include_directories(libanet_accel_rt
    PUBLIC
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_INC_DIR}>
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_COMMON_DIR}>
    PRIVATE
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_SRC_DIR}>
    $<BUILD_INTERFACE:${COMMON_INC_DIR}>
    $<BUILD_INTERFACE:${DRIVER_INC_DIR}>
    $<BUILD_INTERFACE:${RPC_DIR}>
    $<BUILD_INTERFACE:${HRPC_DIR}>
    $<BUILD_INTERFACE:${ANET_ACCEL_RT_GENERATIVE_DIR}>
)

# Add tokenizer include directory when enabled
if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    target_include_directories(libanet_accel_rt PRIVATE
        $<BUILD_INTERFACE:${ANET_ACCEL_RT_TOKENIZER_DIR}>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/anet_accel_rt/anet_accel_rt_server/generative>
    )
    target_compile_definitions(libanet_accel_rt PRIVATE ANET_ACCEL_CLIENT_TOKENIZER_ENABLED)
endif()

target_compile_definitions(libanet_accel_rt PUBLIC
    -DANET_ACCEL_RT_MAJOR_VERSION=${ANET_ACCEL_RT_MAJOR_VERSION}
    -DANET_ACCEL_RT_MINOR_VERSION=${ANET_ACCEL_RT_MINOR_VERSION}
    -DANET_ACCEL_RT_REVISION_VERSION=${ANET_ACCEL_RT_REVISION_VERSION}
)

# TODO: HRT-15676
install(DIRECTORY ${ANET_ACCEL_RT_INC_DIR}/anet_accel/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/anet_accel")
install(TARGETS libanet_accel_rt
    EXPORT AnetAccelRTTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    # PUBLIC_HEADER DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/anet_accel"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

if(${CMAKE_SYSTEM_NAME} STREQUAL "Linux")
    install(CODE "execute_process(COMMAND ldconfig)")
endif()

# Export libanet_accel_rt
set(CMAKE_SCRIPTS_DIR ${CMAKE_CURRENT_BINARY_DIR})
configure_package_config_file(${CMAKE_CURRENT_SOURCE_DIR}/Config.cmake.in
  "${CMAKE_SCRIPTS_DIR}/AnetAccelRTConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelRT
)
write_basic_package_version_file(
  "${CMAKE_SCRIPTS_DIR}/AnetAccelRTConfigVersion.cmake"
  VERSION "${ANET_ACCEL_RT_MAJOR_VERSION}.${ANET_ACCEL_RT_MINOR_VERSION}.${ANET_ACCEL_RT_REVISION_VERSION}"
  COMPATIBILITY SameMajorVersion
)

# Support builds without installation
set(AnetAccelRT_DIR "${CMAKE_SCRIPTS_DIR}" PARENT_SCOPE)

# Package installation
install(FILES
        "${CMAKE_SCRIPTS_DIR}/AnetAccelRTConfig.cmake"
        "${CMAKE_SCRIPTS_DIR}/AnetAccelRTConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelRT
    COMPONENT libanet_accel_rt
)
install(EXPORT AnetAccelRTTargets
    FILE AnetAccelRTTargets.cmake
    NAMESPACE AnetAccelRT::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelRT
    COMPONENT libanet_accel_rt
)
