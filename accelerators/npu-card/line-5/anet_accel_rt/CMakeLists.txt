cmake_minimum_required(VERSION 3.5.0)

option(ANET_ACCEL_BUILD_EMULATOR "Build anet_accel_rt for emulator" OFF)
option(ANET_ACCEL_BUILD_UT "Build Unit Tests" OFF)
option(ANET_ACCEL_INTERNAL_BUILD "Build internal anet_accel_rt componments" OFF)
option(ANET_ACCEL_BUILD_TOOLS "Build tools" OFF)
option(ANET_ACCEL_BUILD_GSTREAMER "Compile gstreamer plugins" OFF)
option(ANET_ACCEL_BUILD_EXAMPLES "Build examples" OFF)
option(ANET_ACCEL_OFFLINE_COMPILATION "Don't download external dependencies" OFF)
option(ANET_ACCEL_COMPILE_WARNING_AS_ERROR "Add compilation flag for treating compilation warnings as errors" OFF)
option(ANET_ACCEL_SUPPORT_PACKAGING "Create AnetAccelRT package (internal)" OFF)
option(ANET_ACCEL_BUILD_DOC "Build doc" OFF)
option(ANET_ACCEL_BUILD_HX18 "Build HX18" OFF)
option(ENABLE_PERFETTO "Build with Perfetto tracing support" OFF)
option(ANET_ACCEL_BUILD_ANET_ACCEL_RT_SERVER "Build AnetAccelRt Server" OFF)
option(ANET_ACCEL_BUILD_GENERATIVE_SERVER "Build Generative Server" OFF)
option(ANET_ACCEL_BUILD_GENERATIVE_SERVER_TESTS "Build Generative Server host-only tests" OFF)
option(ANET_ACCEL_BUILD_USB "Build USB" OFF)
option(ANET_ACCEL_BUILD_FUNCTIONFS_LISTENER "Build FunctionFS listener" OFF)
option(ANET_ACCEL_BUILD_OLLAMA "Build AnetAccel-Ollama Generative Model Server" OFF)

# Ensure Windows SDK knows the target architecture to avoid "No Target Architecture" errors.
# The canonical definition lives in anet_accel/platform.h, but this CMake-level define acts as a
# safety net for internal code that may include Windows SDK headers without platform.h.
if (WIN32)
    if (CMAKE_SIZEOF_VOID_P EQUAL 8)
        add_compile_definitions(_AMD64_=1)
    else()
        add_compile_definitions(_X86_=1)
    endif()
endif()

# On Windows with MSVC, CMake's FindOpenSSL searches lib/VC but the Shining Light
# OpenSSL installer places libraries under lib/VC/<arch>/<runtime> (e.g. lib/VC/x64/MD).
# Pre-seed FindOpenSSL's internal find_library cache variables so they resolve correctly.
if(WIN32 AND MSVC AND ANET_ACCEL_BUILD_OLLAMA)
    # Default OPENSSL_ROOT_DIR to the standard Shining Light install location
    if(NOT OPENSSL_ROOT_DIR)
        if(CMAKE_SIZEOF_VOID_P EQUAL 8)
            set(OPENSSL_ROOT_DIR "C:/Program Files/OpenSSL-Win64")
        else()
            set(OPENSSL_ROOT_DIR "C:/Program Files/OpenSSL")
        endif()
    endif()

    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_openssl_arch "x64")
    else()
        set(_openssl_arch "x86")
    endif()
    set(_openssl_vc_lib_dir "${OPENSSL_ROOT_DIR}/lib/VC/${_openssl_arch}/MD")

    if(NOT LIB_EAY_RELEASE AND EXISTS "${_openssl_vc_lib_dir}/libcrypto.lib")
        set(LIB_EAY_RELEASE "${_openssl_vc_lib_dir}/libcrypto.lib" CACHE FILEPATH "")
    endif()
    if(NOT SSL_EAY_RELEASE AND EXISTS "${_openssl_vc_lib_dir}/libssl.lib")
        set(SSL_EAY_RELEASE "${_openssl_vc_lib_dir}/libssl.lib" CACHE FILEPATH "")
    endif()

    unset(_openssl_vc_lib_dir)
    unset(_openssl_arch)
endif()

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
add_definitions( -DFIRMWARE_VERSION_MAJOR=5 )
add_definitions( -DFIRMWARE_VERSION_MINOR=5 )
add_definitions( -DFIRMWARE_VERSION_REVISION=0 )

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

set(ANET_ACCEL_RT_INC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/libanet_accel_rt/include)
set(ANET_ACCEL_RT_SRC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/libanet_accel_rt/src)
set(ANET_ACCEL_RT_COMMON_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/)
set(COMMON_INC_DIR ${PROJECT_SOURCE_DIR}/common/include)
set(DRIVER_INC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/drivers/common)
set(RPC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/rpc)
set(HRPC_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/hrpc)
set(HRPC_PROTOCOL_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/hrpc_protocol)
set(ANET_ACCEL_RT_GENERATIVE_DIR ${ANET_ACCEL_RT_SRC_DIR}/generative)
set(ANET_ACCEL_RT_GENERATIVE_SERVER_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/anet_accel_rt_server/generative)
set(ANET_ACCEL_RT_TOKENIZER_DIR ${PROJECT_SOURCE_DIR}/anet_accel_rt/common/generative/tokenizer)

add_subdirectory(common)
add_subdirectory(hrpc)
add_subdirectory(hrpc_protocol)
add_subdirectory(libanet_accel_rt)
add_subdirectory(libanet_accelpp)
add_subdirectory(anet_accel_rtcli)

if(ANET_ACCEL_BUILD_ANET_ACCEL_RT_SERVER OR ANET_ACCEL_BUILD_GENERATIVE_SERVER)
    add_subdirectory(anet_accel_rt_server)
endif()

if(ANET_ACCEL_INTERNAL_BUILD)
    add_subdirectory(internals)
endif()
if(ANET_ACCEL_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if(ANET_ACCEL_WIN_DRIVER)
    add_subdirectory(drivers/win)
endif()

if(ANET_ACCEL_SUPPORT_PACKAGING)
    add_subdirectory(packaging)
endif()
