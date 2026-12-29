cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.
project("anet-lm" C CXX)
include(CheckIncludeFileCXX)

### The runtime version
set(LM_VERSION_MAJOR 1)
set(LM_VERSION_MINOR 2)
set(LM_VERSION_PATCH 0)
set(LM_VERSION_BASE "${LM_VERSION_MAJOR}.${LM_VERSION_MINOR}.${LM_VERSION_PATCH}")

# whether this is a development/nightly build
# set this to OFF when making a release from a release tag (vX.Y.Z)
option(LM_BUILD_IS_DEV "lm: dev build" ON)

if (LM_BUILD_IS_DEV)
    set(LM_VERSION "${LM_VERSION_BASE}-dev")
else()
    # TODO: check that the current commit is tagged correctly according to the version specified above
    set(LM_VERSION "${LM_VERSION_BASE}")
endif()

message(STATUS "the runtime version: ${LM_VERSION}")

#set(CMAKE_WARN_DEPRECATED YES)
set(CMAKE_WARN_UNUSED_CLI YES)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

message("CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

# Add path to modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(LM_STANDALONE ON)

    include(git-vars)
else()
    set(LM_STANDALONE OFF)
endif()

option(LM_USE_SYSTEM_ANET "Use system libanet" OFF)

option(LM_WASM_MEM64 "lm: use 64-bit memory in WASM builds" ON)

if (EMSCRIPTEN)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)

    # Use 64-bit memory to support backend_get_memory queries
    # TODO: analyze performance impact, see https://spidermonkey.dev/blog/2025/01/15/is-memory64-actually-worth-using
    if (LM_WASM_MEM64)
      add_compile_options("-sMEMORY64=1")
      add_link_options("-sMEMORY64=1")
    endif()
    add_link_options("-sALLOW_MEMORY_GROWTH=1")

    option(LM_WASM_SINGLE_FILE "lm: embed WASM inside the generated lm.js" OFF)
    option(LM_BUILD_HTML "lm: build HTML file" ON)
    if (LM_BUILD_HTML)
        set(CMAKE_EXECUTABLE_SUFFIX ".html")
    endif()
else()
    if (MINGW)
        set(BUILD_SHARED_LIBS_DEFAULT OFF)
    else()
        set(BUILD_SHARED_LIBS_DEFAULT ON)
    endif()
endif()

option(BUILD_SHARED_LIBS "build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

if (MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/bigobj>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/bigobj>")
endif()

if (LM_STANDALONE)
    # enable parallel builds for msbuild
    list(APPEND CMAKE_VS_GLOBALS UseMultiToolTask=true)
    list(APPEND CMAKE_VS_GLOBALS EnforceProcessCountAcrossBuilds=true)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(LM_TOOLS_INSTALL_DEFAULT OFF)
else()
    set(LM_TOOLS_INSTALL_DEFAULT ${LM_STANDALONE})
endif()

# subprocess spawning isn't a supported/sandbox-friendly operation on mobile OSes or in WASM
if (CMAKE_SYSTEM_NAME STREQUAL "iOS" OR CMAKE_SYSTEM_NAME STREQUAL "Android" OR ANDROID
        OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten" OR EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "WASI")
    set(LM_SUBPROCESS_DEFAULT OFF)
else()
    set(LM_SUBPROCESS_DEFAULT ON)
endif()

#
# option list
#

# debug
option(LM_ALL_WARNINGS           "lm: enable all compiler warnings"                   ON)
option(LM_ALL_WARNINGS_3RD_PARTY "lm: enable all compiler warnings in 3rd party libs" OFF)

# build
option(LM_FATAL_WARNINGS "lm: enable -Werror flag" OFF)

# sanitizers
option(LM_SANITIZE_THREAD    "lm: enable thread sanitizer"    OFF)
option(LM_SANITIZE_ADDRESS   "lm: enable address sanitizer"   OFF)
option(LM_SANITIZE_UNDEFINED "lm: enable undefined sanitizer" OFF)

# utils
option(LM_BUILD_COMMON "lm: build common utils library" ${LM_STANDALONE})

# extra artifacts
option(LM_BUILD_TESTS     "lm: build tests"                                                                ${LM_STANDALONE})
option(LM_BUILD_TOOLS     "lm: build tools"                                                                ${LM_STANDALONE})
option(LM_BUILD_EXAMPLES  "lm: build examples"                                                             ${LM_STANDALONE})
option(LM_BUILD_SERVER    "lm: build server example"                                                       ${LM_STANDALONE})
option(LM_BUILD_APP       "lm: build the unified binary"                                                   ${LM_STANDALONE})
option(LM_BUILD_UI        "lm: build Llama Chat, the embedded chat app, for server"                         OFF)
option(LM_USE_PREBUILT_UI "lm: use prebuilt UI from HF Bucket when available" ON)
option(LM_CONNECT         "lm: include the lm-connect tool (downloads a prebuilt binary)"               OFF)

option(LM_TOOLS_INSTALL "lm: install tools" ${LM_TOOLS_INSTALL_DEFAULT})
option(LM_TESTS_INSTALL "lm: install tests" ON)

# 3rd party libs
option(LM_OPENSSL    "lm: use openssl to support HTTPS" ON)
option(LM_SUBPROCESS "lm-common: use subprocess, required by server tools and server router mode" ${LM_SUBPROCESS_DEFAULT})
option(LM_LLGUIDANCE "lm-common: include LLGuidance library for structured output in common utils" OFF)


# Required for relocatable CMake package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/common.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/win-app.cmake)

if (NOT DEFINED LM_BUILD_NUMBER)
    set(LM_BUILD_NUMBER        ${BUILD_NUMBER})
endif()
if (NOT DEFINED LM_BUILD_COMMIT)
    set(LM_BUILD_COMMIT        ${BUILD_COMMIT})
endif()

# override anet options
set(ANET_ALL_WARNINGS   ${LM_ALL_WARNINGS})
set(ANET_FATAL_WARNINGS ${LM_FATAL_WARNINGS})

# change the default for these anet options
if (NOT DEFINED ANET_SGEMM)
    set(ANET_SGEMM_DEFAULT ON)
endif()

if (NOT DEFINED ANET_CUDA_GRAPHS)
    set(ANET_CUDA_GRAPHS_DEFAULT ON)
endif()

# transition helpers
function (lm_option_depr TYPE OLD)
    if (${OLD})
        set(NEW "${ARGV2}")
        if(NEW)
            message(${TYPE} "${OLD} is deprecated, use ${NEW} instead")
            set(${NEW} ON PARENT_SCOPE)
        else()
            message(${TYPE} "${OLD} is deprecated and will be ignored")
        endif()
    endif()
endfunction()

lm_option_depr(FATAL_ERROR LM_CUBLAS              ANET_CUDA)
lm_option_depr(WARNING     LM_CUDA                ANET_CUDA)
lm_option_depr(WARNING     LM_METAL               ANET_METAL)
lm_option_depr(WARNING     LM_METAL_EMBED_LIBRARY ANET_METAL_EMBED_LIBRARY)
lm_option_depr(WARNING     LM_NATIVE              ANET_NATIVE)
lm_option_depr(WARNING     LM_RPC                 ANET_RPC)
lm_option_depr(WARNING     LM_SYCL                ANET_SYCL)
lm_option_depr(WARNING     LM_SYCL_F16            ANET_SYCL_F16)
lm_option_depr(WARNING     LM_CANN                ANET_CANN)
lm_option_depr(WARNING     LM_CURL)

include("cmake/license.cmake")
license_add_file("anet-lm" "LICENSE")

#
# compile options
#

# clang stores the modification time of the precompiled header sources inside the
# header and rejects it when they differ, so the timestamp is left out of it
add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:C,Clang,IntelLLVM>:SHELL:-Xclang -fno-pch-timestamp>"
    "$<$<COMPILE_LANG_AND_ID:CXX,Clang,IntelLLVM>:SHELL:-Xclang -fno-pch-timestamp>")

#
# 3rd-party
#

if (LM_USE_SYSTEM_ANET)
    message(STATUS "Using system-provided libanet, skipping anet build")
    find_package(anet REQUIRED)
    add_library(anet ALIAS anet::anet)
endif()

if (NOT TARGET anet AND NOT LM_USE_SYSTEM_ANET)
    set(ANET_BUILD_NUMBER ${LM_BUILD_NUMBER})
    set(ANET_BUILD_COMMIT ${LM_BUILD_COMMIT})
    add_subdirectory(anet)
    # ... otherwise assume anet is added by a parent CMakeLists.txt
endif()

#
# build the library
#

add_subdirectory(src)

#
# utils, programs, examples and tests
#

add_subdirectory(deps)

if (LM_BUILD_COMMON)
    add_subdirectory(common)
endif()

if (LM_BUILD_COMMON AND LM_BUILD_TESTS AND NOT CMAKE_JS_VERSION)
    include(CTest)
    add_subdirectory(tests)
endif()

if (LM_BUILD_COMMON AND LM_BUILD_EXAMPLES)
    add_subdirectory(examples)
    add_subdirectory(pocs)
endif()

if (LM_BUILD_COMMON AND LM_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if (LM_BUILD_APP)
    add_subdirectory(app)
endif()

# Standalone libmtmd build without pulling in the rest of the tools/ tree.
# Useful when packaging just the mtmd library for language bindings (e.g. an
# Apple XCFramework, or a WASM build). When the full tools build is enabled,
# mtmd is already built by the tools/ subdirectory above; this hook only fires
# when LM_BUILD_TOOLS is OFF to avoid double-adding the target.
option(LM_BUILD_MTMD "lm: build tools/mtmd library standalone" OFF)
if (LM_BUILD_MTMD AND NOT (LM_BUILD_COMMON AND LM_BUILD_TOOLS))
    add_subdirectory(tools/mtmd)
endif()

lm_apply_app_manifests()

#
# install
#

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(LM_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(LM_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(LM_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

set(LM_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/lm.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/lm-cpp.h)

set_target_properties(lm
    PROPERTIES
        PUBLIC_HEADER "${LM_PUBLIC_HEADERS}")

install(TARGETS lm LIBRARY PUBLIC_HEADER)

if (LM_BUILD_COMMON)
    install(TARGETS lm-common LIBRARY)
endif()

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/lm-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/lm-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lm
    PATH_VARS LM_INCLUDE_INSTALL_DIR
              LM_LIB_INSTALL_DIR
              LM_BIN_INSTALL_DIR )

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/lm-config-version.cmake
        VERSION ${LM_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/lm-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/lm-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lm)

configure_file(cmake/lm.pc.in
        "${CMAKE_CURRENT_BINARY_DIR}/lm.pc"
        @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/lm.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
