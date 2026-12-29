cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.

project("anet" C CXX ASM)

### ANET Version
set(ANET_VERSION_MAJOR 1)
set(ANET_VERSION_MINOR 3)
set(ANET_VERSION_PATCH 0)
set(ANET_VERSION_BASE "${ANET_VERSION_MAJOR}.${ANET_VERSION_MINOR}.${ANET_VERSION_PATCH}")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

find_program(GIT_EXE NAMES git git.exe NO_CMAKE_FIND_ROOT_PATH)
if(GIT_EXE)
    # Get current git commit hash
    execute_process(COMMAND ${GIT_EXE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE ANET_BUILD_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )

    # Check if the working directory is dirty (i.e., has uncommitted changes)
    execute_process(COMMAND ${GIT_EXE} diff-index --quiet HEAD -- .
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        RESULT_VARIABLE ANET_GIT_DIRTY
        ERROR_QUIET
    )
endif()

set(ANET_VERSION "${ANET_VERSION_BASE}")

if(NOT ANET_BUILD_COMMIT)
    set(ANET_BUILD_COMMIT "unknown")
endif()

# Build the commit string with optional dirty flag
if(DEFINED ANET_GIT_DIRTY AND ANET_GIT_DIRTY EQUAL 1)
    set(ANET_BUILD_COMMIT "${ANET_BUILD_COMMIT}-dirty")
endif()

include(CheckIncludeFileCXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(ANET_STANDALONE ON)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # configure project version
    # TODO
else()
    set(ANET_STANDALONE OFF)

    if (NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endif()
endif()

if (EMSCRIPTEN)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)

    option(ANET_WASM_SINGLE_FILE "anet: embed WASM inside the generated anet.js" ON)
else()
    if (MINGW)
        set(BUILD_SHARED_LIBS_DEFAULT OFF)
    else()
        set(BUILD_SHARED_LIBS_DEFAULT ON)
    endif()
endif()

# remove the lib prefix on win32 mingw
if (WIN32)
    set(CMAKE_STATIC_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_MODULE_PREFIX  "")
endif()

option(BUILD_SHARED_LIBS           "anet: build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})
option(ANET_BACKEND_DL             "anet: build backends as dynamic libraries (requires BUILD_SHARED_LIBS)" OFF)
set(ANET_BACKEND_DIR "" CACHE PATH "anet: directory to load dynamic backends from (requires ANET_BACKEND_DL")

#
# option list
#

# TODO: mark all options as advanced when not ANET_STANDALONE

if (APPLE)
    set(ANET_METAL_DEFAULT ON)
    set(ANET_BLAS_DEFAULT ON)
    set(ANET_BLAS_VENDOR_DEFAULT "Apple")
else()
    set(ANET_METAL_DEFAULT OFF)
    set(ANET_BLAS_DEFAULT OFF)
    set(ANET_BLAS_VENDOR_DEFAULT "Generic")
endif()

if (CMAKE_CROSSCOMPILING OR DEFINED ENV{SOURCE_DATE_EPOCH})
    message(STATUS "Setting ANET_NATIVE_DEFAULT to OFF")
    set(ANET_NATIVE_DEFAULT OFF)
else()
    set(ANET_NATIVE_DEFAULT ON)
endif()

# defaults
if (NOT ANET_SGEMM_DEFAULT)
    set(ANET_SGEMM_DEFAULT OFF)
endif()

if (NOT ANET_CUDA_GRAPHS_DEFAULT)
    set(ANET_CUDA_GRAPHS_DEFAULT OFF)
endif()

# general
option(ANET_STATIC "anet: static link libraries"                     OFF)
option(ANET_NATIVE "anet: optimize the build for the current system" ${ANET_NATIVE_DEFAULT})
option(ANET_LTO    "anet: enable link time optimization"             OFF)
option(ANET_CCACHE "anet: use ccache if available"                   ON)

# debug
option(ANET_ALL_WARNINGS           "anet: enable all compiler warnings"                   ON)
option(ANET_ALL_WARNINGS_3RD_PARTY "anet: enable all compiler warnings in 3rd party libs" OFF)
option(ANET_GPROF                  "anet: enable gprof"                                   OFF)

# build
option(ANET_FATAL_WARNINGS    "anet: enable -Werror flag"    OFF)

# sanitizers
option(ANET_SANITIZE_THREAD    "anet: enable thread sanitizer"    OFF)
option(ANET_SANITIZE_ADDRESS   "anet: enable address sanitizer"   OFF)
option(ANET_SANITIZE_UNDEFINED "anet: enable undefined sanitizer" OFF)

# instruction set specific
if (ANET_NATIVE OR NOT ANET_NATIVE_DEFAULT)
    set(INS_ENB OFF)
else()
    set(INS_ENB ON)
endif()

message(DEBUG "ANET_NATIVE         : ${ANET_NATIVE}")
message(DEBUG "ANET_NATIVE_DEFAULT : ${ANET_NATIVE_DEFAULT}")
message(DEBUG "INS_ENB             : ${INS_ENB}")

option(ANET_CPU_HBM          "anet: use memkind for CPU HBM" OFF)
option(ANET_CPU_REPACK       "anet: use runtime weight conversion of Q4_0 to Q4_X_X" ON)
option(ANET_CPU_KLEIDIAI     "anet: use KleidiAI optimized kernels if applicable" OFF)
option(ANET_SSE42            "anet: enable SSE 4.2"          ${INS_ENB})
option(ANET_AVX              "anet: enable AVX"              ${INS_ENB})
option(ANET_AVX_VNNI         "anet: enable AVX-VNNI"         OFF)
option(ANET_AVX2             "anet: enable AVX2"             ${INS_ENB})
option(ANET_BMI2             "anet: enable BMI2"             ${INS_ENB})
option(ANET_AVX512           "anet: enable AVX512F"          OFF)
option(ANET_AVX512_VBMI      "anet: enable AVX512-VBMI"      OFF)
option(ANET_AVX512_VNNI      "anet: enable AVX512-VNNI"      OFF)
option(ANET_AVX512_BF16      "anet: enable AVX512-BF16"      OFF)
if (NOT MSVC)
    # in MSVC F16C and FMA is implied with AVX2/AVX512
    option(ANET_FMA          "anet: enable FMA"              ${INS_ENB})
    option(ANET_F16C         "anet: enable F16C"             ${INS_ENB})
    # MSVC does not seem to support AMX
    option(ANET_AMX_TILE     "anet: enable AMX-TILE"         OFF)
    option(ANET_AMX_INT8     "anet: enable AMX-INT8"         OFF)
    option(ANET_AMX_BF16     "anet: enable AMX-BF16"         OFF)
endif()
option(ANET_LASX             "anet: enable lasx"              ON)
option(ANET_LSX              "anet: enable lsx"               ON)
option(ANET_RVV              "anet: enable rvv"               ON)
option(ANET_RV_ZFH           "anet: enable riscv zfh"         ON)
option(ANET_RV_ZVFH          "anet: enable riscv zvfh"        ON)
option(ANET_RV_ZICBOP        "anet: enable riscv zicbop"      ON)
option(ANET_RV_ZIHINTPAUSE   "anet: enable riscv zihintpause" ON)
option(ANET_RV_ZVFBFWMA      "anet: enable riscv zvfbfwma"    OFF)
option(ANET_XTHEADVECTOR     "anet: enable xtheadvector"      OFF)
option(ANET_VXE              "anet: enable vxe"               ${ANET_NATIVE})

option(ANET_CPU_ALL_VARIANTS "anet: build all variants of the CPU backend (requires ANET_BACKEND_DL)" OFF)
set(ANET_CPU_ARM_ARCH        "" CACHE STRING "anet: CPU architecture for ARM")
set(ANET_CPU_POWERPC_CPUTYPE "" CACHE STRING "anet: CPU type for PowerPC")

# anet core
set(ANET_SCHED_MAX_COPIES  "4" CACHE STRING "anet: max input copies for pipeline parallelism")
option(ANET_CPU                             "anet: enable CPU backend"                        ON)
option(ANET_SCHED_NO_REALLOC                "anet: disallow reallocations in anet-alloc (for debugging)" OFF)

# 3rd party libs / backends
option(ANET_ACCELERATE                      "anet: enable Accelerate framework"               ON)
option(ANET_BLAS                            "anet: use BLAS"                                  ${ANET_BLAS_DEFAULT})
set(ANET_BLAS_VENDOR ${ANET_BLAS_VENDOR_DEFAULT} CACHE STRING
                                            "anet: BLAS library vendor")
option(ANET_SGEMM                       "anet: use SGEMM"                             ${ANET_SGEMM_DEFAULT})

option(ANET_CUDA                            "anet: use CUDA"                                  OFF)
set   (ANET_CUDA_CCCL_VERSION "" CACHE STRING "anet: CCCL git tag to fetch, empty to use the version bundled with the installed CUDA Toolkit")
option(ANET_MUSA                            "anet: use MUSA"                                  OFF)
option(ANET_HGGC                            "anet: use HGGC"                                  OFF)
option(ANET_CUDA_FORCE_MMQ                  "anet: use mmq kernels instead of cuBLAS"         OFF)
option(ANET_CUDA_FORCE_CUBLAS               "anet: always use cuBLAS instead of mmq kernels"  OFF)
option(ANET_CUDA_NO_PEER_COPY               "anet: do not use peer to peer copies"            OFF)
option(ANET_CUDA_NO_VMM                     "anet: do not try to use CUDA VMM"                OFF)
option(ANET_CUDA_FA                         "anet: compile anet FlashAttention CUDA kernels"  ON)
option(ANET_CUDA_FA_ALL_QUANTS              "anet: compile all quants for FlashAttention"     OFF)
set   (ANET_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" CACHE STRING
                                            "anet: FlashAttention K-V type combinations to compile, \"all\" or a list such as \"q8_0-q8_0;q8_0-q4_0\"")
option(ANET_CUDA_GRAPHS                     "anet: use CUDA graphs (the runtime only)"          ${ANET_CUDA_GRAPHS_DEFAULT})
option(ANET_CUDA_NCCL                       "anet: use NVIDIA Collective Comm. Library"       ON)
set   (ANET_CUDA_COMPRESSION_MODE "size" CACHE STRING
                                            "anet: cuda link binary compression mode; requires cuda 12.8+")
set_property(CACHE ANET_CUDA_COMPRESSION_MODE PROPERTY STRINGS "none;speed;balance;size")

option(ANET_HIP                             "anet: use HIP"                                   OFF)
option(ANET_HIP_GRAPHS                      "anet: use HIP graph"                              ON)
option(ANET_HIP_RCCL                        "anet: use ROCm Collective Comm. Library"         OFF)
option(ANET_HIP_NO_VMM                      "anet: do not try to use HIP VMM"                 ON)
option(ANET_HRX                             "anet: use HRX (experimental)"                    OFF)
option(ANET_HIP_EXPORT_METRICS              "anet: enable kernel perf metrics output"         OFF)
option(ANET_MUSA_GRAPHS                     "anet: use MUSA graph, experimental, unstable"    OFF)
option(ANET_MUSA_MUDNN_COPY                 "anet: enable muDNN for accelerated copy"         OFF)
option(ANET_HGGC_PCCL                       "anet: link PCCL"                                 OFF)
option(ANET_VULKAN                          "anet: use Vulkan"                                OFF)
option(ANET_VULKAN_CHECK_RESULTS            "anet: run Vulkan op checks"                      OFF)
option(ANET_VULKAN_DEBUG                    "anet: enable Vulkan debug output"                OFF)
option(ANET_VULKAN_MEMORY_DEBUG             "anet: enable Vulkan memory debug output"         OFF)
option(ANET_VULKAN_SHADER_DEBUG_INFO        "anet: enable Vulkan shader debug info"           OFF)
option(ANET_VULKAN_VALIDATE                 "anet: enable Vulkan validation"                  OFF)
option(ANET_VULKAN_RUN_TESTS                "anet: run Vulkan tests"                          OFF)
option(ANET_VULKAN_SHADERC_SHARED           "anet: build Shaderc as a separate shared library" OFF)
option(ANET_WEBGPU                          "anet: use WebGPU"                                OFF)
option(ANET_WEBGPU_DEBUG                    "anet: enable WebGPU debug output"                OFF)
option(ANET_WEBGPU_CPU_PROFILE              "anet: enable WebGPU profiling (CPU)"             OFF)
option(ANET_WEBGPU_GPU_PROFILE              "anet: enable WebGPU profiling (GPU)"             OFF)
option(ANET_WEBGPU_JSPI                     "anet: use JSPI for WebGPU"                       ON)
option(ANET_ZDNN                            "anet: use zDNN"                                  OFF)
option(ANET_VIRTGPU                         "anet: use the VirtGPU/Virglrenderer API Remoting frontend"     OFF)
option(ANET_VIRTGPU_BACKEND                 "anet: build the VirtGPU/Virglrenderer API Remoting backend"    OFF)
option(ANET_METAL                           "anet: use Metal"                                 ${ANET_METAL_DEFAULT})
option(ANET_METAL_NDEBUG                    "anet: disable Metal debugging"                   OFF)
option(ANET_METAL_SHADER_DEBUG              "anet: compile Metal with -fno-fast-math"         OFF)
option(ANET_METAL_EMBED_LIBRARY             "anet: embed Metal library"                       ${ANET_METAL})
set   (ANET_METAL_MACOSX_VERSION_MIN "" CACHE STRING
                                            "anet: metal minimum macOS version")
set   (ANET_METAL_STD "" CACHE STRING       "anet: metal standard version (-std flag)")
set   (ANET_METAL_TARGET_OS "macos" CACHE STRING
                                            "anet: metal -mtargetos OS name (macos, ios, xros, tvos)")
option(ANET_OPENMP                          "anet: use OpenMP"                                ON)
option(ANET_RPC                             "anet: use RPC"                                   OFF)
option(ANET_SYCL                            "anet: use SYCL"                                  OFF)
option(ANET_SYCL_F16                        "anet: use 16 bit floats for sycl calculations"   OFF)
option(ANET_SYCL_SUPPORT_XMX                "anet: build the XMX (DPAS) code paths in the SYCL backend" ON)
option(ANET_SYCL_GRAPH                      "anet: enable graphs in the SYCL backend"         ON)
option(ANET_SYCL_HOST_MEM_FALLBACK          "anet: allow host memory fallback in SYCL reorder (requires kernel 6.8+)" ON)
option(ANET_SYCL_SUPPORT_LEVEL_ZERO_API     "anet: use Level Zero API in SYCL backend"  ON)
option(ANET_SYCL_DNN                        "anet: enable oneDNN in the SYCL backend"         ON)
option(ANET_SYCL_XMX_EMULATION              "anet: compute XMX (dpas, joint_matrix) in software in the SYCL backend, for debugging" OFF)
set   (ANET_SYCL_TARGET "INTEL" CACHE STRING
                                            "anet: sycl target device")
set   (ANET_SYCL_DEVICE_ARCH "" CACHE STRING
                                            "anet: sycl device architecture")

option(ANET_OPENVINO                        "anet: use OPENVINO"                              OFF)
option(ANET_ET                              "anet: use ET backend"                            OFF)
option(ANET_ET_SYSEMU                       "anet: use ET backend via sysemu"                 OFF)

option(ANET_OPENCL                          "anet: use OpenCL"                                OFF)
option(ANET_OPENCL_PROFILING                "anet: use OpenCL profiling (increases overhead)" OFF)
option(ANET_OPENCL_EMBED_KERNELS            "anet: embed kernels"                             ON)
option(ANET_OPENCL_USE_ADRENO_KERNELS       "anet: use optimized kernels for Adreno"          ON)
option(ANET_OPENCL_USE_ADRENO_BIN_KERNELS   "anet: load the Adreno binary kernel library"     OFF)
option(ANET_OPENCL_ADRENO_BIN_KERNELS_FETCH "anet: fetch the Adreno binary kernel library"    OFF)
set   (ANET_OPENCL_TARGET_VERSION "300" CACHE STRING
                                            "anet: OpenCL API version to target")

option(ANET_HEXAGON                         "anet: enable Hexagon backend"                    OFF)
option(ANET_HEXAGON_STUB                    "anet: build Hexagon backend with stubbed HTP/FastRPC (no Hexagon SDK)" OFF)

# toolchain for vulkan-shaders-gen
set   (ANET_VULKAN_SHADERS_GEN_TOOLCHAIN "" CACHE FILEPATH "anet: toolchain file for vulkan-shaders-gen")

option(ANET_ZENDNN                          "anet: use ZenDNN"                                OFF)
option(ZENDNN_ROOT                          "anet: path to ZenDNN installation"               "")

# extra artifacts
option(ANET_BUILD_TESTS    "anet: build tests"    ${ANET_STANDALONE})
option(ANET_BUILD_EXAMPLES "anet: build examples" ${ANET_STANDALONE})

#
# dependencies
#

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

set(THREADS_PREFER_PTHREAD_FLAG ON)

find_package(Threads REQUIRED)

include(GNUInstallDirs)

#
# build the library
#

add_subdirectory(src)

#
# tests and examples
#

if (ANET_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif ()

if (ANET_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif ()

#
# install
#

include(CMakePackageConfigHelpers)

# all public headers
set(ANET_PUBLIC_HEADERS
    include/anet.h
    include/anet-cpu.h
    include/anet-alloc.h
    include/anet-backend.h
    include/anet-blas.h
    include/anet-cann.h
    include/anet-cpp.h
    include/anet-cuda.h
    include/anet-opt.h
    include/anet-metal.h
    include/anet-rpc.h
    include/anet-virtgpu.h
    include/anet-sycl.h
    include/anet-vulkan.h
    include/anet-webgpu.h
    include/anet-zendnn.h
    include/anet-openvino.h
    include/gguf.h)

set_target_properties(anet PROPERTIES PUBLIC_HEADER "${ANET_PUBLIC_HEADERS}")
install(TARGETS anet LIBRARY PUBLIC_HEADER)
install(TARGETS anet-base LIBRARY)

if (ANET_STANDALONE)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/anet.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/anet.pc
        @ONLY)

    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/anet.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

#
# Create CMake package
#



# Capture variables prefixed with ANET_.

set(variable_set_statements
"
####### Expanded from @ANET_VARIABLES_EXPANED@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run        #######

")

set(ANET_SHARED_LIB ${BUILD_SHARED_LIBS})

get_cmake_property(all_variables VARIABLES)
foreach(variable_name IN LISTS all_variables)
    if(variable_name MATCHES "^ANET_")
        string(REPLACE ";" "\\;"
               variable_value "${${variable_name}}")

        set(variable_set_statements
            "${variable_set_statements}set(${variable_name} \"${variable_value}\")\n")
    endif()
endforeach()

set(ANET_VARIABLES_EXPANDED ${variable_set_statements})

# Create the CMake package and set install location.

set(ANET_INSTALL_VERSION ${ANET_VERSION})
set(ANET_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(ANET_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(ANET_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/anet-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/anet-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/anet
    PATH_VARS ANET_INCLUDE_INSTALL_DIR
              ANET_LIB_INSTALL_DIR
              ANET_BIN_INSTALL_DIR)

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/anet-config-version.cmake
    VERSION ${ANET_INSTALL_VERSION}
    COMPATIBILITY SameMajorVersion)

message(STATUS "anet version: ${ANET_INSTALL_VERSION}")
message(STATUS "anet commit:  ${ANET_BUILD_COMMIT}")

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/anet-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/anet-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/anet)

if (MSVC)
    set(MSVC_WARNING_FLAGS
        /wd4005  # Macro redefinition
        /wd4244  # Conversion from one type to another type, possible loss of data
        /wd4267  # Conversion from 'size_t' to a smaller type, possible loss of data
        /wd4305  # Conversion from 'type1' to 'type2', possible loss of data
        /wd4566  # Conversion from 'char' to 'wchar_t', possible loss of data
        /wd4996  # Disable POSIX deprecation warnings
        /wd4702  # Unreachable code warnings
    )
    set(MSVC_COMPILE_OPTIONS
        "$<$<COMPILE_LANGUAGE:C>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
    )
    function(configure_msvc_target target_name)
        if(TARGET ${target_name})
            target_compile_options(${target_name} PRIVATE ${MSVC_WARNING_FLAGS})
            target_compile_options(${target_name} PRIVATE ${MSVC_COMPILE_OPTIONS})
        endif()
    endfunction()

    configure_msvc_target(anet-base)
    configure_msvc_target(anet)
    configure_msvc_target(anet-cpu)
    configure_msvc_target(anet-cpu-x64)
    configure_msvc_target(anet-cpu-sse42)
    configure_msvc_target(anet-cpu-sandybridge)
    # __FMA__ and __F16C__ are not defined in MSVC, however they are implied with AVX2/AVX512
    # skipping            anet-cpu-ivybridge
    # skipping            anet-cpu-piledriver
    configure_msvc_target(anet-cpu-haswell)
    configure_msvc_target(anet-cpu-skylakex)
    configure_msvc_target(anet-cpu-cannonlake)
    configure_msvc_target(anet-cpu-cascadelake)
    configure_msvc_target(anet-cpu-icelake)
    # MSVC 2022 doesn't support BF16 intrinsics without `/arch:AVX10.1` ?!
    # https://learn.microsoft.com/en-us/cpp/intrinsics/x64-amd64-intrinsics-list?view=msvc-170
    # https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-170
    # skipping            anet-cpu-cooperlake
    # skipping            anet-cpu-zen4
    configure_msvc_target(anet-cpu-alderlake)
    # MSVC doesn't support AMX
    # skipping            anet-cpu-sapphirerapids

    if (ANET_BUILD_EXAMPLES)
        configure_msvc_target(common-anet)
        configure_msvc_target(common)

        configure_msvc_target(mnist-common)
        configure_msvc_target(mnist-eval)
        configure_msvc_target(mnist-train)

        configure_msvc_target(gpt-2-ctx)
        configure_msvc_target(gpt-2-alloc)
        configure_msvc_target(gpt-2-backend)
        configure_msvc_target(gpt-2-sched)
        configure_msvc_target(gpt-2-quantize)
        configure_msvc_target(gpt-2-batched)

        configure_msvc_target(gpt-j)
        configure_msvc_target(gpt-j-quantize)

        configure_msvc_target(magika)
        configure_msvc_target(yolov3-tiny)
        configure_msvc_target(sam)

        configure_msvc_target(simple-ctx)
        configure_msvc_target(simple-backend)
    endif()

    if (ANET_BUILD_TESTS)
        configure_msvc_target(test-mul-mat)
        configure_msvc_target(test-arange)
        configure_msvc_target(test-backend-ops)
        configure_msvc_target(test-cont)
        configure_msvc_target(test-conv-transpose)
        configure_msvc_target(test-conv-transpose-1d)
        configure_msvc_target(test-conv1d)
        configure_msvc_target(test-conv2d)
        configure_msvc_target(test-conv2d-dw)
        configure_msvc_target(test-customop)
        configure_msvc_target(test-dup)
        configure_msvc_target(test-opt)
        configure_msvc_target(test-pool)
    endif ()
endif()
