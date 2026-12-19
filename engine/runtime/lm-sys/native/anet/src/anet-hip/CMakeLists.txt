if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -O2")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (ANET_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.1)
    message(FATAL_ERROR "At least ROCM/HIP V6.1 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   ANET_HEADERS_ROCM "../anet-cuda/*.cuh")
list(APPEND ANET_HEADERS_ROCM "../../include/anet-cuda.h")

file(GLOB   ANET_SOURCES_ROCM "../anet-cuda/*.cu")
file(GLOB   SRCS "../anet-cuda/template-instances/fattn-tile*.cu")
list(APPEND ANET_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../anet-cuda/template-instances/fattn-mma*.cu")
list(APPEND ANET_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../anet-cuda/template-instances/mmq*.cu")
list(APPEND ANET_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../anet-cuda/template-instances/mmf*.cu")
list(APPEND ANET_SOURCES_ROCM ${SRCS})

if (ANET_CUDA_FA_ALL_QUANTS)
    file(GLOB   SRCS "../anet-cuda/template-instances/fattn-vec*.cu")
    list(APPEND ANET_SOURCES_ROCM ${SRCS})
    add_compile_definitions(ANET_CUDA_FA_ALL_QUANTS)
else()
    list(APPEND ANET_SOURCES_ROCM
        ../anet-cuda/template-instances/fattn-vec-instance-f16-f16.cu
        ../anet-cuda/template-instances/fattn-vec-instance-q4_0-q4_0.cu
        ../anet-cuda/template-instances/fattn-vec-instance-q8_0-q8_0.cu
        ../anet-cuda/template-instances/fattn-vec-instance-bf16-bf16.cu)
endif()

anet_add_backend_library(anet-hip
                         ${ANET_HEADERS_ROCM}
                         ${ANET_SOURCES_ROCM}
                        )

# TODO: do not use CUDA definitions for HIP
if (NOT ANET_BACKEND_DL)
    target_compile_definitions(anet PUBLIC ANET_USE_CUDA)
endif()

add_compile_definitions(ANET_USE_HIP)

if (ANET_CUDA_FORCE_MMQ)
    add_compile_definitions(ANET_CUDA_FORCE_MMQ)
endif()

if (ANET_CUDA_FORCE_CUBLAS)
    add_compile_definitions(ANET_CUDA_FORCE_CUBLAS)
endif()

if (ANET_CUDA_NO_PEER_COPY)
    add_compile_definitions(ANET_CUDA_NO_PEER_COPY)
endif()

if (ANET_HIP_GRAPHS)
    add_compile_definitions(ANET_HIP_GRAPHS)
endif()

if (ANET_HIP_NO_VMM)
    add_compile_definitions(ANET_HIP_NO_VMM)
endif()

if (NOT ANET_HIP_MMQ_MFMA)
    add_compile_definitions(ANET_HIP_NO_MMQ_MFMA)
endif()

if (ANET_HIP_RCCL)
    add_compile_definitions(ANET_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (ANET_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

# Fast math for HIP, like CUDA's -use_fast_math. Not -ffast-math: that implies -ffinite-math-only, which breaks anet's INFINITY masking and produces NaNs.
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -funsafe-math-optimizations")

if (NOT ANET_CUDA_FA)
    add_compile_definitions(ANET_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${ANET_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${ANET_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(anet-hip PRIVATE hip::device)
else()
    set_source_files_properties(${ANET_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (ANET_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (ANET_HIP_RCCL)
    target_link_libraries(anet-hip PRIVATE anet-base roc::rccl)
endif()

target_link_libraries(anet-hip PRIVATE anet-base hip::host roc::rocblas roc::hipblas)
