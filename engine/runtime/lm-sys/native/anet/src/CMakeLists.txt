include(CheckCXXCompilerFlag)
include("../cmake/common.cmake")

add_compile_definitions(ANET_SCHED_MAX_COPIES=${ANET_SCHED_MAX_COPIES})

# enable libstdc++ assertions for debug builds
if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
endif()

if (NOT MSVC)
    if (ANET_SANITIZE_THREAD)
        add_compile_options(-fsanitize=thread)
        link_libraries     (-fsanitize=thread)
    endif()

    if (ANET_SANITIZE_ADDRESS)
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        link_libraries     (-fsanitize=address)
    endif()

    if (ANET_SANITIZE_UNDEFINED)
        add_compile_options(-fsanitize=undefined)
        link_libraries     (-fsanitize=undefined)
    endif()
endif()

if (ANET_FATAL_WARNINGS)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND C_FLAGS   -Werror)
        list(APPEND CXX_FLAGS -Werror)
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        add_compile_options(/WX)
    endif()
endif()

if (ANET_ALL_WARNINGS)
    if (NOT MSVC)
        list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)
        list(APPEND C_FLAGS       -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                  -Werror=implicit-int -Werror=implicit-function-declaration)
        list(APPEND CXX_FLAGS     -Wmissing-declarations -Wmissing-noreturn)

        list(APPEND C_FLAGS   ${WARNING_FLAGS})
        list(APPEND CXX_FLAGS ${WARNING_FLAGS})

        anet_get_flags(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})

        add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS};${GF_C_FLAGS}>"
                            "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS};${GF_CXX_FLAGS}>")
    else()
        # todo : msvc
        set(C_FLAGS   "")
        set(CXX_FLAGS "")
    endif()
endif()

if (ANET_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT result OUTPUT output)
    if (result)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    else()
        message(WARNING "IPO is not supported: ${output}")
    endif()
endif()

if (ANET_CCACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(ANET_CCACHE_FOUND ccache)
    find_program(ANET_SCCACHE_FOUND sccache)

    if (ANET_CCACHE_FOUND OR ANET_SCCACHE_FOUND)
        if(ANET_CCACHE_FOUND)
            set(ANET_CCACHE_VARIANT ccache)
        else()
            set(ANET_CCACHE_VARIANT sccache)
        endif()
        # TODO: should not be set globally
        if (ANET_SYCL AND ANET_CCACHE_FOUND AND WIN32)
            set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "ccache compiler_type=icl")
        else ()
            set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${ANET_CCACHE_VARIANT}")
        endif ()
        set(ENV{CCACHE_SLOPPINESS} time_macros)
        message(STATUS "${ANET_CCACHE_VARIANT} found, compilation results will be cached. Disable with ANET_CCACHE=OFF.")
    else()
        message(STATUS "Warning: ccache not found - consider installing it for faster compilation or disable this warning with ANET_CCACHE=OFF")
    endif ()
endif()

# this version of Apple ld64 is buggy
execute_process(
    COMMAND ${CMAKE_C_COMPILER} ${CMAKE_EXE_LINKER_FLAGS} -Wl,-v
    ERROR_VARIABLE output
    OUTPUT_QUIET
)

if (output MATCHES "dyld-1015\.7")
    add_compile_definitions(HAVE_BUGGY_APPLE_LINKER)
endif()

# architecture specific
# TODO: probably these flags need to be tweaked on some architectures
#       feel free to update the Makefile for your architecture and send a pull request or issue
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
if (MSVC)
    string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" CMAKE_GENERATOR_PLATFORM_LWR)
    message(STATUS "CMAKE_GENERATOR_PLATFORM: ${CMAKE_GENERATOR_PLATFORM}")
else ()
    set(CMAKE_GENERATOR_PLATFORM_LWR "")
endif ()
anet_get_system_arch()
message(STATUS "ANET_SYSTEM_ARCH: ${ANET_SYSTEM_ARCH}")

if (NOT MSVC)
    if (ANET_STATIC)
        if (UNIX AND NOT APPLE)
            set(CMAKE_FIND_LIBRARY_SUFFIXES ".a;.so")
        endif()
        add_link_options(-static)
        if (MINGW)
            add_link_options(-static-libgcc -static-libstdc++)
        endif()
    endif()
    if (ANET_GPROF)
        add_compile_options(-pg)
    endif()
endif()

#
# POSIX conformance
#

# POSIX.1-2001 with XSI extensions provides clock_gettime, CLOCK_MONOTONIC, posix_memalign and M_PI.
# OpenBSD needs POSIX.1-2008 for locale_t. FreeBSD needs it for F_DUPFD_CLOEXEC and strnlen.
if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD|FreeBSD")
    add_compile_definitions(_XOPEN_SOURCE=700)
elseif (CMAKE_SYSTEM_NAME MATCHES "AIX")
    # Don't define _XOPEN_SOURCE.  We need _ALL_SOURCE, which is the default,
    # in order to define _SC_PHYS_PAGES.
else()
    add_compile_definitions(_XOPEN_SOURCE=600)
endif()

# Data types, macros and functions related to controlling CPU affinity and
# some memory allocation are available on Linux through GNU extensions in libc
if (CMAKE_SYSTEM_NAME MATCHES "Linux" OR CMAKE_SYSTEM_NAME MATCHES "Android")
    add_compile_definitions(_GNU_SOURCE)
endif()

# RLIMIT_MEMLOCK came in BSD, is not specified in POSIX.1,
# and on macOS its availability depends on enabling Darwin extensions
# similarly on DragonFly, enabling BSD extensions is necessary
if (
    CMAKE_SYSTEM_NAME MATCHES "Darwin" OR
    CMAKE_SYSTEM_NAME MATCHES "iOS"    OR
    CMAKE_SYSTEM_NAME MATCHES "tvOS"   OR
    CMAKE_SYSTEM_NAME MATCHES "DragonFly"
)
    add_compile_definitions(_DARWIN_C_SOURCE)
endif()

# alloca is a non-standard interface that is not visible on BSDs when
# POSIX conformance is specified, but not all of them provide a clean way
# to enable it in such cases
if (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
    add_compile_definitions(__BSD_VISIBLE)
endif()
if (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
    add_compile_definitions(_NETBSD_SOURCE)
endif()
if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
    add_compile_definitions(_BSD_SOURCE)
endif()

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# anet

if (ANET_BACKEND_DL AND NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "ANET_BACKEND_DL requires BUILD_SHARED_LIBS")
endif()

add_library(anet-base
            ../include/anet.h
            ../include/anet-alloc.h
            ../include/anet-backend.h
            ../include/anet-cpp.h
            ../include/anet-opt.h
            ../include/gguf.h
            anet.c
            anet.cpp
            anet-alloc.c
            anet-backend.cpp
            anet-backend-meta.cpp
            anet-opt.cpp
            anet-threading.cpp
            anet-threading.h
            anet-quants.c
            anet-quants.h
            gguf.cpp)

set_target_properties(anet-base PROPERTIES
    VERSION ${ANET_VERSION}
    SOVERSION ${ANET_VERSION_MAJOR}
)

configure_file(anet-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/anet-version.h @ONLY)

target_include_directories(anet-base PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})

# icx/icpx default to -fp-model=fast, which contracts and reassociates the reference quantizers, so their output
# depends on the compiler; keep anet-base IEEE-exact so the CPU reference matches gcc/clang builds
if (CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(anet-base PRIVATE -fp-model=precise)
endif()
if (ANET_BACKEND_DL)
    target_compile_definitions(anet-base PUBLIC ANET_BACKEND_DL)
endif()

if (ANET_SCHED_NO_REALLOC)
    target_compile_definitions(anet-base PUBLIC ANET_SCHED_NO_REALLOC)
endif()

if (ANET_OPENMP)
    find_package(OpenMP)
    if (OpenMP_FOUND)
        set(ANET_OPENMP_TARGET_C OpenMP::OpenMP_C)
        set(ANET_OPENMP_TARGET_CXX OpenMP::OpenMP_CXX)
        set(ANET_OPENMP_ENABLED "ON" CACHE INTERNAL "")
    else()
        set(ANET_OPENMP_ENABLED "OFF" CACHE INTERNAL "")
        message(WARNING "OpenMP not found")
    endif()
else()
    set(ANET_OPENMP_ENABLED "OFF" CACHE INTERNAL "")
endif()

if (ANET_OPENMP_ENABLED)
    target_compile_definitions(anet-base PRIVATE ANET_USE_OPENMP)
    target_link_libraries(anet-base PRIVATE ${ANET_OPENMP_TARGET_C} ${ANET_OPENMP_TARGET_CXX})
endif()

add_library(anet
            anet-backend-dl.cpp
            anet-backend-reg.cpp)
add_library(anet::anet ALIAS anet)

set_target_properties(anet PROPERTIES
    VERSION ${ANET_VERSION}
    SOVERSION ${ANET_VERSION_MAJOR}
)

if (ANET_BACKEND_DIR)
    if (NOT ANET_BACKEND_DL)
        message(FATAL_ERROR "ANET_BACKEND_DIR requires ANET_BACKEND_DL")
    endif()
    target_compile_definitions(anet PUBLIC ANET_BACKEND_DIR="${ANET_BACKEND_DIR}")
endif()

target_link_libraries(anet PUBLIC anet-base)

if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_libraries(anet PRIVATE dl)
endif()

function(anet_add_backend_library backend)
    if (ANET_BACKEND_DL)
        add_library(${backend} MODULE ${ARGN})
        # write the shared library to the output directory
        set_target_properties(${backend} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
        target_compile_definitions(${backend} PRIVATE ANET_BACKEND_DL)
        add_dependencies(anet ${backend})
        if (ANET_BACKEND_DIR)
            install(TARGETS ${backend} LIBRARY DESTINATION ${ANET_BACKEND_DIR})
        else()
            install(TARGETS ${backend} LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    else()
        add_library(${backend} ${ARGN})
        target_link_libraries(anet PUBLIC ${backend})
        install(TARGETS ${backend} LIBRARY)
    endif()

    target_link_libraries(${backend} PRIVATE anet-base)
    target_include_directories(${backend} PRIVATE ..)

    if (${BUILD_SHARED_LIBS})
        target_compile_definitions(${backend} PRIVATE ANET_BACKEND_BUILD)
        target_compile_definitions(${backend} PUBLIC  ANET_BACKEND_SHARED)
    endif()

    # Set versioning properties for all backend libraries
    # Building a MODULE library with a version is not supported on macOS (https://gitlab.kitware.com/cmake/cmake/-/issues/20782)
    if (NOT (APPLE AND ANET_BACKEND_DL))
        set_target_properties(${backend} PROPERTIES
            VERSION ${ANET_VERSION}
            SOVERSION ${ANET_VERSION_MAJOR}
        )
    endif()

    if(NOT ANET_AVAILABLE_BACKENDS)
        set(ANET_AVAILABLE_BACKENDS "${backend}"
            CACHE INTERNAL "List of backends for cmake package")
    else()
        list(FIND ANET_AVAILABLE_BACKENDS "${backend}" has_backend)
        if(has_backend EQUAL -1)
            set(ANET_AVAILABLE_BACKENDS "${ANET_AVAILABLE_BACKENDS};${backend}"
                CACHE INTERNAL "List of backends for cmake package")
        endif()
    endif()
endfunction()

function(anet_add_backend backend)
    string(TOUPPER "ANET_${backend}" backend_id)
    if (${backend_id})
        string(TOLOWER "anet-${backend}" backend_target)
        add_subdirectory(${backend_target})
        message(STATUS "Including ${backend} backend")
        if (NOT ANET_BACKEND_DL)
            string(TOUPPER "ANET_USE_${backend}" backend_use)
            target_compile_definitions(anet PUBLIC ${backend_use})
        endif()
    endif()
endfunction()

function(anet_add_cpu_backend_variant tag_name)
    set(ANET_CPU_TAG_NAME ${tag_name})
    # other: OPENMP SGEMM CPU_HBM
    if (ANET_SYSTEM_ARCH STREQUAL "x86")
        foreach (feat NATIVE
                      SSE42
                      AVX AVX2 BMI2 AVX_VNNI FMA F16C
                      AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16
                      AMX_TILE AMX_INT8 AMX_BF16)
            set(ANET_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(ANET_${feat} ON)
        endforeach()
    elseif (ANET_SYSTEM_ARCH STREQUAL "ARM")
        foreach (feat ${ARGN})
            set(ANET_INTERNAL_${feat} ON)
        endforeach()
    elseif (ANET_SYSTEM_ARCH STREQUAL "PowerPC")
        foreach (feat ${ARGN})
            set(ANET_INTERNAL_${feat} ON)
        endforeach()
    elseif (ANET_SYSTEM_ARCH STREQUAL "s390x")
        set(ANET_NATIVE OFF)

        foreach (feat VXE2 NNPA)
            set(ANET_INTERNAL_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(ANET_INTERNAL_${feat} ON)
        endforeach()
    elseif (ANET_SYSTEM_ARCH STREQUAL "riscv64")
        foreach (feat RVV)
            set(ANET_INTERNAL_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(ANET_INTERNAL_${feat} ON)
        endforeach()
    endif()

    anet_add_cpu_backend_variant_impl(${tag_name})
endfunction()

anet_add_backend(CPU)

if (ANET_CPU_ALL_VARIANTS)
    if (NOT ANET_BACKEND_DL)
        message(FATAL_ERROR "ANET_CPU_ALL_VARIANTS requires ANET_BACKEND_DL")
    elseif (ANET_CPU_ARM_ARCH)
        message(FATAL_ERROR "Cannot use both ANET_CPU_ARM_ARCH and ANET_CPU_ALL_VARIANTS")
    endif()
    if (ANET_SYSTEM_ARCH STREQUAL "x86")
        anet_add_cpu_backend_variant(x64)
        anet_add_cpu_backend_variant(sse42              SSE42)
        anet_add_cpu_backend_variant(sandybridge        SSE42 AVX)
        if (NOT MSVC)
            # __FMA__ and __F16C__ are not defined in MSVC, however they are implied with AVX2/AVX512
            anet_add_cpu_backend_variant(ivybridge      SSE42 AVX F16C)
            anet_add_cpu_backend_variant(piledriver     SSE42 AVX F16C FMA)
        endif()
        anet_add_cpu_backend_variant(haswell            SSE42 AVX F16C FMA AVX2 BMI2)
        anet_add_cpu_backend_variant(skylakex           SSE42 AVX F16C FMA AVX2 BMI2 AVX512)
        anet_add_cpu_backend_variant(cannonlake         SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI)
        anet_add_cpu_backend_variant(cascadelake        SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VNNI)
        anet_add_cpu_backend_variant(icelake            SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI)
        if (NOT MSVC)
            # MSVC 2022 doesn't support BF16 intrinsics without `/arch:AVX10.1` ?!
            # https://learn.microsoft.com/en-us/cpp/intrinsics/x64-amd64-intrinsics-list?view=msvc-170
            # https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-170
            anet_add_cpu_backend_variant(cooperlake     SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VNNI AVX512_BF16)
            anet_add_cpu_backend_variant(zen4           SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16)
        endif()
        anet_add_cpu_backend_variant(alderlake          SSE42 AVX F16C FMA AVX2 BMI2 AVX_VNNI)
        if (NOT MSVC)
            # MSVC doesn't support AMX
            anet_add_cpu_backend_variant(sapphirerapids SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8)
        endif()
    elseif(ANET_SYSTEM_ARCH STREQUAL "ARM")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            # Many of these features are optional so we build versions with popular
            # combinations and name the backends based on the version they were
            # first released with
            anet_add_cpu_backend_variant(armv8.0_1)
            anet_add_cpu_backend_variant(armv8.2_1    DOTPROD)
            anet_add_cpu_backend_variant(armv8.2_2    DOTPROD FP16_VECTOR_ARITHMETIC)
            anet_add_cpu_backend_variant(armv8.2_3    DOTPROD FP16_VECTOR_ARITHMETIC SVE)
            anet_add_cpu_backend_variant(armv8.6_1    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8)
            anet_add_cpu_backend_variant(armv8.6_2    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SVE2)
            anet_add_cpu_backend_variant(armv9.2_1    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SME)
            anet_add_cpu_backend_variant(armv9.2_2    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SVE2 SME)
        elseif (CMAKE_SYSTEM_NAME MATCHES "Android")
            # Android-specific backends with SoC-compatible feature sets
            anet_add_cpu_backend_variant(android_armv8.0_1)
            anet_add_cpu_backend_variant(android_armv8.2_1    DOTPROD)
            anet_add_cpu_backend_variant(android_armv8.2_2    DOTPROD FP16_VECTOR_ARITHMETIC)
            anet_add_cpu_backend_variant(android_armv8.6_1    DOTPROD FP16_VECTOR_ARITHMETIC MATMUL_INT8)
            anet_add_cpu_backend_variant(android_armv9.0_1    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE2)
            anet_add_cpu_backend_variant(android_armv9.2_1    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE SME)
            anet_add_cpu_backend_variant(android_armv9.2_2    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE SVE2 SME)
        elseif (APPLE)
            anet_add_cpu_backend_variant(apple_m1             DOTPROD)
            anet_add_cpu_backend_variant(apple_m2_m3          DOTPROD MATMUL_INT8)
            anet_add_cpu_backend_variant(apple_m4             DOTPROD MATMUL_INT8 NOSVE SME)
        else()
            message(FATAL_ERROR "Unsupported ARM target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "PowerPC")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux|AIX")
            anet_add_cpu_backend_variant(power0)
            anet_add_cpu_backend_variant(power7_1       POWER7)
            anet_add_cpu_backend_variant(power7_2       POWER7  VSX)
            anet_add_cpu_backend_variant(power8_1       POWER8)
            anet_add_cpu_backend_variant(power8_2       POWER8  VSX)
            anet_add_cpu_backend_variant(power9         POWER9  VSX)
            anet_add_cpu_backend_variant(power10        POWER10 VSX)
            # POWER11 backend: only if compiler supports -mcpu=power11
            check_cxx_compiler_flag("-mcpu=power11" ANET_CXX_SUPPORTS_POWER11)
            if (ANET_CXX_SUPPORTS_POWER11)
                message(STATUS "Compiler supports -mcpu=power11, enabling POWER11 backend")
                anet_add_cpu_backend_variant(power11 POWER11 VSX)
            else()
                message(STATUS "Skipping POWER11 backend: compiler does not support -mcpu=power11")
            endif()
        else()
            message(FATAL_ERROR "Unsupported PowerPC target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "s390x")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            anet_add_cpu_backend_variant(z15    Z15 VXE2)
            anet_add_cpu_backend_variant(z16    Z16 VXE2 NNPA)

            # check if compiler supports "-march=z17" codename
            check_cxx_compiler_flag("-march=arch15" ANET_CXX_SUPPORTS_Z17)
            if (ANET_CXX_SUPPORTS_Z17)
                anet_add_cpu_backend_variant(arch15 Z17 VXE2 NNPA)
            else()
                message(WARNING "Skipping z17 target: compiler must be GCC 15.1 and later")
            endif()
        else()
            message(FATAL_ERROR "Unsupported s390x target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "riscv64")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            anet_add_cpu_backend_variant(riscv64_0)
            anet_add_cpu_backend_variant(riscv64_v   RVV)
        else()
            message(FATAL_ERROR "Unsupported RISC-V target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    else()
        message(FATAL_ERROR "ANET_CPU_ALL_VARIANTS not yet supported with ${ANET_SYSTEM_ARCH} on ${CMAKE_SYSTEM_NAME}")
    endif()
elseif (ANET_CPU)
    anet_add_cpu_backend_variant_impl("")
endif()

anet_add_backend(BLAS)
anet_add_backend(CANN)
anet_add_backend(CUDA)
anet_add_backend(ET)
anet_add_backend(HIP)
anet_add_backend(HRX)
anet_add_backend(METAL)
anet_add_backend(MUSA)
anet_add_backend(HGGC)
anet_add_backend(RPC)
anet_add_backend(VirtGPU)
anet_add_backend(SYCL)
anet_add_backend(Vulkan)
anet_add_backend(WebGPU)
anet_add_backend(zDNN)
anet_add_backend(OpenCL)
anet_add_backend(Hexagon)
anet_add_backend(ZenDNN)
anet_add_backend(OPENVINO)

foreach (target anet-base anet)
    target_include_directories(${target} PUBLIC    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include> $<INSTALL_INTERFACE:include>)
    target_compile_features   (${target} PRIVATE c_std_11 cxx_std_17) # don't bump
endforeach()

target_link_libraries(anet-base PRIVATE Threads::Threads)

if (MATH_LIBRARY)
    target_link_libraries(anet-base PRIVATE ${MATH_LIBRARY})
elseif (NOT WIN32 AND NOT DEFINED ENV{ONEAPI_ROOT})
    target_link_libraries(anet-base PRIVATE m)
endif()

if (CMAKE_SYSTEM_NAME MATCHES "Android")
    target_link_libraries(anet-base PRIVATE dl)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "visionOS")
    target_compile_definitions(anet-base PUBLIC _DARWIN_C_SOURCE)
endif()

if (BUILD_SHARED_LIBS)
    foreach (target anet-base anet)
        set_target_properties(${target} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
        )
        target_compile_definitions(${target} PRIVATE ANET_BUILD)
        target_compile_definitions(${target} PUBLIC  ANET_SHARED)
    endforeach()
endif()
