function(anet_add_cpu_backend_features cpu_name arch)
    # The feature detection code is compiled as a separate target so that
    # it can be built without the architecture flags
    # Since multiple variants of the CPU backend may be included in the same
    # build, using set_source_files_properties() to set the arch flags is not possible
    set(ANET_CPU_FEATS_NAME ${cpu_name}-feats)
    add_library(${ANET_CPU_FEATS_NAME} OBJECT anet-cpu/arch/${arch}/cpu-feats.cpp)
    target_include_directories(${ANET_CPU_FEATS_NAME} PRIVATE . ../include)
    target_compile_definitions(${ANET_CPU_FEATS_NAME} PRIVATE ${ARGN})
    target_compile_definitions(${ANET_CPU_FEATS_NAME} PRIVATE ANET_BACKEND_DL ANET_BACKEND_BUILD ANET_BACKEND_SHARED)
    set_target_properties(${ANET_CPU_FEATS_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Disable LTO for the feature detection code to prevent cross-module optimization
    # from inlining architecture-specific instructions into the score function.
    # Without this, LTO can cause SIGILL when loading backends on older CPUs
    # (e.g., loading power10 backend on power9 crashes before feature check runs).
    target_compile_options(${ANET_CPU_FEATS_NAME} PRIVATE -fno-lto)
    target_link_libraries(${cpu_name} PRIVATE ${ANET_CPU_FEATS_NAME})
endfunction()

function(anet_add_cpu_backend_variant_impl tag_name)
    if (tag_name)
        set(ANET_CPU_NAME anet-cpu-${tag_name})
    else()
        set(ANET_CPU_NAME anet-cpu)
    endif()

    anet_add_backend_library(${ANET_CPU_NAME})

    list (APPEND ANET_CPU_SOURCES
        anet-cpu/anet-cpu.c
        anet-cpu/anet-cpu.cpp
        anet-cpu/repack.cpp
        anet-cpu/repack.h
        anet-cpu/hbm.cpp
        anet-cpu/hbm.h
        anet-cpu/quants.c
        anet-cpu/quants.h
        anet-cpu/traits.cpp
        anet-cpu/traits.h
        anet-cpu/amx/amx.cpp
        anet-cpu/amx/amx.h
        anet-cpu/amx/mmq.cpp
        anet-cpu/amx/mmq.h
        anet-cpu/tiled/tiled.cpp
        anet-cpu/tiled/tiled.h
        anet-cpu/tiled/tiled-kernel.cpp
        anet-cpu/tiled/tiled-kernel.h
        anet-cpu/anet-cpu-impl.h
        anet-cpu/common.h
        anet-cpu/binary-ops.h
        anet-cpu/binary-ops.cpp
        anet-cpu/unary-ops.h
        anet-cpu/unary-ops.cpp
        anet-cpu/simd-mappings.h
        anet-cpu/vec.h
        anet-cpu/vec.cpp
        anet-cpu/ops.h
        anet-cpu/ops.cpp
        )

    target_compile_features(${ANET_CPU_NAME} PRIVATE c_std_11 cxx_std_17)
    target_include_directories(${ANET_CPU_NAME} PRIVATE . anet-cpu)

    if (APPLE AND ANET_ACCELERATE)
        find_library(ACCELERATE_FRAMEWORK Accelerate)
        if (ACCELERATE_FRAMEWORK)
            message(STATUS "Accelerate framework found")

            target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_ACCELERATE)
            target_compile_definitions(${ANET_CPU_NAME} PRIVATE ACCELERATE_NEW_LAPACK)
            target_compile_definitions(${ANET_CPU_NAME} PRIVATE ACCELERATE_LAPACK_ILP64)

            target_link_libraries(${ANET_CPU_NAME} PRIVATE ${ACCELERATE_FRAMEWORK})
        else()
            message(WARNING "Accelerate framework not found")
        endif()
    endif()

    if (ANET_OPENMP_ENABLED)
        target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_OPENMP)
        target_link_libraries(${ANET_CPU_NAME} PRIVATE ${ANET_OPENMP_TARGET_C} ${ANET_OPENMP_TARGET_CXX})
    endif()

    if (ANET_SGEMM)
        target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_SGEMM)

        list(APPEND ANET_CPU_SOURCES
                    anet-cpu/sgemm/sgemm.cpp
                    anet-cpu/sgemm/sgemm.h)
    endif()

    if (ANET_CPU_HBM)
        find_library(memkind memkind REQUIRED)

        message(STATUS "Using memkind for CPU HBM")

        target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_CPU_HBM)

        target_link_libraries(${ANET_CPU_NAME} PUBLIC memkind)
    endif()

    if (ANET_SYSTEM_ARCH STREQUAL "ARM")
        message(STATUS "ARM detected")
        list(APPEND ANET_CPU_SOURCES
            anet-cpu/arch/arm/quants.c
            anet-cpu/arch/arm/repack.cpp
            )

        # MSVC proper (not clang-cl) has no -mcpu/-march for ARM: features can only be
        # selected by probing the host at configure time and forwarding -D__ARM_FEATURE_*
        if (MSVC AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
            set(ANET_ARM_MSVC ON)
        else()
            set(ANET_ARM_MSVC OFF)
        endif()

        if (ANET_ARM_MSVC AND NOT ANET_NATIVE)
            message(FATAL_ERROR "MSVC on ARM requires ANET_NATIVE=ON, use clang for ANET_CPU_ARM_ARCH / ANET_CPU_ALL_VARIANTS")
        else()
            if (NOT ANET_ARM_MSVC)
                check_cxx_compiler_flag(-mfp16-format=ieee ANET_COMPILER_SUPPORTS_FP16_FORMAT_I3E)
                if (NOT "${ANET_COMPILER_SUPPORTS_FP16_FORMAT_I3E}" STREQUAL "")
                    list(APPEND ARCH_FLAGS -mfp16-format=ieee)
                endif()
            endif()

            if (ANET_NATIVE)
                # -mcpu=native does not always enable all the features in some compilers,
                # so we check for them manually and enable them if available

                # cl.exe cannot be queried this way: no /dev/null, and it rejects the flags.
                # ARM_NATIVE_FLAG stays empty for MSVC and is never appended below.
                if (NOT ANET_ARM_MSVC)
                    execute_process(
                        COMMAND ${CMAKE_C_COMPILER} -mcpu=native -E -v -
                        INPUT_FILE "/dev/null"
                        OUTPUT_QUIET
                        ERROR_VARIABLE ARM_MCPU
                        RESULT_VARIABLE ARM_MCPU_RESULT
                    )
                    if (NOT ARM_MCPU_RESULT)
                        string(REGEX MATCH "-mcpu=[^ ']+" ARM_MCPU_FLAG "${ARM_MCPU}")
                        string(REGEX MATCH "-march=[^ ']+" ARM_MARCH_FLAG "${ARM_MCPU}")

                        # on some old GCC we need to read -march=
                        if (ARM_MARCH_FLAG AND NOT "${ARM_MARCH_FLAG}" STREQUAL "-march=native")
                            set(ARM_NATIVE_FLAG "${ARM_MARCH_FLAG}")
                        elseif(ARM_MCPU_FLAG AND NOT "${ARM_MCPU_FLAG}" STREQUAL "-mcpu=native")
                            set(ARM_NATIVE_FLAG "${ARM_MCPU_FLAG}")
                        endif()
                    endif()

                    if ("${ARM_NATIVE_FLAG}" STREQUAL "")
                        set(ARM_NATIVE_FLAG -mcpu=native)
                        message(WARNING "ARM -march/-mcpu not found, -mcpu=native will be used")
                    else()
                        message(STATUS "ARM detected flags: ${ARM_NATIVE_FLAG}")
                    endif()
                endif()

                include(CheckCXXSourceRuns)

                macro(check_arm_feature tag feature code)
                    set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
                    if (ANET_ARM_MSVC)
                        set(ARM_PROBE_FLAG   "")
                        set(ARM_PROBE_NOFLAG "")
                    else()
                        set(ARM_PROBE_FLAG   "${ARM_NATIVE_FLAG}+${tag}")
                        set(ARM_PROBE_NOFLAG "${ARM_NATIVE_FLAG}+no${tag}")
                    endif()
                    set(CMAKE_REQUIRED_FLAGS "${ARM_PROBE_FLAG}")
                    check_cxx_source_runs("${code}" ANET_MACHINE_SUPPORTS_${tag})
                    if (ANET_MACHINE_SUPPORTS_${tag})
                        set(ARM_NATIVE_FLAG_FIX "${ARM_NATIVE_FLAG_FIX}+${tag}")
                        if (ANET_ARM_MSVC)
                            # forward runtime probing decisions for MSVC
                            list(APPEND ARCH_FLAGS "-D__ARM_FEATURE_${feature}=1")
                        endif()
                    else()
                        set(CMAKE_REQUIRED_FLAGS "${ARM_PROBE_NOFLAG}")
                        check_cxx_source_compiles("int main() { return 0; }" ANET_MACHINE_SUPPORTS_no${tag})
                        if (ANET_MACHINE_SUPPORTS_no${tag})
                            set(ARM_NATIVE_FLAG_FIX "${ARM_NATIVE_FLAG_FIX}+no${tag}")
                            list(APPEND ARCH_FLAGS -U__ARM_FEATURE_${feature})
                        endif()
                    endif()
                    set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
                endmacro()

                if (ANET_ARM_MSVC)
                    # drop volatile
                    check_arm_feature(dotprod DOTPROD     "#include <arm_neon.h>\nint main() { int8x16_t _a = vdupq_n_s8(0), _b = vdupq_n_s8(0); int32x4_t _s = vdupq_n_s32(0); _s = vdotq_s32(_s, _a, _b); return 0; }")
                    check_arm_feature(i8mm    MATMUL_INT8 "#include <arm_neon.h>\nint main() { int8x16_t _a = vdupq_n_s8(0), _b = vdupq_n_s8(0); int32x4_t _s = vdupq_n_s32(0); _s = vmmlaq_s32(_s, _a, _b); return 0; }")
                    check_arm_feature(sve     SVE         "#include <arm_sve.h>\nint main() { const svbool_t pg = svptrue_b8(); const svint8_t a = svdup_n_s8(0), b = svdup_n_s8(0); svint32_t s = svdup_n_s32(0); s = svdot_s32(s, a, b); (void) pg; (void) s; return 0; }")
                    # FMA is mandatory on ARMv8-A but MSVC never defines __ARM_FEATURE_FMA,
                    # so probe it like the others and forward the define
                    check_arm_feature(fma     FMA         "#include <arm_neon.h>\nint main() { float32x4_t _a = vdupq_n_f32(0), _b = vdupq_n_f32(0), _c = vdupq_n_f32(0); _a = vfmaq_f32(_a, _b, _c); return 0; }")
                else()
                    check_arm_feature(dotprod DOTPROD     "#include <arm_neon.h>\nint main() { int8x16_t _a, _b; volatile int32x4_t _s = vdotq_s32(_s, _a, _b); return 0; }")
                    check_arm_feature(i8mm    MATMUL_INT8 "#include <arm_neon.h>\nint main() { int8x16_t _a, _b; volatile int32x4_t _s = vmmlaq_s32(_s, _a, _b); return 0; }")
                    check_arm_feature(sve     SVE         "#include <arm_sve.h>\nint main()  { svfloat32_t _a, _b; volatile svfloat32_t _c = svadd_f32_z(svptrue_b8(), _a, _b); return 0; }")
                endif()
                check_arm_feature(sme     SME         "#include <arm_sme.h>\n__arm_locally_streaming int main() { __asm__ volatile(\"smstart; smstop;\"); return 0; }")

                if (NOT ANET_ARM_MSVC)
                    list(APPEND ARCH_FLAGS "${ARM_NATIVE_FLAG}${ARM_NATIVE_FLAG_FIX}")
                endif()
            else()
                if (ANET_CPU_ARM_ARCH)
                    list(APPEND ARCH_FLAGS -march=${ANET_CPU_ARM_ARCH})
                elseif(ANET_CPU_ALL_VARIANTS)
                    # Begin with the lowest baseline
                    set(ARM_MCPU "armv8-a")
                    set(ARCH_TAGS "")
                    set(ARCH_DEFINITIONS "")

                    # When a feature is selected, bump the MCPU to the first
                    # version that supported it
                    if (ANET_INTERNAL_DOTPROD)
                        set(ARM_MCPU "armv8.2-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+dotprod")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_DOTPROD)
                    endif()
                    if (ANET_INTERNAL_FP16_VECTOR_ARITHMETIC)
                        set(ARM_MCPU "armv8.2-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+fp16")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_FP16_VECTOR_ARITHMETIC)
                    endif()
                    if (ANET_INTERNAL_SVE)
                        set(ARM_MCPU "armv8.2-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+sve")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_SVE)
                    endif()
                    if (ANET_INTERNAL_MATMUL_INT8)
                        set(ARM_MCPU "armv8.6-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+i8mm")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_MATMUL_INT8)
                    endif()
                    if (ANET_INTERNAL_SVE2)
                        set(ARM_MCPU "armv8.6-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+sve2")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_SVE2)
                    endif()
                    if (ANET_INTERNAL_NOSVE)
                        set(ARCH_TAGS "${ARCH_TAGS}+nosve")
                    endif()
                    if (ANET_INTERNAL_SME)
                        set(ARM_MCPU "armv9.2-a")
                        set(ARCH_TAGS "${ARCH_TAGS}+sme")
                        list(APPEND ARCH_DEFINITIONS ANET_USE_SME)
                    endif()
                    list(APPEND ARCH_FLAGS "-march=${ARM_MCPU}${ARCH_TAGS}")
                    anet_add_cpu_backend_features(${ANET_CPU_NAME} arm ${ARCH_DEFINITIONS})
                endif()
            endif()

            message(STATUS "Checking for ARM features using flags:")
            foreach(flag IN LISTS ARCH_FLAGS)
                message(STATUS "  ${flag}")
            endforeach()

            include(CheckCXXSourceCompiles)
            set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
            string(REPLACE ";" " " ARCH_FLAGS_STR "${ARCH_FLAGS}")
            set(CMAKE_REQUIRED_FLAGS "${ARCH_FLAGS_STR}")
            foreach(feature DOTPROD SVE MATMUL_INT8 FMA FP16_VECTOR_ARITHMETIC SME)
                set(ARM_FEATURE "HAVE_${feature}")
                check_cxx_source_compiles(
                    "
                    #if !defined(__ARM_FEATURE_${feature})
                    #  error \"Feature ${feature} is not defined\"
                    #endif
                    int main() { return 0; }
                    "
                    ${ARM_FEATURE}
                )
            endforeach()
            set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "x86")
        message(STATUS "x86 detected")
        list(APPEND ANET_CPU_SOURCES
            anet-cpu/arch/x86/quants.c
            anet-cpu/arch/x86/repack.cpp
            )

        if (MSVC)
            # instruction set detection for MSVC only
            if (ANET_NATIVE)
                include(anet-cpu/cmake/FindSIMD.cmake)
            endif ()
            if (ANET_AVX512)
                list(APPEND ARCH_FLAGS /arch:AVX512)
                # /arch:AVX512 includes: __AVX512F__, __AVX512CD__, __AVX512BW__, __AVX512DQ__, and __AVX512VL__
                # MSVC has no compile-time flags enabling specific
                # AVX512 extensions, neither it defines the
                # macros corresponding to the extensions.
                # Do it manually.
                list(APPEND ARCH_DEFINITIONS ANET_AVX512)
                if (ANET_AVX512_VBMI)
                    list(APPEND ARCH_DEFINITIONS __AVX512VBMI__ ANET_AVX512_VBMI)
                    if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
                        list(APPEND ARCH_FLAGS -mavx512vbmi)
                    endif()
                endif()
                if (ANET_AVX512_VNNI)
                    list(APPEND ARCH_DEFINITIONS __AVX512VNNI__ ANET_AVX512_VNNI)
                    if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
                        list(APPEND ARCH_FLAGS -mavx512vnni)
                    endif()
                endif()
                if (ANET_AVX512_BF16)
                    list(APPEND ARCH_DEFINITIONS __AVX512BF16__ ANET_AVX512_BF16)
                    if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
                        list(APPEND ARCH_FLAGS -mavx512bf16)
                    endif()
                endif()
                if (ANET_AMX_TILE)
                    list(APPEND ARCH_DEFINITIONS __AMX_TILE__ ANET_AMX_TILE)
                endif()
                if (ANET_AMX_INT8)
                    list(APPEND ARCH_DEFINITIONS __AMX_INT8__ ANET_AMX_INT8)
                endif()
                if (ANET_AMX_BF16)
                    list(APPEND ARCH_DEFINITIONS __AMX_BF16__ ANET_AMX_BF16)
                endif()
            elseif (ANET_AVX2)
                list(APPEND ARCH_FLAGS /arch:AVX2)
                list(APPEND ARCH_DEFINITIONS ANET_AVX2 ANET_FMA ANET_F16C)
            elseif (ANET_AVX)
                list(APPEND ARCH_FLAGS /arch:AVX)
                list(APPEND ARCH_DEFINITIONS ANET_AVX)
            elseif (ANET_SSE42)
                list(APPEND ARCH_FLAGS /arch:SSE4.2)
                list(APPEND ARCH_DEFINITIONS ANET_SSE42)
            endif()
            if (ANET_AVX_VNNI)
                list(APPEND ARCH_DEFINITIONS __AVXVNNI__ ANET_AVX_VNNI)
            endif()
            if (ANET_BMI2)
                # MSVC does not define macro __BMI2__
                list(APPEND ARCH_DEFINITIONS __BMI2__ ANET_BMI2)
            endif()
        else ()
            if (ANET_NATIVE)
                list(APPEND ARCH_FLAGS -march=native)
            else ()
                if (ANET_SSE42)
                    list(APPEND ARCH_FLAGS -msse4.2)
                    list(APPEND ARCH_DEFINITIONS ANET_SSE42)
                endif()
                if (ANET_F16C)
                    list(APPEND ARCH_FLAGS -mf16c)
                    list(APPEND ARCH_DEFINITIONS ANET_F16C)
                endif()
                if (ANET_FMA)
                    list(APPEND ARCH_FLAGS -mfma)
                    list(APPEND ARCH_DEFINITIONS ANET_FMA)
                endif()
                if (ANET_BMI2)
                    list(APPEND ARCH_FLAGS -mbmi2)
                    list(APPEND ARCH_DEFINITIONS ANET_BMI2)
                endif()
                if (ANET_AVX)
                    list(APPEND ARCH_FLAGS -mavx)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX)
                endif()
                if (ANET_AVX2)
                    list(APPEND ARCH_FLAGS -mavx2)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX2)
                endif()
                if (ANET_AVX_VNNI)
                    list(APPEND ARCH_FLAGS -mavxvnni)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX_VNNI)
                endif()
                if (ANET_AVX512)
                    list(APPEND ARCH_FLAGS -mavx512f)
                    list(APPEND ARCH_FLAGS -mavx512cd)
                    list(APPEND ARCH_FLAGS -mavx512vl)
                    list(APPEND ARCH_FLAGS -mavx512dq)
                    list(APPEND ARCH_FLAGS -mavx512bw)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX512)
                endif()
                if (ANET_AVX512_VBMI)
                    list(APPEND ARCH_FLAGS -mavx512vbmi)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX512_VBMI)
                endif()
                if (ANET_AVX512_VNNI)
                    list(APPEND ARCH_FLAGS -mavx512vnni)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX512_VNNI)
                endif()
                if (ANET_AVX512_BF16)
                    list(APPEND ARCH_FLAGS -mavx512bf16)
                    list(APPEND ARCH_DEFINITIONS ANET_AVX512_BF16)
                endif()
                if (ANET_AMX_TILE)
                    list(APPEND ARCH_FLAGS -mamx-tile)
                    list(APPEND ARCH_DEFINITIONS ANET_AMX_TILE)
                endif()
                if (ANET_AMX_INT8)
                    list(APPEND ARCH_FLAGS -mamx-int8)
                    list(APPEND ARCH_DEFINITIONS ANET_AMX_INT8)
                endif()
                if (ANET_AMX_BF16)
                    list(APPEND ARCH_FLAGS -mamx-bf16)
                    list(APPEND ARCH_DEFINITIONS ANET_AMX_BF16)
                endif()
            endif()
        endif()

        if (ANET_BACKEND_DL)
            if (ANET_NATIVE)
                # the feature check relies on ARCH_DEFINITIONS, but it is not set with ANET_NATIVE
                message(FATAL_ERROR "ANET_NATIVE is not compatible with ANET_BACKEND_DL, consider using ANET_CPU_ALL_VARIANTS")
            endif()
            anet_add_cpu_backend_features(${ANET_CPU_NAME} x86 ${ARCH_DEFINITIONS})
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "PowerPC")
        message(STATUS "PowerPC detected")
        list(APPEND ANET_CPU_SOURCES anet-cpu/arch/powerpc/quants.c)
        if (ANET_NATIVE)
            if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64")
                file(READ "/proc/cpuinfo" POWER10_M)
            elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "powerpc")
                execute_process(COMMAND bash -c "prtconf |grep 'Implementation' | head -n 1" OUTPUT_VARIABLE POWER10_M)
            endif()

            string(TOUPPER "${POWER10_M}" POWER10_M_UPPER)
            string(REGEX MATCHALL "POWER *([0-9]+)" MATCHED_STRING "${POWER10_M_UPPER}")
            string(REGEX REPLACE "POWER *([0-9]+)" "\\1" EXTRACTED_NUMBER "${MATCHED_STRING}")

            if (EXTRACTED_NUMBER EQUAL 10 OR EXTRACTED_NUMBER EQUAL 11)
                list(APPEND ARCH_FLAGS -mcpu=power10)
            elseif (EXTRACTED_NUMBER EQUAL 9)
                list(APPEND ARCH_FLAGS -mcpu=power9)
            elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64le")
                list(APPEND ARCH_FLAGS -mcpu=powerpc64le -mtune=native)
            else()
                list(APPEND ARCH_FLAGS -mcpu=native -mtune=native -mpowerpc64)
            endif()
        elseif(ANET_CPU_ALL_VARIANTS)
            # Begin with the lowest baseline
            set(ARCH_DEFINITIONS "")

            # When a feature is selected, bump the MCPU to the first
            # version that supported it
            foreach(PVER RANGE 7 11)
                if(DEFINED ANET_INTERNAL_POWER${PVER})
                    set(POWERPC_MCPU "power${PVER}")
                    list(APPEND ARCH_DEFINITIONS ANET_USE_POWER${PVER})
                endif()
            endforeach()
            if (ANET_INTERNAL_VSX)
                list(APPEND ARCH_DEFINITIONS ANET_USE_VSX)
                list(APPEND ARCH_FLAGS -mvsx)
            endif()

            if (DEFINED POWERPC_MCPU)
                list(APPEND ARCH_FLAGS -mcpu=${POWERPC_MCPU})
            endif()
            anet_add_cpu_backend_features(${ANET_CPU_NAME} powerpc ${ARCH_DEFINITIONS})
        else()
            if (ANET_CPU_POWERPC_CPUTYPE)
                list(APPEND ARCH_FLAGS -mcpu=${ANET_CPU_POWERPC_CPUTYPE})
            endif()
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "loongarch64")
        message(STATUS "loongarch64 detected")
        list(APPEND ANET_CPU_SOURCES anet-cpu/arch/loongarch/quants.c)

        list(APPEND ARCH_FLAGS -march=loongarch64)
        if (ANET_LASX)
            list(APPEND ARCH_FLAGS -mlasx)
        endif()
        if (ANET_LSX)
            list(APPEND ARCH_FLAGS -mlsx)
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "riscv64")
        message(STATUS "riscv64 detected")
        list(APPEND ANET_CPU_SOURCES
            anet-cpu/arch/riscv/quants.c
            anet-cpu/arch/riscv/repack.cpp
            )
        if (ANET_CPU_RISCV64_SPACEMIT)
            include(anet-cpu/cmake/FindSMTIME.cmake)
            target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_CPU_RISCV64_SPACEMIT ${RISCV64_SPACEMIT_IME_SPEC})
            list(APPEND ANET_CPU_SOURCES
                anet-cpu/spacemit/ime.cpp
                anet-cpu/spacemit/ime.h
                anet-cpu/spacemit/spine_mem_pool.cpp
                anet-cpu/spacemit/spine_mem_pool.h
                anet-cpu/spacemit/repack.cpp
                anet-cpu/spacemit/repack.h
                anet-cpu/spacemit/ime_env.cpp
                anet-cpu/spacemit/ime_env.h
                anet-cpu/spacemit/ime_kernels.h
                anet-cpu/spacemit/rvv_kernels.cpp
                anet-cpu/spacemit/rvv_kernels.h
            )
            if (RISCV_BINUTILS_NEED_SPACEMIT_PREFIX)
                target_compile_definitions(${ANET_CPU_NAME} PRIVATE RISCV_BINUTILS_NEED_SPACEMIT_PREFIX)
            endif()
            if ("RISCV64_SPACEMIT_IME1" IN_LIST RISCV64_SPACEMIT_IME_SPEC)
                list(APPEND ANET_CPU_SOURCES anet-cpu/spacemit/ime1_kernels.cpp)
            endif()
            if ("RISCV64_SPACEMIT_IME2" IN_LIST RISCV64_SPACEMIT_IME_SPEC)
                list(APPEND ANET_CPU_SOURCES anet-cpu/spacemit/ime2_kernels.cpp)
            endif()
        endif()
        if(NOT ANET_CPU_ALL_VARIANTS)
            set(MARCH_STR "rv64gc")
            if (ANET_RVV)
                string(APPEND MARCH_STR "v")
            endif()

            if (ANET_RV_ZFH)
                string(APPEND MARCH_STR "_zfh")
            endif()

            if (ANET_XTHEADVECTOR)
                string(APPEND MARCH_STR "_xtheadvector")
            elseif (ANET_RVV)
                if (ANET_RV_ZVFH)
                    string(APPEND MARCH_STR "_zvfh")
                endif()
                if (ANET_RV_ZVFBFWMA)
                    string(APPEND MARCH_STR "_zvfbfwma")
                endif()
            endif()

            if (ANET_RV_ZICBOP)
                string(APPEND MARCH_STR "_zicbop")
            endif()
            if (ANET_RV_ZIHINTPAUSE)
                string(APPEND MARCH_STR "_zihintpause")
            endif()
            if (ANET_RV_ZBA)
                string(APPEND MARCH_STR "_zba")
            endif()
            if (ANET_CPU_RISCV64_SPACEMIT)
                # `xsmtvdotii' is only required for GCC >= 15.
                if (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND
                    CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
                    string(APPEND MARCH_STR "_xsmtvdotii")
                endif()
            endif()

            list(APPEND ARCH_FLAGS "-march=${MARCH_STR}" -mabi=lp64d)
        else()
            # Begin with the lowest baseline
            set(ARCH_DEFINITIONS "")

            if (ANET_INTERNAL_RVV)
                message(STATUS "RVV enabled")
                list(APPEND ARCH_DEFINITIONS ANET_USE_RVV)
                list(APPEND ARCH_FLAGS -march=rv64gc_v -mabi=lp64d)
            endif()

            anet_add_cpu_backend_features(${ANET_CPU_NAME} riscv ${ARCH_DEFINITIONS})
        endif()
    elseif (ANET_SYSTEM_ARCH STREQUAL "s390x")
        message(STATUS "s390x detected")
        list(APPEND ANET_CPU_SOURCES
            anet-cpu/arch/s390/quants.c
            anet-cpu/arch/s390/repack.cpp
            )

        # for native compilation
        if (ANET_NATIVE)
            # check machine level to determine target
            file(READ "/proc/cpuinfo" CPUINFO_CONTENTS)
            string(REGEX REPLACE "machine[ \t\r\n]*=[ \t\r\n]*([0-9]+)" "\\1" S390X_M ${CPUINFO_CONTENTS})

            # TODO: Separation to determine activation of VX/VXE/VXE2
            if (${S390X_M} MATCHES "8561|8562")
                message(STATUS "z15 target")
                list(APPEND ARCH_FLAGS -march=z15)
            elseif (${S390X_M} MATCHES "3931")
                message(STATUS "z16 target")
                list(APPEND ARCH_FLAGS -march=z16)
            elseif (${S390X_M} MATCHES "9175|9176")
                # NOTE: Only available from GCC 15.1.0 onwards. Any z17 machine with compile issues must first verify their GCC version.
                #       binutils must also be updated to the latest for the -march=z17 flag to work. Otherwise, use -march=arch15.
                message(STATUS "z17 target")
                list(APPEND ARCH_FLAGS -march=arch15)
            else()
                message(STATUS "Unknown target")
                message(WARNING "Unknown target. If you are compiling for z14 and earlier, you might have to add -DANET_VXE=OFF.")
                list(APPEND ARCH_FLAGS -march=native -mtune=native)
            endif()
        # for cross-compilation
        elseif(ANET_CPU_ALL_VARIANTS)
            # range through IBM z15 to z17
            # NOTE: update when a new hardware level is released
            foreach (ZHW RANGE 15 17)
                if(DEFINED ANET_INTERNAL_Z${ZHW})
                    message(STATUS "z${ZHW} cross-compile target")
                    if (ZHW EQUAL 17)
                        # z17 is an alias of arch15, use the arch level for wider toolchain support
                        list(APPEND ARCH_FLAGS -march=arch15)
                    else()
                        list(APPEND ARCH_FLAGS -march=z${ZHW})
                    endif()
                endif()
            endforeach()
        endif()

        if (ANET_VXE OR ANET_INTERNAL_VXE2)
            message(STATUS "VXE2 enabled")
            list(APPEND ARCH_FLAGS -mvx -mzvector)
            list(APPEND ARCH_DEFINITIONS ANET_USE_VXE2)
        endif()

        if (ANET_INTERNAL_NNPA)
            message(STATUS "NNPA enabled")
            list(APPEND ARCH_DEFINITIONS ANET_USE_NNPA)
        endif()

        anet_add_cpu_backend_features(${ANET_CPU_NAME} s390 ${ARCH_DEFINITIONS})
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "wasm")
        message(STATUS "Wasm detected")
        list (APPEND ANET_CPU_SOURCES anet-cpu/arch/wasm/quants.c)
    else()
        message(WARNING "Unknown CPU architecture. Falling back to generic implementations.")
        list(APPEND ARCH_FLAGS -DANET_CPU_GENERIC)
    endif()

    if (ANET_CPU_REPACK)
        target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_CPU_REPACK)
    endif()

    if (ANET_CPU_KLEIDIAI)
        # the library requires at least cmake 3.16
        if (CMAKE_VERSION VERSION_LESS 3.16)
            message(FATAL_ERROR "ANET_CPU_KLEIDIAI requires CMake >= 3.16")
        endif()

        set(ANET_CPU_KLEIDIAI_AARCH64 OFF)
        if (ANET_SYSTEM_ARCH STREQUAL "ARM" AND
            (APPLE OR WIN32 OR CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android|OHOS)$") AND
            (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64|arm64-v8a)$" OR
             CMAKE_OSX_ARCHITECTURES MATCHES "arm64" OR
             CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64" OR
             CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a"))
            set(ANET_CPU_KLEIDIAI_AARCH64 ON)
        endif()
        if (NOT ANET_CPU_KLEIDIAI_AARCH64)
            message(FATAL_ERROR "ANET_CPU_KLEIDIAI requires a Linux, Android, Apple, or Windows AArch64/arm64 target")
        endif()

        message(STATUS "Using KleidiAI optimized kernels if applicable")

        # Fetch KleidiAI sources:
        include(FetchContent)
        set(KLEIDIAI_COMMIT_TAG "v1.32.0")
        set(KLEIDIAI_DOWNLOAD_URL "https://github.com/ARM-software/kleidiai/releases/download/${KLEIDIAI_COMMIT_TAG}/kleidiai-${KLEIDIAI_COMMIT_TAG}-src.tar.gz")
        set(KLEIDIAI_RELEASE_ARCHIVE_MD5  "05f1953428ffe8e8c7f585dc6d508887")

        set(KLEIDIAI_FETCH_ARGS
            URL ${KLEIDIAI_DOWNLOAD_URL}
            URL_HASH MD5=${KLEIDIAI_RELEASE_ARCHIVE_MD5}
        )
        if (CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            list(APPEND KLEIDIAI_FETCH_ARGS DOWNLOAD_EXTRACT_TIMESTAMP NEW)
        endif()

        FetchContent_Declare(kleidiai
            ${KLEIDIAI_FETCH_ARGS}
        )

        # Disable tests and benchmark building
        set(KLEIDIAI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(KLEIDIAI_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)

        # Use the Populate/add_subdirectory flow for compatibility with CMake 3.16.
        FetchContent_GetProperties(kleidiai
            SOURCE_DIR KLEIDIAI_SRC
            BINARY_DIR KLEIDIAI_BIN
            POPULATED KLEIDIAI_POPULATED
        )
        if (NOT KLEIDIAI_POPULATED)
            FetchContent_Populate(kleidiai)
            FetchContent_GetProperties(kleidiai
                SOURCE_DIR KLEIDIAI_SRC
                BINARY_DIR KLEIDIAI_BIN
            )
        endif()

        if (NOT TARGET kleidiai)
            add_subdirectory(
                "${CMAKE_CURRENT_SOURCE_DIR}/anet-cpu/kleidiai"
                "${CMAKE_CURRENT_BINARY_DIR}/kleidiai-wrapper"
                EXCLUDE_FROM_ALL
            )
            if (NOT CMAKE_SKIP_INSTALL_RULES AND
                (NOT DEFINED BUILD_SHARED_LIBS OR NOT BUILD_SHARED_LIBS))
                install(TARGETS kleidiai ARCHIVE)
            endif()
        endif()

        if (NOT TARGET kleidiai)
            message(FATAL_ERROR "KleidiAI target was not created")
        endif()

        set_target_properties(kleidiai PROPERTIES POSITION_INDEPENDENT_CODE ON)

        target_link_libraries(${ANET_CPU_NAME} PRIVATE kleidiai)

        target_compile_definitions(${ANET_CPU_NAME} PRIVATE ANET_USE_CPU_KLEIDIAI)

        list(APPEND ANET_CPU_SOURCES
            anet-cpu/kleidiai/kleidiai.cpp
            anet-cpu/kleidiai/kernels.cpp
            anet-cpu/kleidiai/kleidiai.h
            anet-cpu/kleidiai/kernels.h
            )
    endif()

    message(STATUS "Adding CPU backend variant ${ANET_CPU_NAME}: ${ARCH_FLAGS} ${ARCH_DEFINITIONS}")
    target_sources(${ANET_CPU_NAME} PRIVATE ${ANET_CPU_SOURCES})
    target_compile_options(${ANET_CPU_NAME} PRIVATE ${ARCH_FLAGS})
    target_compile_definitions(${ANET_CPU_NAME} PRIVATE ${ARCH_DEFINITIONS})

    if (EMSCRIPTEN)
        set_target_properties(${ANET_CPU_NAME} PROPERTIES COMPILE_FLAGS "-msimd128")
    endif()

  if (CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
      # The compiler automatically enables "-ffast-math" which can cause NaNs in tests due to "-fassociative-math"
      target_compile_options(${ANET_CPU_NAME} PRIVATE "$<$<OR:$<COMPILE_LANG_AND_ID:C,IntelLLVM>,$<COMPILE_LANG_AND_ID:CXX,IntelLLVM>>:$<$<BOOL:${WIN32}>:/clang:>-fno-associative-math>")
  endif()

endfunction()
