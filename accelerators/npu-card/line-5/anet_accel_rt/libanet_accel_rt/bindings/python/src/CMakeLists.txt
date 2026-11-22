# =============================================================================
# pyanet_accel_rt — pybind11 extension module for AnetAccelRT Python bindings
# =============================================================================
#
# ---- Build Flows ------------------------------------------------------------
#
# 1. Native install (zero args — CMake auto-detects pybind11):
#       pip install .
#
# 2. Native wheel with pre-built libanet_accel_rt:
#       CMAKE_ARGS="-DLIBANET_ACCEL_RT_PATH=/path/to/libanet_accel_rt.so \
#                    -DANET_ACCEL_RT_INCLUDE_DIR=/path/to/include" \
#           pip wheel . -w dist/
#
# 3. Cross-compile (e.g. x86_64 host -> aarch64 target):
#       CMAKE_ARGS="-DCMAKE_TOOLCHAIN_FILE=/path/to/toolchain.cmake \
#                    -DLIBANET_ACCEL_RT_PATH=/path/to/libanet_accel_rt.so \
#                    -DANET_ACCEL_RT_INCLUDE_DIR=/path/to/include" \
#           pip wheel . -w dist/ --no-build-isolation \
#               -C wheel.tags=cp310-cp310-linux_aarch64
#
# 4. Debug build:
#       SKBUILD_CMAKE_BUILD_TYPE=Debug pip install .
#
# =============================================================================

cmake_minimum_required(VERSION 3.15)

project(pyanet_accel_rt)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.9")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# TODO HRT-19340: Remove setup.py fallback once meta-anet_accel kirkstone migrates to pyproject.toml
if(NOT SKBUILD)
    message(WARNING
        "Building without scikit-build-core. This is supported for legacy setup.py builds.\n"
        "Preferred method: pip install .  (from the platform/ directory)")
endif()

set(ANET_ACCEL_RT_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../anet_accel_rt/")

# Version: scikit-build-core sets SKBUILD_PROJECT_VERSION; setup.py passes -DANET_ACCEL_RT_VERSION=x.y.z
# TODO HRT-19340: Remove ANET_ACCEL_RT_VERSION fallback once setup.py is removed
if(SKBUILD)
    string(REPLACE "." ";" _VER "${SKBUILD_PROJECT_VERSION}")
elseif(ANET_ACCEL_RT_VERSION)
    message(STATUS "Using ANET_ACCEL_RT_VERSION from command line: ${ANET_ACCEL_RT_VERSION}")
    string(REPLACE "." ";" _VER "${ANET_ACCEL_RT_VERSION}")
else()
    message(FATAL_ERROR "ANET_ACCEL_RT_VERSION is not set. Pass -DANET_ACCEL_RT_VERSION=x.y.z or build via pip install .")
endif()
list(GET _VER 0 ANET_ACCEL_RT_MAJOR_VERSION)
list(GET _VER 1 ANET_ACCEL_RT_MINOR_VERSION)
list(GET _VER 2 ANET_ACCEL_RT_REVISION_VERSION)

option(LIBANET_ACCEL_RT_PATH "Path to pre-built libanet_accel_rt" "")
option(ANET_ACCEL_RT_INCLUDE_DIR "Path to libanet_accel_rt headers" "")

if(SKBUILD)
    # Auto-detect pybind11 (see top-of-file docs).
    # Only needed for cross-compilation with --no-build-isolation, where the
    # toolchain's CMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY prevents find_package
    # from searching host paths. Native builds (including Windows) use build
    # isolation, so find_package finds pybind11 from the isolated env directly.
    if(NOT pybind11_DIR AND CMAKE_CROSSCOMPILING)
        execute_process(
            COMMAND python3 -m pybind11 --cmakedir
            OUTPUT_VARIABLE pybind11_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _pybind11_detect_result
        )
        if(NOT _pybind11_detect_result EQUAL 0)
            message(FATAL_ERROR
                "Could not auto-detect pybind11. Make sure pybind11 is installed:\n"
                "  pip install \"pybind11>=2.13.6,<3\"")
        endif()
    endif()

    # Guard: cross-compile + build isolation is unsupported (host pyconfig.h mismatch).
    if(CMAKE_CROSSCOMPILING AND pybind11_DIR MATCHES "/pip-build-env-")
        message(FATAL_ERROR
            "Cross-compilation with pip build isolation is not supported.\n"
            "Use --no-build-isolation and ensure pybind11 and scikit-build-core\n"
            "are installed in your environment:\n"
            "  pip wheel . --no-build-isolation -C wheel.tags=<cpXY-cpXY-linux_ARCH>\n"
            "See install.rst for details.\n"
            "(pybind11 was found in pip's isolated env: ${pybind11_DIR})")
    endif()

    find_package(pybind11 CONFIG REQUIRED)
else()
    # Legacy setup.py builds: pybind11 is fetched via FetchContent (downloaded
    # and built from source). This path is not used by scikit-build-core builds.
    # TODO HRT-20362: Remove this path once setup.py is fully retired.
    set(ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS "${ANET_ACCEL_RT_COMMON_DIR}/cmake/external/")
    set(ANET_ACCEL_EXTERNAL_DIR "${ANET_ACCEL_RT_COMMON_DIR}/external")
    include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/pybind11.cmake)
endif()
include_directories(${ANET_ACCEL_RT_COMMON_DIR})

# Override .so suffix for cross-compilation — pybind11 uses host arch otherwise.
# See top-of-file docs for full explanation and upstream issue links.
if(UNIX AND CMAKE_CROSSCOMPILING)
    if(NOT PYBIND11_PYTHON_VERSION MATCHES "^([0-9]+)\\.([0-9]+)$")
        message(FATAL_ERROR "Cross-compile requires -DPYBIND11_PYTHON_VERSION=X.Y (got '${PYBIND11_PYTHON_VERSION}')")
    endif()
    set(_python_version_tag "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
    set(PYTHON_MODULE_EXTENSION ".cpython-${_python_version_tag}-${CMAKE_SYSTEM_PROCESSOR}-linux-gnu.so")
    message(STATUS "Cross-compiling: run pip with -C wheel.tags=cp${_python_version_tag}-cp${_python_version_tag}-linux_${CMAKE_SYSTEM_PROCESSOR}")
endif()

pybind11_add_module(_pyanet_accel_rt
    pyanet_accel_rt.cpp
    device_api.cpp
    vdevice_api.cpp
    infer_model_api.cpp
    network_group_api.cpp
    hef_api.cpp
    vstream_api.cpp
    quantization_api.cpp
    session_api.cpp

    llm_api.cpp
    vlm_api.cpp
    speech2text_api.cpp
)

set_target_properties(_pyanet_accel_rt PROPERTIES
    CXX_STANDARD              17
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    C_VISIBILITY_PRESET       hidden
    CXX_VISIBILITY_PRESET     hidden
)
if(LIBANET_ACCEL_RT_PATH AND ANET_ACCEL_RT_INCLUDE_DIR)
    message(STATUS "Will link against given libanet_accel_rt: ${LIBANET_ACCEL_RT_PATH}")
    message(STATUS "Will include given include dir:     ${ANET_ACCEL_RT_INCLUDE_DIR}")

    target_link_libraries(_pyanet_accel_rt PRIVATE ${LIBANET_ACCEL_RT_PATH})
    include_directories(${ANET_ACCEL_RT_INCLUDE_DIR})
    target_compile_definitions(
        _pyanet_accel_rt
        PUBLIC
        ANET_ACCEL_RT_MAJOR_VERSION=${ANET_ACCEL_RT_MAJOR_VERSION}
        ANET_ACCEL_RT_MINOR_VERSION=${ANET_ACCEL_RT_MINOR_VERSION}
        ANET_ACCEL_RT_REVISION_VERSION=${ANET_ACCEL_RT_REVISION_VERSION}
    )
    set_target_properties(
        _pyanet_accel_rt
        PROPERTIES
        INSTALL_RPATH "${LIBANET_ACCEL_RT_PATH}"
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
elseif(LIBANET_ACCEL_RT_PATH OR ANET_ACCEL_RT_INCLUDE_DIR)
    message(FATAL_ERROR "Both LIBANET_ACCEL_RT_PATH and ANET_ACCEL_RT_INCLUDE_DIR must be defined or none of them. LIBANET_ACCEL_RT_PATH: '${LIBANET_ACCEL_RT_PATH}', ANET_ACCEL_RT_INCLUDE_DIR: '${ANET_ACCEL_RT_INCLUDE_DIR}'")
else()
    find_package(AnetAccelRT ${ANET_ACCEL_RT_MAJOR_VERSION}.${ANET_ACCEL_RT_MINOR_VERSION}.${ANET_ACCEL_RT_REVISION_VERSION} EXACT REQUIRED)
    target_link_libraries(_pyanet_accel_rt PRIVATE AnetAccelRT::libanet_accel_rt)
endif()

if(WIN32)
    target_link_libraries(_pyanet_accel_rt PRIVATE Ws2_32)
    target_compile_options(_pyanet_accel_rt PRIVATE
        /DWIN32_LEAN_AND_MEAN
        /wd4201                     # Anonymous union/struct
        /wd4251                     # C++ ABI with STL
    )
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL Android)
    # TODO: HRT-14770 fix android build
    target_link_libraries(_pyanet_accel_rt PRIVATE rt)
endif()

# pybind11 MODULE targets install via LIBRARY on all platforms (.so and .pyd)
install(TARGETS _pyanet_accel_rt
    LIBRARY DESTINATION anet_accel_platform/pyanet_accel_rt
)
