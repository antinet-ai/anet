# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# anet_npu_lm_xrt_win.cmake — XRT and aiebu locations for the Windows engine build.
#
# The default layout is the one AnetNpuLm's own Windows build uses
# (src/CMakeLists.txt) and that .github/script/ci/setup_windows_deps.ps1 creates:
#   <ANET_NPU_LM_WIN_DEPS_ROOT>/XRT/src/runtime_src/core/include   XRT headers
#   <ANET_NPU_LM_WIN_DEPS_ROOT>/xrtNPUfromDLL/xrt_coreutil.lib      import lib of the driver's DLL
# Override the root with -DANET_NPU_LM_WIN_DEPS_ROOT=<dir>, or each path with
# -DXRT_INCLUDE_DIR=<dir> -DXRT_LIB_DIR=<dir>.
#
# aiebu_static.lib is the copy AnetNpuLm ships in src/lib/xrt/.
#
# Boost headers: XRT's xrt/detail/any.h picks boost::any over std::any when
# __cplusplus reads below 201703L, and MSVC reports 199711L unless given
# /Zc:__cplusplus. The engines build like anet_npu_lm (no /Zc:__cplusplus), so they need
# boost/any.hpp; nothing links a Boost library. Same lookup as src/CMakeLists.txt.
#
# Exposes: XRT_INCLUDE_DIR, XRT_LIB_DIR, ANET_NPU_LM_AIEBU_LIB_DIR, ANET_NPU_LM_BOOST_INCLUDE_DIR.
# Set ANET_NPU_LM_XRT_WIN_XRT_ONLY to ON before the include() for the XRT paths alone:
# no aiebu or Boost-header check (the aie2p-launchlib projects use neither).

include_guard(GLOBAL)

set(ANET_NPU_LM_WIN_DEPS_ROOT "C:/dev" CACHE PATH "Root of the Windows XRT dependency layout")
set(XRT_INCLUDE_DIR "${ANET_NPU_LM_WIN_DEPS_ROOT}/XRT/src/runtime_src/core/include" CACHE PATH "Where XRT headers live")
set(XRT_LIB_DIR     "${ANET_NPU_LM_WIN_DEPS_ROOT}/xrtNPUfromDLL"                    CACHE PATH "Where XRT libs live")
get_filename_component(ANET_NPU_LM_AIEBU_LIB_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../src/lib/xrt" ABSOLUTE)

if(NOT EXISTS "${XRT_INCLUDE_DIR}/xrt/xrt_bo.h" OR NOT EXISTS "${XRT_LIB_DIR}/xrt_coreutil.lib")
    message(FATAL_ERROR
        "XRT not found (XRT_INCLUDE_DIR=${XRT_INCLUDE_DIR}, XRT_LIB_DIR=${XRT_LIB_DIR}). "
        "Run AnetNpuLm's .github/script/ci/setup_windows_deps.ps1, or pass "
        "-DANET_NPU_LM_WIN_DEPS_ROOT=<dir> or -DXRT_INCLUDE_DIR=<dir> -DXRT_LIB_DIR=<dir>.")
endif()
if(ANET_NPU_LM_XRT_WIN_XRT_ONLY)
    return()
endif()
if(NOT EXISTS "${ANET_NPU_LM_AIEBU_LIB_DIR}/aiebu_static.lib")
    message(FATAL_ERROR "aiebu_static.lib not found in ${ANET_NPU_LM_AIEBU_LIB_DIR} (AnetNpuLm's src/lib/xrt/).")
endif()
find_path(ANET_NPU_LM_BOOST_INCLUDE_DIR NAMES boost/any.hpp
    HINTS "${ANET_NPU_LM_WIN_DEPS_ROOT}/boost_1_88_0" "$ENV{CONDA_PREFIX}/Library/include")
if(NOT ANET_NPU_LM_BOOST_INCLUDE_DIR)
    message(FATAL_ERROR "boost/any.hpp not found (needed by XRT's headers under MSVC). "
                        "Run setup_windows_deps.ps1, or pass -DANET_NPU_LM_BOOST_INCLUDE_DIR=<boost headers>.")
endif()
