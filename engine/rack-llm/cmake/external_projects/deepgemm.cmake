include(FetchContent)

# If DEEPGEMM_SRC_DIR is set, DeepGEMM is built from that directory
# instead of downloading.
# It can be set as an environment variable or passed as a cmake argument.
# The environment variable takes precedence.
if (DEFINED ENV{DEEPGEMM_SRC_DIR})
  set(DEEPGEMM_SRC_DIR $ENV{DEEPGEMM_SRC_DIR})
endif()

# The pinned tree sets deepgemm_SOURCE_DIR directly (no FetchContent): running
# DeepGEMM's top-level CMakeLists.txt is something AnetRackLlm must not do.
if(DEEPGEMM_SRC_DIR)
  # cmake_path(ABSOLUTE_PATH <var> ...) reads the path from <var>; NORMALIZE is a
  # flag (no trailing path argument). Resolve relative paths against AnetRackLlm root.
  set(_deepgemm_user_src "${DEEPGEMM_SRC_DIR}")
  cmake_path(ABSOLUTE_PATH _deepgemm_user_src
    BASE_DIRECTORY "${CMAKE_SOURCE_DIR}"
    NORMALIZE)
  set(DEEPGEMM_SRC_DIR "${_deepgemm_user_src}")
  if(NOT IS_DIRECTORY "${DEEPGEMM_SRC_DIR}")
    message(FATAL_ERROR
      "DEEPGEMM_SRC_DIR is not an existing directory: '${DEEPGEMM_SRC_DIR}'")
  endif()
  set(deepgemm_SOURCE_DIR "${DEEPGEMM_SRC_DIR}")
  # DeepGEMM's own layout keeps its CUTLASS and DeepJIT submodules here.
  set(DEEPGEMM_SUBMODULES_DIR "${deepgemm_SOURCE_DIR}/third-party")
  message(STATUS "DeepGEMM using local DEEPGEMM_SRC_DIR: ${deepgemm_SOURCE_DIR}")
else()
  message(FATAL_ERROR "DEEPGEMM_SRC_DIR is not set: the build never downloads; engine/rack-llm/scripts/build-rack-llm passes the source pinned in externals.lock")
endif()

# DeepGEMM requires CUDA 12.3+ for SM90, 12.9+ for SM100,
# and 12.8+ for SM120 / SM12x. CUDA 13+ can use the family-specific SM12x
# arch; CUDA 12.x builds the arch-specific SM120/SM121 variants.
set(DEEPGEMM_SUPPORT_ARCHS)
if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.3)
  list(APPEND DEEPGEMM_SUPPORT_ARCHS "9.0a")
endif()
if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.8)
  if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.9)
    list(APPEND DEEPGEMM_SUPPORT_ARCHS "10.0f")
    if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 13.4)
      list(APPEND DEEPGEMM_SUPPORT_ARCHS "10.7f")
    endif()
  else()
    list(APPEND DEEPGEMM_SUPPORT_ARCHS "10.0a")
  endif()
  if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 13.0)
    list(APPEND DEEPGEMM_SUPPORT_ARCHS "12.0f")
  else()
    list(APPEND DEEPGEMM_SUPPORT_ARCHS "12.0a" "12.1a")
  endif()
endif()

cuda_archs_loose_intersection(DEEPGEMM_ARCHS
  "${DEEPGEMM_SUPPORT_ARCHS}" "${CUDA_ARCHS}")

if(DEEPGEMM_ARCHS)
  message(STATUS "DeepGEMM CUDA architectures: ${DEEPGEMM_ARCHS}")

  # DeepGEMM integration notes
  # --------------------------
  # We vendor DeepGEMM into anet_rack_llm/externals/deep_gemm/ and bundle:
  #   - deep_gemm/_C.py (Python shim over torch.ops.deep_gemm)
  #   - deep_gemm/_C_extension.abi3.so (single limited-API extension)
  # The build is delegated to tools/build_deepgemm_C.py (setup.py build_ext).
  #
  # TODO: AOT-compile DeepGEMM's CUDA kernels instead of runtime JIT to drop
  # the bundled CUTLASS/CCCL headers and the CUDA-toolkit-at-runtime
  # requirement.

  message(STATUS "DeepGEMM extension will be built with: ${Python_EXECUTABLE}")

  # add_custom_command does no implicit header scanning; glob explicitly so
  # header-only edits in DeepGEMM/cutlass/deep_jit re-trigger the rebuild.
  file(GLOB_RECURSE _dg_headers
    "${deepgemm_SOURCE_DIR}/csrc/*.h"
    "${deepgemm_SOURCE_DIR}/csrc/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.h"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.cuh"
    "${DEEPGEMM_SUBMODULES_DIR}/deep_jit/include/*.h"
    "${DEEPGEMM_SUBMODULES_DIR}/deep_jit/include/*.hpp")

  set(_dg_dir "${CMAKE_CURRENT_BINARY_DIR}/deepgemm_C")
  set(_dg_marker "${_dg_dir}/.built")
  add_custom_command(
    OUTPUT "${_dg_marker}"
    COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}" "${_dg_dir}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_dg_marker}"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}/csrc/python_api.cpp"
            "${deepgemm_SOURCE_DIR}/deep_gemm/_C.py"
            "${deepgemm_SOURCE_DIR}/setup.py"
            ${_dg_headers}
    COMMENT "Building DeepGEMM _C_extension (abi3)"
    VERBATIM)
  add_custom_target(_deep_gemm_C ALL DEPENDS "${_dg_marker}")

  install(DIRECTORY "${_dg_dir}/"
    DESTINATION anet_rack_llm/externals/deep_gemm
    COMPONENT _deep_gemm_C
    FILES_MATCHING
      PATTERN "_C.py"
      PATTERN "_C_extension*.so")

  # Vendor DeepGEMM Python package files
  install(FILES
    "${deepgemm_SOURCE_DIR}/deep_gemm/__init__.py"
    "${deepgemm_SOURCE_DIR}/deep_gemm/locality_domain.py"
    DESTINATION anet_rack_llm/externals/deep_gemm
    COMPONENT _deep_gemm_C)

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/utils/"
    DESTINATION anet_rack_llm/externals/deep_gemm/utils
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/testing/"
    DESTINATION anet_rack_llm/externals/deep_gemm/testing
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/legacy/"
    DESTINATION anet_rack_llm/externals/deep_gemm/legacy
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/mega/"
    DESTINATION anet_rack_llm/externals/deep_gemm/mega
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  # Generate envs.py (normally generated by DeepGEMM's setup.py build step)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    "# Pre-installed environment variables\npersistent_envs = dict()\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    DESTINATION anet_rack_llm/externals/deep_gemm
    RENAME envs.py
    COMPONENT _deep_gemm_C)

  # Install include files needed for JIT compilation at runtime.
  # The JIT compiler finds these relative to the package directory.

  # DeepGEMM's own CUDA headers
  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/include/"
    DESTINATION anet_rack_llm/externals/deep_gemm/include
    COMPONENT _deep_gemm_C)

  # CUTLASS and CuTe headers (bundled for JIT, separate from AnetRackLlm's CUTLASS)
  install(DIRECTORY "${DEEPGEMM_SUBMODULES_DIR}/cutlass/include/"
    DESTINATION anet_rack_llm/externals/deep_gemm/include
    COMPONENT _deep_gemm_C)

else()
  message(STATUS "DeepGEMM will not compile: "
    "unsupported CUDA architecture ${CUDA_ARCHS}")
  # Create empty target so setup.py doesn't fail on unsupported systems
  add_custom_target(_deep_gemm_C)
endif()
