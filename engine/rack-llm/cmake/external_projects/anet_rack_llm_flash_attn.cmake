# AnetRackLlm flash attention requires ANET_RACK_LLM_GPU_ARCHES to contain the set of target
# arches in the CMake syntax (75-real, 89-virtual, etc), since we clear the
# arches in the CUDA case (and instead set the gencodes on a per file basis)
# we need to manually set ANET_RACK_LLM_GPU_ARCHES here.
if(ANET_RACK_LLM_GPU_LANG STREQUAL "CUDA")
  foreach(_ARCH ${CUDA_ARCHS})
    string(REPLACE "." "" _ARCH "${_ARCH}")
    list(APPEND ANET_RACK_LLM_GPU_ARCHES "${_ARCH}-real")
  endforeach()
endif()

#
# Build AnetRackLlm flash attention from source
#
# IMPORTANT: This has to be the last thing we do, because anet_rack_llm-flash-attn uses the same macros/functions as AnetRackLlm.
# Because functions all belong to the global scope, anet_rack_llm-flash-attn's functions overwrite AnetRackLlms.
# They should be identical but if they aren't, this is a massive footgun.
#
# The anet_rack_llm-flash-attn install rules are nested under anet_rack_llm to make sure the library gets installed in the correct place.
# To only install anet_rack_llm-flash-attn, use --component _vllm_fa2_C (for FA2), --component _vllm_fa3_C (for FA3),
# or --component _anet_rack_llm_fa4_cutedsl_C (for FA4 CuteDSL Python files).
# If no component is specified, anet_rack_llm-flash-attn is still installed.

# If ANET_RACK_LLM_FLASH_ATTN_SRC_DIR is set, anet_rack_llm-flash-attn is installed from that directory instead of downloading.
# This is to enable local development of anet_rack_llm-flash-attn within AnetRackLlm.
# It can be set as an environment variable or passed as a cmake argument.
# The environment variable takes precedence.
if (DEFINED ENV{ANET_RACK_LLM_FLASH_ATTN_SRC_DIR})
  set(ANET_RACK_LLM_FLASH_ATTN_SRC_DIR $ENV{ANET_RACK_LLM_FLASH_ATTN_SRC_DIR})
endif()

if(ANET_RACK_LLM_FLASH_ATTN_SRC_DIR)
  FetchContent_Declare(
          anet_rack_llm-flash-attn SOURCE_DIR
          ${ANET_RACK_LLM_FLASH_ATTN_SRC_DIR}
          BINARY_DIR ${CMAKE_BINARY_DIR}/anet_rack_llm-flash-attn
  )
else()
  message(FATAL_ERROR "ANET_RACK_LLM_FLASH_ATTN_SRC_DIR is not set: the build never downloads; engine/rack-llm/scripts/build-rack-llm passes the source pinned in third-party.lock")
endif()

# Make sure anet_rack_llm-flash-attn install rules are nested under anet_rack_llm/
# ALL_COMPONENTS ensures the save/modify/restore runs exactly once regardless
# of how many components are being installed, avoiding double-append of /anet_rack_llm/.
install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY FALSE)" ALL_COMPONENTS)
install(CODE "set(OLD_CMAKE_INSTALL_PREFIX \"\${CMAKE_INSTALL_PREFIX}\")" ALL_COMPONENTS)
install(CODE "set(CMAKE_INSTALL_PREFIX \"\${CMAKE_INSTALL_PREFIX}/anet_rack_llm/\")" ALL_COMPONENTS)

# The attention kernel tree reads these variable names of its own; they are
# its interface and stay byte-for-byte (names.json).
set(VLLM_GPU_LANG "${ANET_RACK_LLM_GPU_LANG}")
set(VLLM_TARGET_DEVICE "${ANET_RACK_LLM_TARGET_DEVICE}")
set(VLLM_PYTHON_PATH "${ANET_RACK_LLM_PYTHON_PATH}")
set(VLLM_GPU_ARCHES "${ANET_RACK_LLM_GPU_ARCHES}")

FetchContent_MakeAvailable(anet_rack_llm-flash-attn)
message(STATUS "anet_rack_llm-flash-attn is available at ${anet_rack_llm-flash-attn_SOURCE_DIR}")

# Restore the install prefix after FA's install rules
install(CODE "set(CMAKE_INSTALL_PREFIX \"\${OLD_CMAKE_INSTALL_PREFIX}\")" ALL_COMPONENTS)
install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY TRUE)" ALL_COMPONENTS)

# Install shared Python files for both FA2 and FA3 components
foreach(_FA_COMPONENT _vllm_fa2_C _vllm_fa3_C)
  # Ensure the anet_rack_llm/vllm_flash_attn directory exists before installation
  install(CODE "file(MAKE_DIRECTORY \"\${CMAKE_INSTALL_PREFIX}/anet_rack_llm/vllm_flash_attn\")"
    COMPONENT ${_FA_COMPONENT})

  # Copy vllm_flash_attn python files (except __init__.py and flash_attn_interface.py
  # which are source-controlled in anet_rack_llm)
  install(
    DIRECTORY ${anet_rack_llm-flash-attn_SOURCE_DIR}/vllm_flash_attn/
    DESTINATION anet_rack_llm/vllm_flash_attn
    COMPONENT ${_FA_COMPONENT}
    FILES_MATCHING PATTERN "*.py"
    PATTERN "__init__.py" EXCLUDE
    PATTERN "flash_attn_interface.py" EXCLUDE
  )

endforeach()

#
# FA4 CuteDSL component
# This is a Python-only component that copies the flash_attn/cute directory
# and transforms imports to match our package structure.
#
add_custom_target(_anet_rack_llm_fa4_cutedsl_C)

# Install flash_attn/cute directory (needed for FA4).
# When using a local source dir (ANET_RACK_LLM_FLASH_ATTN_SRC_DIR), create a symlink
# so edits to cute-dsl Python files take effect immediately without rebuilding.
# Otherwise, copy files and transform flash_attn.cute imports to
# anet_rack_llm.vllm_flash_attn.cute to match our package structure.
if(ANET_RACK_LLM_FLASH_ATTN_SRC_DIR)
  install(CODE "
    set(LINK_TARGET \"${anet_rack_llm-flash-attn_SOURCE_DIR}/flash_attn/cute\")
    set(LINK_NAME \"\${CMAKE_INSTALL_PREFIX}/anet_rack_llm/vllm_flash_attn/cute\")
    file(MAKE_DIRECTORY \"\${CMAKE_INSTALL_PREFIX}/anet_rack_llm/vllm_flash_attn\")
    file(REMOVE_RECURSE \"\${LINK_NAME}\")
    file(CREATE_LINK \"\${LINK_TARGET}\" \"\${LINK_NAME}\" SYMBOLIC)
  " COMPONENT _anet_rack_llm_fa4_cutedsl_C)
else()
  install(CODE "
    file(GLOB_RECURSE CUTE_PY_FILES \"${anet_rack_llm-flash-attn_SOURCE_DIR}/flash_attn/cute/*.py\")
    foreach(SRC_FILE \${CUTE_PY_FILES})
      file(RELATIVE_PATH REL_PATH \"${anet_rack_llm-flash-attn_SOURCE_DIR}/flash_attn/cute\" \${SRC_FILE})
      set(DST_FILE \"\${CMAKE_INSTALL_PREFIX}/anet_rack_llm/vllm_flash_attn/cute/\${REL_PATH}\")
      get_filename_component(DST_DIR \${DST_FILE} DIRECTORY)
      file(MAKE_DIRECTORY \${DST_DIR})
      file(READ \${SRC_FILE} FILE_CONTENTS)
      string(REPLACE \"flash_attn.cute\" \"anet_rack_llm.vllm_flash_attn.cute\" FILE_CONTENTS \"\${FILE_CONTENTS}\")
      file(WRITE \${DST_FILE} \"\${FILE_CONTENTS}\")
    endforeach()
  " COMPONENT _anet_rack_llm_fa4_cutedsl_C)
endif()
