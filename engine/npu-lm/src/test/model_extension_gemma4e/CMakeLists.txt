# Complete external-provider fixture built against the installed extension SDK.
cmake_minimum_required(VERSION 3.22)
project(gemma4_open_model_extension LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT WIN32)
  message(FATAL_ERROR
    "The Gemma4-open integration provider supports Linux and Windows")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  # The packaged Windows AIEBU library uses the static CRT. Keep every
  # provider-owned implementation dependency on that same runtime.
  set(CMAKE_MSVC_RUNTIME_LIBRARY
    "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

find_package(AnetNpuLmModelExtension CONFIG REQUIRED)
get_filename_component(_default_anet_npu_lm_source
  "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(ANET_NPU_LM_SOURCE_DIR "${_default_anet_npu_lm_source}"
  CACHE PATH "AnetNpuLm implementation sources used by this integration test")
if(NOT EXISTS "${ANET_NPU_LM_SOURCE_DIR}/detail/gemma4e_npu/gemma4e_npu.cpp")
  message(FATAL_ERROR
    "ANET_NPU_LM_SOURCE_DIR does not contain the Gemma4-open implementation sources")
endif()
set(ANET_NPU_LM_TOKENIZERS_CPP_DIR
  "${ANET_NPU_LM_SOURCE_DIR}/../third_party/tokenizers-cpp"
  CACHE PATH "tokenizers-cpp source directory")
if(NOT EXISTS "${ANET_NPU_LM_TOKENIZERS_CPP_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "ANET_NPU_LM_TOKENIZERS_CPP_DIR must name an initialized tokenizers-cpp source tree")
endif()

set(BUNDLE_DIR "${CMAKE_CURRENT_BINARY_DIR}/bundle")
set(ANET_NPU_LM_GEMMA4_XCLBIN_DIR "" CACHE PATH
  "Directory containing the Gemma4-E2B-IT-NPU2 XCLBINs to package")
if(NOT IS_DIRECTORY "${ANET_NPU_LM_GEMMA4_XCLBIN_DIR}")
  message(FATAL_ERROR
    "ANET_NPU_LM_GEMMA4_XCLBIN_DIR must name the Gemma4-E2B-IT-NPU2 XCLBIN directory")
endif()

if(WIN32)
  set(XRT_INCLUDE_DIR "" CACHE PATH "Directory containing XRT headers")
  set(XRT_LIBRARY_DIR "" CACHE PATH "Directory containing xrt_coreutil.lib")
  set(BOOST_INCLUDE_DIR "" CACHE PATH "Directory containing Boost headers")
  # curl's headers are committed beside ANET_NPU_LM's sources; they match the
  # libcurl.dll that ANET_NPU_LM ships (see third_party/curl/README.md).
  set(ANET_NPU_LM_CURL_INCLUDE_DIR "${ANET_NPU_LM_SOURCE_DIR}/../third_party/curl/include")
  foreach(_required_dir
      XRT_INCLUDE_DIR XRT_LIBRARY_DIR BOOST_INCLUDE_DIR ANET_NPU_LM_CURL_INCLUDE_DIR)
    if(NOT IS_DIRECTORY "${${_required_dir}}")
      message(FATAL_ERROR "${_required_dir} must name an existing directory")
    endif()
  endforeach()
  set(TOKENIZERS_CPP_RUST_FLAGS
    "-C target-feature=+crt-static"
    CACHE STRING "Rust flags for provider-owned tokenizers-cpp" FORCE)
  set(CARGO_EXTRA_ENVS
    "CFLAGS_x86_64_pc_windows_msvc=/MT"
    CACHE STRING "C flags for Rust crate native dependencies" FORCE)
endif()

add_subdirectory(
  "${ANET_NPU_LM_TOKENIZERS_CPP_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/tokenizers-cpp"
  EXCLUDE_FROM_ALL)
if(WIN32)
  # ANET_NPU_LM itself uses the dynamic CRT, while this provider must match the
  # packaged static-CRT AIEBU library. Generate provider-local copies of the
  # codec recipes with a consistent runtime; no ANET_NPU_LM source is modified.
  file(READ "${ANET_NPU_LM_SOURCE_DIR}/cmake/AnetNpuLmImageCodecs.cmake"
    _anet_npu_lm_image_codecs)
  string(REPLACE "-DWITH_CRT_DLL=ON" "-DWITH_CRT_DLL=OFF"
    _anet_npu_lm_image_codecs "${_anet_npu_lm_image_codecs}")
  string(REPLACE
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL"
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"
    _anet_npu_lm_image_codecs "${_anet_npu_lm_image_codecs}")
  string(REPLACE "\${CMAKE_CURRENT_LIST_DIR}/.."
    "${ANET_NPU_LM_SOURCE_DIR}" _anet_npu_lm_image_codecs "${_anet_npu_lm_image_codecs}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/AnetNpuLmImageCodecs.cmake"
    "${_anet_npu_lm_image_codecs}")
  file(READ "${ANET_NPU_LM_SOURCE_DIR}/cmake/AnetNpuLmAudioCodecs.cmake"
    _anet_npu_lm_audio_codecs)
  string(REPLACE
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON\n    -DCMAKE_POLICY_DEFAULT_CMP0091=NEW\n    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"
    _anet_npu_lm_audio_codecs "${_anet_npu_lm_audio_codecs}")
  string(REPLACE
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON\n    -DCMAKE_POLICY_DEFAULT_CMP0091=NEW"
    _anet_npu_lm_image_codecs "${_anet_npu_lm_image_codecs}")
  string(REPLACE "\${CMAKE_CURRENT_LIST_DIR}/.."
    "${ANET_NPU_LM_SOURCE_DIR}" _anet_npu_lm_audio_codecs "${_anet_npu_lm_audio_codecs}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/AnetNpuLmAudioCodecs.cmake"
    "${_anet_npu_lm_audio_codecs}")
  include("${CMAKE_CURRENT_BINARY_DIR}/AnetNpuLmImageCodecs.cmake")
  include("${CMAKE_CURRENT_BINARY_DIR}/AnetNpuLmAudioCodecs.cmake")
else()
  include("${ANET_NPU_LM_SOURCE_DIR}/cmake/AnetNpuLmImageCodecs.cmake")
  include("${ANET_NPU_LM_SOURCE_DIR}/cmake/AnetNpuLmAudioCodecs.cmake")
endif()
if(NOT WIN32)
  find_program(CURL_EXECUTABLE curl REQUIRED)
endif()
find_package(OpenMP REQUIRED)

add_library(gemma4_open_model_extension SHARED
  model_extension.cpp
  gemma4_open_frontend.cpp
  "${ANET_NPU_LM_SOURCE_DIR}/common/chat/chat_continue.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/image/image_reader.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/image_process_utils/imageproc.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/image_process_utils/imageprocAVX512.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/audio/audio_reader.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/audio/audio_decoder.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/audio/audio_resampler.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/audio_process_utils/audioproc.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/common/audio_process_utils/audioprocAVX512.cpp")
file(GLOB GEMMA4_OPEN_ENGINE_SOURCES
  "${ANET_NPU_LM_SOURCE_DIR}/detail/gemma4e_npu/*.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/detail/dequant/*.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/detail/gemm/*.cpp"
  "${ANET_NPU_LM_SOURCE_DIR}/detail/lm_head/*.cpp")
list(APPEND GEMMA4_OPEN_ENGINE_SOURCES
  "${ANET_NPU_LM_SOURCE_DIR}/detail/vision_common/norm.cpp")
target_sources(gemma4_open_model_extension PRIVATE
  ${GEMMA4_OPEN_ENGINE_SOURCES})
target_include_directories(gemma4_open_model_extension PRIVATE
  "${ANET_NPU_LM_SOURCE_DIR}/include"
  "${ANET_NPU_LM_SOURCE_DIR}/detail")
if(WIN32)
  target_include_directories(gemma4_open_model_extension PRIVATE
    "${XRT_INCLUDE_DIR}"
    "${BOOST_INCLUDE_DIR}"
    "${ANET_NPU_LM_CURL_INCLUDE_DIR}")
endif()
target_compile_definitions(gemma4_open_model_extension PRIVATE
  VERBOSE=0
  DEBUG_LEVEL=0)
if(WIN32)
  target_compile_definitions(gemma4_open_model_extension PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    _CRT_NONSTDC_NO_DEPRECATE
    __WINDOWS__)
  target_compile_options(gemma4_open_model_extension PRIVATE /arch:AVX512)
  set_target_properties(gemma4_open_model_extension PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
  target_compile_options(gemma4_open_model_extension PRIVATE
    -O3 -Wall -fmax-errors=1
    -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma
    -ffast-math)
  target_link_options(gemma4_open_model_extension PRIVATE
    -Wl,-Bsymbolic-functions
    -Wl,--no-undefined)
endif()
target_link_libraries(gemma4_open_model_extension PRIVATE
  AnetNpuLm::ModelExtension
  tokenizers_cpp
  anet_npu_lm_image_codecs
  anet_npu_lm_audio_codecs
  OpenMP::OpenMP_CXX)
if(WIN32)
  # tokenizers_c.lib (Rust std) calls WaitOnAddress / WakeByAddress*, which live
  # in synchronization.lib; tokenizers-cpp's own system-library list omits it.
  target_link_libraries(gemma4_open_model_extension PRIVATE synchronization)
endif()
set_target_properties(gemma4_open_model_extension PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  BUILD_RPATH "$ORIGIN"
  RUNTIME_OUTPUT_DIRECTORY "${BUNDLE_DIR}/lib"
  LIBRARY_OUTPUT_DIRECTORY "${BUNDLE_DIR}/lib")
foreach(_config RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
  set_target_properties(gemma4_open_model_extension PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_${_config} "${BUNDLE_DIR}/lib"
    LIBRARY_OUTPUT_DIRECTORY_${_config} "${BUNDLE_DIR}/lib")
endforeach()

if(AnetNpuLmModelExtension_NPU_RUNTIME STREQUAL "hrx")
  target_compile_definitions(gemma4_open_model_extension PRIVATE ANET_NPU_LM_USE_HRX=1)
  find_package(hrx CONFIG REQUIRED)
  set(ANET_NPU_LM_ENGINE_LIBRARY_DIR "${ANET_NPU_LM_SOURCE_DIR}/lib/hrx")
  target_link_libraries(gemma4_open_model_extension PRIVATE hrx::hrx)
elseif(AnetNpuLmModelExtension_NPU_RUNTIME STREQUAL "xrt")
  set(ANET_NPU_LM_ENGINE_LIBRARY_DIR "${ANET_NPU_LM_SOURCE_DIR}/lib/xrt")
  if(WIN32)
    find_library(XRT_COREUTIL_LIBRARY NAMES xrt_coreutil
      HINTS "${XRT_LIBRARY_DIR}" REQUIRED NO_DEFAULT_PATH)
    find_library(AIEBU_LIBRARY NAMES aiebu_static
      HINTS "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}" REQUIRED NO_DEFAULT_PATH)
  else()
    # Distribution packages install under /usr, the Xilinx installer under
    # /opt/xilinx/xrt; either can be overridden with the cache variables.
    find_path(XRT_INCLUDE_DIR NAMES xrt/xrt_device.h
      HINTS "${XRT_INCLUDE_DIR}" /opt/xilinx/xrt/include REQUIRED)
    target_include_directories(gemma4_open_model_extension PRIVATE
      "${XRT_INCLUDE_DIR}")
    find_library(XRT_COREUTIL_LIBRARY NAMES xrt_coreutil
      HINTS "${XRT_LIBRARY_DIR}" /opt/xilinx/xrt/lib REQUIRED)
    find_library(AIEBU_LIBRARY NAMES aiebu
      HINTS "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}" REQUIRED)
  endif()
  target_link_libraries(gemma4_open_model_extension PRIVATE
    "${AIEBU_LIBRARY}" "${XRT_COREUTIL_LIBRARY}")
else()
  message(FATAL_ERROR
    "Unsupported AnetNpuLm runtime: ${AnetNpuLmModelExtension_NPU_RUNTIME}")
endif()

find_library(Q4_NPU_EXPRESS_LIBRARY NAMES q4_npu_eXpress
  HINTS "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}" REQUIRED)
target_link_libraries(gemma4_open_model_extension PRIVATE
  "${Q4_NPU_EXPRESS_LIBRARY}")
if(WIN32)
  find_library(MHA_LIBRARY NAMES mha
    HINTS "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}" REQUIRED)
  target_link_libraries(gemma4_open_model_extension PRIVATE "${MHA_LIBRARY}")
endif()

file(MAKE_DIRECTORY "${BUNDLE_DIR}/catalog")
if(WIN32)
  file(COPY
    "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}/q4_npu_eXpress.dll"
    "${ANET_NPU_LM_ENGINE_LIBRARY_DIR}/mha.dll"
    DESTINATION "${BUNDLE_DIR}/lib")
else()
  file(COPY "${Q4_NPU_EXPRESS_LIBRARY}" DESTINATION "${BUNDLE_DIR}/lib")
endif()
# The provider's engine finds its xclbins under the catalog entry's folder name.
file(COPY "${ANET_NPU_LM_GEMMA4_XCLBIN_DIR}/"
  DESTINATION "${BUNDLE_DIR}/xclbins/Gemma4-Open-E2B-IT-NPU2")
configure_file(model-list.json
  "${BUNDLE_DIR}/catalog/model-list.json" COPYONLY)
file(GENERATE OUTPUT "${BUNDLE_DIR}/extension.json"
  CONTENT
"{
  \"schema_version\": 1,
  \"name\": \"gemma4-open\",
  \"version\": \"1.0.0\",
  \"library\": \"lib/$<TARGET_FILE_NAME:gemma4_open_model_extension>\",
  \"catalog\": \"catalog/model-list.json\"
}
")
