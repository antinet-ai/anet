cmake_minimum_required(VERSION 3.23)
project(anet_micro_runtime VERSION 0.1.0 LANGUAGES CXX)

include(CMakeDependentOption)
include("${PROJECT_SOURCE_DIR}/cmake/anet_micro_runtime_codegen.cmake")
include("${PROJECT_SOURCE_DIR}/cmake/anet_micro_runtime_sources.cmake")

# --- 1. Options & Validation --------------------------------------------------
option(ANET_MICRO_RUNTIME_ENABLE_SIGNAL "Build anet_micro_runtime::signal (requires KissFFT)" ${PROJECT_IS_TOP_LEVEL})
option(ANET_MICRO_RUNTIME_ENABLE_COMPRESSION "Enable ANET_MICRO_RUNTIME weight compression support" OFF)
option(ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS "Define ANET_RUNTIME_STRIP_ERROR_STRINGS" OFF)
option(ANET_MICRO_RUNTIME_EXCLUDE_SYSTEM_IMPL "Exclude default debug_log/micro_time/system_setup" OFF)
option(ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE "Define ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE" ${CMAKE_CROSSCOMPILING})
option(ANET_MICRO_RUNTIME_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(_anet_micro_runtime_default_link_libm ON)
if(CMAKE_CXX_COMPILER_ID STREQUAL "ARMClang" OR MSVC OR TARGET zephyr_interface)
  set(_anet_micro_runtime_default_link_libm OFF)
endif()
option(ANET_MICRO_RUNTIME_LINK_LIBM "Link -lm publicly on anet_micro_runtime::micro" ${_anet_micro_runtime_default_link_libm})
option(ANET_MICRO_RUNTIME_INSTALL "Generate install and CMake package export rules" ${PROJECT_IS_TOP_LEVEL})

set(ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR "SPEED" CACHE STRING
  "Optimize ANET_MICRO_RUNTIME kernel scratch-buffer tradeoff (SPEED or SIZE)")
set_property(CACHE ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR PROPERTY STRINGS "SPEED" "SIZE")
set(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS "" CACHE STRING "Optimized kernel backend (cmsis_nn, xtensa, hexagon)")
set_property(CACHE ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS PROPERTY STRINGS "" cmsis_nn xtensa hexagon)
set(ANET_MICRO_RUNTIME_CO_PROCESSOR "" CACHE STRING "Co-processor kernel backend (ethos_u)")
set_property(CACHE ANET_MICRO_RUNTIME_CO_PROCESSOR PROPERTY STRINGS "" ethos_u)
set(ANET_MICRO_RUNTIME_SYSTEM_TARGET "" CACHE STRING "Platform override directory under anet_runtime/micro/")
set(ANET_MICRO_RUNTIME_BACKEND_TARGETS "" CACHE STRING
  "Parent CMake target(s) providing vendor DSP/NPU headers, defines, and libs")
set(ANET_MICRO_RUNTIME_EXTERNAL_KERNEL_DIR "" CACHE STRING
  "Out-of-tree directory(ies) of custom/vendor kernel source overrides")
set(ANET_MICRO_RUNTIME_DEPS_DIR "$ENV{ANET_MICRO_RUNTIME_DEPS_DIR}" CACHE PATH
  "Base directory containing local FlatBuffers/KissFFT")
set(ANET_MICRO_RUNTIME_FLATBUFFERS_DIR "" CACHE PATH "Local path to FlatBuffers root or include directory")
set(ANET_MICRO_RUNTIME_FLATC_EXECUTABLE "" CACHE FILEPATH "Path to flatc executable to regenerate *_generated.h")
set(ANET_MICRO_RUNTIME_KISSFFT_DIR "" CACHE PATH "Local path to KissFFT directory")

option(ANET_MICRO_RUNTIME_BUILD_TESTS "Build ANET_MICRO_RUNTIME unit tests" ${PROJECT_IS_TOP_LEVEL})
cmake_dependent_option(ANET_MICRO_RUNTIME_BUILD_EXAMPLES
  "Build ANET_MICRO_RUNTIME example tests" ${PROJECT_IS_TOP_LEVEL} "ANET_MICRO_RUNTIME_BUILD_TESTS" OFF)
cmake_dependent_option(ANET_MICRO_RUNTIME_BUILD_INTEGRATION_TESTS
  "Build SeaNet integration tests" OFF "ANET_MICRO_RUNTIME_BUILD_TESTS;ANET_MICRO_RUNTIME_ENABLE_SIGNAL" OFF)
set(ANET_MICRO_RUNTIME_EXCLUDED_TESTS "" CACHE STRING
  "Semicolon-separated list of ANET_MICRO_RUNTIME test target names to exclude")

if(NOT ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR MATCHES "^(SPEED|SIZE)$")
  message(FATAL_ERROR
    "Invalid ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR='${ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR}'. Expected 'SPEED' or 'SIZE'.")
endif()
foreach(_tgt IN LISTS ANET_MICRO_RUNTIME_BACKEND_TARGETS)
  if(NOT TARGET "${_tgt}")
    message(FATAL_ERROR "ANET_MICRO_RUNTIME_BACKEND_TARGETS entry '${_tgt}' is not an existing CMake target.")
  endif()
endforeach()
if(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS)
  if(NOT ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS MATCHES "^(cmsis_nn|xtensa|hexagon)$")
    message(FATAL_ERROR "Unsupported ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS='${ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS}'.")
  elseif(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS STREQUAL "cmsis_nn")
    if(NOT ANET_MICRO_RUNTIME_BACKEND_TARGETS AND NOT TARGET cmsis-nn)
      message(FATAL_ERROR
        "ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS='cmsis_nn' requires target 'cmsis-nn' or ANET_MICRO_RUNTIME_BACKEND_TARGETS.")
    endif()
  elseif(NOT ANET_MICRO_RUNTIME_BACKEND_TARGETS)
    message(FATAL_ERROR
      "ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS='${ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS}' requires -DANET_MICRO_RUNTIME_BACKEND_TARGETS=<target>.")
  endif()
endif()
if(ANET_MICRO_RUNTIME_CO_PROCESSOR)
  if(NOT ANET_MICRO_RUNTIME_CO_PROCESSOR STREQUAL "ethos_u")
    message(FATAL_ERROR "Unsupported ANET_MICRO_RUNTIME_CO_PROCESSOR='${ANET_MICRO_RUNTIME_CO_PROCESSOR}'.")
  elseif(NOT ANET_MICRO_RUNTIME_BACKEND_TARGETS AND NOT TARGET ethosu_core_driver)
    message(FATAL_ERROR
      "ANET_MICRO_RUNTIME_CO_PROCESSOR='ethos_u' requires target 'ethosu_core_driver' or ANET_MICRO_RUNTIME_BACKEND_TARGETS.")
  endif()
endif()
if(ANET_MICRO_RUNTIME_ENABLE_COMPRESSION AND ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS
   AND NOT ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS STREQUAL "xtensa")
  message(FATAL_ERROR
    "ANET_MICRO_RUNTIME_ENABLE_COMPRESSION=ON requires reference kernels or ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS='xtensa'.")
endif()
if(ANET_MICRO_RUNTIME_SYSTEM_TARGET
   AND NOT IS_DIRECTORY "${PROJECT_SOURCE_DIR}/anet_runtime/micro/${ANET_MICRO_RUNTIME_SYSTEM_TARGET}")
  message(FATAL_ERROR
    "Unknown ANET_MICRO_RUNTIME_SYSTEM_TARGET='${ANET_MICRO_RUNTIME_SYSTEM_TARGET}' under anet_runtime/micro/.")
endif()
set(_anet_micro_runtime_ext_kernel_dirs "")
foreach(_dir IN LISTS ANET_MICRO_RUNTIME_EXTERNAL_KERNEL_DIR)
  cmake_path(ABSOLUTE_PATH _dir
    BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE OUTPUT_VARIABLE _abs_dir)
  if(NOT IS_DIRECTORY "${_abs_dir}")
    message(FATAL_ERROR "ANET_MICRO_RUNTIME_EXTERNAL_KERNEL_DIR='${_dir}' does not exist.")
  endif()
  list(APPEND _anet_micro_runtime_ext_kernel_dirs "${_abs_dir}")
endforeach()

# --- 2. Internal Helpers & Dependencies ---------------------------------------
function(_anet_micro_runtime_apply_common_compile_options target_name)
  set(_gnu_like GNU,Clang,AppleClang,ARMClang)
  set(_clang_like Clang,AppleClang,ARMClang)
  set(_gnu_flags
    -fno-asynchronous-unwind-tables -fno-unwind-tables
    -ffunction-sections -fdata-sections
    -Wall -Wsign-compare -Wdouble-promotion -Wvla -Wno-unused-parameter)
  set(_cxx_only_flags -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wnon-virtual-dtor)
  set(_msvc_werr "")
  if(ANET_MICRO_RUNTIME_WARNINGS_AS_ERRORS)
    list(APPEND _gnu_flags -Werror)
    set(_msvc_werr $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/WX> $<$<COMPILE_LANG_AND_ID:C,MSVC>:/WX>)
  endif()
  target_compile_options(${target_name} PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/GR->
    ${_msvc_werr}
    "$<$<COMPILE_LANG_AND_ID:CXX,${_gnu_like}>:${_gnu_flags};${_cxx_only_flags}>"
    "$<$<COMPILE_LANG_AND_ID:C,${_gnu_like}>:${_gnu_flags};-Wimplicit-function-declaration>"
    $<$<COMPILE_LANG_AND_ID:CXX,${_clang_like}>:-fno-sanitize=alignment>
    $<$<COMPILE_LANG_AND_ID:C,${_clang_like}>:-fno-sanitize=alignment>)
endfunction()

function(_anet_micro_runtime_specialize_sources out_var)
  cmake_parse_arguments(ARG "REPLACE_ONLY" "OVERRIDE_DIR" "BASE_SRCS;OVERRIDE_SRCS" ${ARGN})
  set(_ovrs ${ARG_OVERRIDE_SRCS})
  if(ARG_OVERRIDE_DIR AND IS_DIRECTORY "${ARG_OVERRIDE_DIR}")
    file(GLOB _dir_srcs CONFIGURE_DEPENDS
      "${ARG_OVERRIDE_DIR}/*.cc" "${ARG_OVERRIDE_DIR}/*.c"
      "${ARG_OVERRIDE_DIR}/*.S" "${ARG_OVERRIDE_DIR}/*.s")
    list(FILTER _dir_srcs EXCLUDE REGEX "_test\\.(cc|c)$")
    list(APPEND _ovrs ${_dir_srcs})
  endif()
  if(NOT _ovrs)
    if(ARG_REPLACE_ONLY)
      message(FATAL_ERROR "_anet_micro_runtime_specialize_sources(${out_var}): no override sources found.")
    endif()
    set(${out_var} ${ARG_BASE_SRCS} PARENT_SCOPE)
    return()
  endif()
  set(_ovr_names "")
  foreach(_f IN LISTS _ovrs)
    cmake_path(GET _f FILENAME _name)
    if(_name IN_LIST _ovr_names)
      message(FATAL_ERROR
        "_anet_micro_runtime_specialize_sources(${out_var}): duplicate basename '${_name}' in overrides.")
    endif()
    list(APPEND _ovr_names "${_name}")
  endforeach()
  set(_matched "")
  set(_res ${_ovrs})
  foreach(_f IN LISTS ARG_BASE_SRCS)
    cmake_path(GET _f FILENAME _name)
    if(_name IN_LIST _ovr_names)
      if(_name IN_LIST _matched)
        message(FATAL_ERROR
          "_anet_micro_runtime_specialize_sources(${out_var}): override '${_name}' matches multiple files in BASE_SRCS.")
      endif()
      list(APPEND _matched "${_name}")
    else()
      list(APPEND _res "${_f}")
    endif()
  endforeach()
  if(ARG_REPLACE_ONLY)
    list(LENGTH _ovr_names _n_ovr)
    list(LENGTH _matched _n_matched)
    if(NOT _n_ovr EQUAL _n_matched)
      list(REMOVE_ITEM _ovr_names ${_matched})
      message(FATAL_ERROR
        "_anet_micro_runtime_specialize_sources(${out_var}): '${_ovr_names}' did not match any file in BASE_SRCS.")
    endif()
  endif()
  set(${out_var} ${_res} PARENT_SCOPE)
endfunction()

function(_anet_micro_runtime_resolve_dep_dir var subdir out_var)
  set(_res "")
  set(_raw "${${var}}")
  set(_deps "${ANET_MICRO_RUNTIME_DEPS_DIR}")
  if(_raw)
    cmake_path(ABSOLUTE_PATH _raw
      BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE OUTPUT_VARIABLE _res)
    if(NOT IS_DIRECTORY "${_res}")
      message(FATAL_ERROR "${var}='${_raw}' does not exist.")
    endif()
  elseif(_deps)
    cmake_path(ABSOLUTE_PATH _deps
      BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE OUTPUT_VARIABLE _deps)
    if(NOT IS_DIRECTORY "${_deps}")
      message(FATAL_ERROR "ANET_MICRO_RUNTIME_DEPS_DIR='${ANET_MICRO_RUNTIME_DEPS_DIR}' does not exist.")
    elseif(IS_DIRECTORY "${_deps}/${subdir}")
      set(_res "${_deps}/${subdir}")
    endif()
  endif()
  set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

function(_anet_micro_runtime_find_flatbuffers_target out_var)
  foreach(_cand IN ITEMS
      flatbuffers::flatbuffers flatbuffers
      flatbuffers::flatbuffers_shared anet_micro_runtime_flatbuffers_headers)
    if(TARGET "${_cand}")
      set(${out_var} "${_cand}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${out_var} "" PARENT_SCOPE)
endfunction()

_anet_micro_runtime_find_flatbuffers_target(_anet_micro_runtime_fb_target)
if(NOT _anet_micro_runtime_fb_target)
  _anet_micro_runtime_resolve_dep_dir(ANET_MICRO_RUNTIME_FLATBUFFERS_DIR flatbuffers _fb_dir)
  if(_fb_dir)
    set(_fb_inc "${_fb_dir}/include")
    if(NOT EXISTS "${_fb_inc}/flatbuffers/flatbuffers.h")
      set(_fb_inc "${_fb_dir}")
    endif()
    if(NOT EXISTS "${_fb_inc}/flatbuffers/flatbuffers.h")
      message(FATAL_ERROR
        "FlatBuffers directory '${_fb_dir}' is missing '[include/]flatbuffers/flatbuffers.h'.")
    endif()
    add_library(anet_micro_runtime_flatbuffers_headers INTERFACE)
    set_target_properties(anet_micro_runtime_flatbuffers_headers PROPERTIES
      EXPORT_NAME flatbuffers_headers
      _ANET_MICRO_RUNTIME_FB_INC "${_fb_inc}")
    target_include_directories(anet_micro_runtime_flatbuffers_headers SYSTEM INTERFACE
      "$<BUILD_INTERFACE:${_fb_inc}>")
  else()
    find_package(flatbuffers CONFIG QUIET NAMES flatbuffers FlatBuffers Flatbuffers)
  endif()
  _anet_micro_runtime_find_flatbuffers_target(_anet_micro_runtime_fb_target)
endif()
if(NOT _anet_micro_runtime_fb_target)
  message(FATAL_ERROR
    "Missing required dependency 'flatbuffers' "
    "(provide target, ANET_MICRO_RUNTIME_FLATBUFFERS_DIR, ANET_MICRO_RUNTIME_DEPS_DIR, or package).")
endif()

if(ANET_MICRO_RUNTIME_ENABLE_SIGNAL AND NOT TARGET anet_micro_runtime::kissfft)
  if(TARGET kissfft)
    add_library(anet_micro_runtime::kissfft ALIAS kissfft)
  else()
    _anet_micro_runtime_resolve_dep_dir(ANET_MICRO_RUNTIME_KISSFFT_DIR kissfft _kfft_dir)
    if(NOT _kfft_dir)
      message(FATAL_ERROR
        "Missing required dependency 'kissfft' "
        "(provide target anet_micro_runtime::kissfft, ANET_MICRO_RUNTIME_KISSFFT_DIR, or ANET_MICRO_RUNTIME_DEPS_DIR).")
    endif()
    if(NOT EXISTS "${_kfft_dir}/kiss_fft.h")
      message(FATAL_ERROR
        "KissFFT directory '${_kfft_dir}' is missing 'kiss_fft.h' (KissFFT >= 131.1.0 required).")
    endif()
    add_library(anet_micro_runtime_kissfft INTERFACE)
    target_include_directories(anet_micro_runtime_kissfft SYSTEM INTERFACE "$<BUILD_INTERFACE:${_kfft_dir}>")
    add_library(anet_micro_runtime::kissfft ALIAS anet_micro_runtime_kissfft)
  endif()
endif()

# --- 3. Source Specialization & Library Targets (anet_micro_runtime::micro, anet_micro_runtime::signal) ---
set(_anet_micro_runtime_kernel_srcs ${ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS})
set(_anet_micro_runtime_micro_hdr_files ${ANET_MICRO_RUNTIME_MICRO_PUBLIC_HDRS})
set(_anet_micro_runtime_backend_defs "")
foreach(_backend IN ITEMS "${ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS}" "${ANET_MICRO_RUNTIME_CO_PROCESSOR}")
  if(_backend)
    string(TOUPPER "${_backend}" _upper)
    _anet_micro_runtime_specialize_sources(_anet_micro_runtime_kernel_srcs
      BASE_SRCS ${_anet_micro_runtime_kernel_srcs} OVERRIDE_SRCS ${ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS_${_upper}})
    list(APPEND _anet_micro_runtime_micro_hdr_files ${ANET_MICRO_RUNTIME_MICRO_KERNEL_HDRS_${_upper}})
    list(APPEND _anet_micro_runtime_backend_defs "${_upper}")
    if(_backend STREQUAL "ethos_u")
      list(APPEND _anet_micro_runtime_backend_defs ETHOSU)
    endif()
  endif()
endforeach()
foreach(_ext_dir IN LISTS _anet_micro_runtime_ext_kernel_dirs)
  _anet_micro_runtime_specialize_sources(_anet_micro_runtime_kernel_srcs
    BASE_SRCS ${_anet_micro_runtime_kernel_srcs} OVERRIDE_DIR "${_ext_dir}")
endforeach()

set(_anet_micro_runtime_system_srcs "")
if(NOT ANET_MICRO_RUNTIME_EXCLUDE_SYSTEM_IMPL)
  set(_anet_micro_runtime_system_srcs ${ANET_MICRO_RUNTIME_SYSTEM_DEFAULT_SRCS})
  if(ANET_MICRO_RUNTIME_SYSTEM_TARGET)
    set(_sys_dir "${PROJECT_SOURCE_DIR}/anet_runtime/micro/${ANET_MICRO_RUNTIME_SYSTEM_TARGET}")
    _anet_micro_runtime_specialize_sources(_anet_micro_runtime_system_srcs REPLACE_ONLY
      BASE_SRCS ${_anet_micro_runtime_system_srcs} OVERRIDE_DIR "${_sys_dir}")
    file(GLOB _sys_hdrs CONFIGURE_DEPENDS "${_sys_dir}/*.h")
    list(APPEND _anet_micro_runtime_micro_hdr_files ${_sys_hdrs})
  endif()
endif()

set(_anet_micro_runtime_signal_srcs "")
if(ANET_MICRO_RUNTIME_ENABLE_SIGNAL)
  set(_anet_micro_runtime_signal_srcs ${ANET_MICRO_RUNTIME_SIGNAL_SRCS})
  set(_sig_opt_dir "${PROJECT_SOURCE_DIR}/signal/micro/kernels/${ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS}")
  if(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS AND IS_DIRECTORY "${_sig_opt_dir}")
    _anet_micro_runtime_specialize_sources(_anet_micro_runtime_signal_srcs
      BASE_SRCS ${_anet_micro_runtime_signal_srcs} OVERRIDE_DIR "${_sig_opt_dir}")
  endif()
endif()

set(_selected_srcs ${_anet_micro_runtime_kernel_srcs} ${_anet_micro_runtime_system_srcs} ${_anet_micro_runtime_signal_srcs})
if(_selected_srcs MATCHES "\\.c(;|$)")
  enable_language(C)
endif()
if(_selected_srcs MATCHES "\\.[Ss](;|$)")
  enable_language(ASM)
endif()

add_library(anet_micro_runtime_micro STATIC
  ${ANET_MICRO_RUNTIME_MICRO_CORE_SRCS} ${_anet_micro_runtime_system_srcs} ${_anet_micro_runtime_kernel_srcs})
set_target_properties(anet_micro_runtime_micro PROPERTIES EXPORT_NAME micro)
add_library(anet_micro_runtime::micro ALIAS anet_micro_runtime_micro)
target_compile_features(anet_micro_runtime_micro PUBLIC cxx_std_17)
_anet_micro_runtime_apply_common_compile_options(anet_micro_runtime_micro)

if(ANET_MICRO_RUNTIME_FLATC_EXECUTABLE)
  set(_fb_gen "${PROJECT_BINARY_DIR}/flatbuffers_gen")
  set(_fb_hdrs "")
  foreach(_stem IN ITEMS schema/schema compression/metadata)
    set(_fbs "${PROJECT_SOURCE_DIR}/anet_runtime/micro/${_stem}.fbs")
    set(_hdr "${_fb_gen}/anet_runtime/micro/${_stem}_generated.h")
    cmake_path(GET _hdr PARENT_PATH _dir)
    add_custom_command(OUTPUT "${_hdr}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
      COMMAND "${ANET_MICRO_RUNTIME_FLATC_EXECUTABLE}"
        -c --no-union-value-namespacing --gen-object-api -o "${_dir}" "${_fbs}"
      DEPENDS "${_fbs}" VERBATIM)
    list(REMOVE_ITEM _anet_micro_runtime_micro_hdr_files
      "${PROJECT_SOURCE_DIR}/anet_runtime/micro/${_stem}_generated.h")
    list(APPEND _fb_hdrs "${_hdr}")
  endforeach()
  # flatbuffers_schema must precede HEADERS so regenerated *_generated.h shadow checked-in copies.
  target_sources(anet_micro_runtime_micro PUBLIC
    FILE_SET flatbuffers_schema TYPE HEADERS BASE_DIRS "${_fb_gen}" FILES ${_fb_hdrs})
endif()
list(REMOVE_DUPLICATES _anet_micro_runtime_micro_hdr_files)
target_sources(anet_micro_runtime_micro PUBLIC
  FILE_SET HEADERS BASE_DIRS "${PROJECT_SOURCE_DIR}" FILES ${_anet_micro_runtime_micro_hdr_files})
foreach(_ext_dir IN LISTS _anet_micro_runtime_ext_kernel_dirs)
  target_include_directories(anet_micro_runtime_micro PUBLIC "$<BUILD_INTERFACE:${_ext_dir}>")
endforeach()

set(_pub_defs FLATBUFFERS_LOCALE_INDEPENDENT=0 FLATBUFFERS_PREFER_PRINTF=1 ${_anet_micro_runtime_backend_defs})
set(_priv_defs KERNELS_OPTIMIZED_FOR_${ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR})
if(ANET_MICRO_RUNTIME_ENABLE_COMPRESSION)
  list(APPEND _pub_defs USE_ANET_MICRO_RUNTIME_COMPRESSION=1)
endif()
if(ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS)
  list(APPEND _pub_defs ANET_RUNTIME_STRIP_ERROR_STRINGS)
endif()
if(ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE)
  list(APPEND _pub_defs ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE)
endif()
if(CMAKE_CROSSCOMPILING OR ANET_MICRO_RUNTIME_SYSTEM_TARGET)
  list(APPEND _pub_defs ANET_RUNTIME_MCU_DEBUG_LOG)
else()
  list(APPEND _priv_defs ANET_RUNTIME_USE_CTIME)
endif()
target_compile_definitions(anet_micro_runtime_micro PUBLIC ${_pub_defs} PRIVATE ${_priv_defs})

set(_pub_libs ${_anet_micro_runtime_fb_target})
if(TARGET zephyr_interface)
  list(APPEND _pub_libs "$<BUILD_INTERFACE:zephyr_interface>")
endif()
if(ANET_MICRO_RUNTIME_LINK_LIBM)
  list(APPEND _pub_libs m)
endif()
target_link_libraries(anet_micro_runtime_micro PUBLIC ${_pub_libs})

if(ANET_MICRO_RUNTIME_ENABLE_SIGNAL)
  add_library(anet_micro_runtime_signal STATIC ${_anet_micro_runtime_signal_srcs})
  set_target_properties(anet_micro_runtime_signal PROPERTIES EXPORT_NAME signal)
  add_library(anet_micro_runtime::signal ALIAS anet_micro_runtime_signal)
  _anet_micro_runtime_apply_common_compile_options(anet_micro_runtime_signal)
  target_sources(anet_micro_runtime_signal PUBLIC
    FILE_SET HEADERS BASE_DIRS "${PROJECT_SOURCE_DIR}" FILES ${ANET_MICRO_RUNTIME_SIGNAL_PUBLIC_HDRS})
  target_link_libraries(anet_micro_runtime_signal
    PUBLIC anet_micro_runtime::micro
    PRIVATE "$<BUILD_INTERFACE:anet_micro_runtime::kissfft>")
endif()

set(_anet_micro_runtime_backend_targets ${ANET_MICRO_RUNTIME_BACKEND_TARGETS})
if(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS STREQUAL "cmsis_nn" AND TARGET cmsis-nn)
  list(APPEND _anet_micro_runtime_backend_targets cmsis-nn)
endif()
if(ANET_MICRO_RUNTIME_CO_PROCESSOR STREQUAL "ethos_u" AND TARGET ethosu_core_driver)
  list(APPEND _anet_micro_runtime_backend_targets ethosu_core_driver)
endif()
list(REMOVE_DUPLICATES _anet_micro_runtime_backend_targets)
if(_anet_micro_runtime_backend_targets)
  target_link_libraries(anet_micro_runtime_micro PRIVATE ${_anet_micro_runtime_backend_targets})
  if(TARGET anet_micro_runtime_signal)
    target_link_libraries(anet_micro_runtime_signal PRIVATE ${_anet_micro_runtime_backend_targets})
  endif()
endif()

# --- 4. Test Support & CTest Suite (anet_micro_runtime::test_support, anet_micro_runtime_add_cc_test) -----
add_library(anet_micro_runtime_test_support STATIC EXCLUDE_FROM_ALL ${ANET_MICRO_RUNTIME_TEST_SUPPORT_SRCS})
add_library(anet_micro_runtime::test_support ALIAS anet_micro_runtime_test_support)
_anet_micro_runtime_apply_common_compile_options(anet_micro_runtime_test_support)
target_link_libraries(anet_micro_runtime_test_support PUBLIC anet_micro_runtime::micro)

function(anet_micro_runtime_add_cc_test)
  cmake_parse_arguments(ARG "" "NAME" "SRCS;ASSETS;DEPS;LABELS" ${ARGN})
  if(NOT ARG_NAME)
    message(FATAL_ERROR "anet_micro_runtime_add_cc_test requires NAME.")
  endif()
  string(REGEX REPLACE "^anet_micro_runtime_" "" _short "${ARG_NAME}")
  if(ARG_NAME IN_LIST ANET_MICRO_RUNTIME_EXCLUDED_TESTS OR _short IN_LIST ANET_MICRO_RUNTIME_EXCLUDED_TESTS)
    return()
  endif()
  if(TARGET "${ARG_NAME}")
    message(FATAL_ERROR "anet_micro_runtime_add_cc_test: duplicate test target '${ARG_NAME}'.")
  endif()
  add_executable(${ARG_NAME} ${ARG_SRCS})
  _anet_micro_runtime_apply_common_compile_options(${ARG_NAME})
  target_link_libraries(${ARG_NAME} PRIVATE anet_micro_runtime::test_support ${ARG_DEPS})
  if(ARG_ASSETS)
    anet_micro_runtime_target_embed_assets(${ARG_NAME} PRIVATE ${ARG_ASSETS})
  endif()
  if(NOT ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS
     AND (NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR))
    add_test(NAME ${ARG_NAME} COMMAND ${ARG_NAME})
    set_tests_properties(${ARG_NAME} PROPERTIES
      PASS_REGULAR_EXPRESSION "~~~ALL TESTS PASSED~~~"
      LABELS "${ARG_LABELS}")
  endif()
endfunction()

if(ANET_MICRO_RUNTIME_BUILD_TESTS)
  enable_testing()
  if(ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS)
    message(WARNING
      "ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS=ON omits MicroPrintf strings; skipping CTest registration.")
  elseif(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
    message(STATUS
      "Cross-compiling without CMAKE_CROSSCOMPILING_EMULATOR; skipping CTest registration.")
  endif()
  set(_py_mods "")
  if(ANET_MICRO_RUNTIME_BUILD_EXAMPLES)
    list(APPEND _py_mods PIL)
  endif()
  if(ANET_MICRO_RUNTIME_BUILD_INTEGRATION_TESTS)
    list(APPEND _py_mods numpy)
  endif()
  if(_py_mods)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    list(JOIN _py_mods ", " _py_imports)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import ${_py_imports}"
      RESULT_VARIABLE _py_rc OUTPUT_QUIET ERROR_QUIET)
    if(_py_rc)
      message(FATAL_ERROR
        "Python '${Python3_EXECUTABLE}' is missing (${_py_imports}); "
        "install via 'pip install Pillow numpy'.")
    endif()
  endif()
  anet_micro_runtime_register_tests()
endif()

# --- 5. Package Install (ANET_MICRO_RUNTIME_INSTALL) ----------------------------------------
if(ANET_MICRO_RUNTIME_INSTALL)
  include(CMakePackageConfigHelpers)
  include(GNUInstallDirs)
  set(_install_libs anet_micro_runtime_micro)
  if(TARGET anet_micro_runtime_signal)
    list(APPEND _install_libs anet_micro_runtime_signal)
  endif()
  set(_extra_sets "")
  if(ANET_MICRO_RUNTIME_FLATC_EXECUTABLE)
    set(_extra_sets FILE_SET flatbuffers_schema)
  endif()
  install(TARGETS ${_install_libs} EXPORT anet_micro_runtimeTargets FILE_SET HEADERS ${_extra_sets})
  set(_ANET_MICRO_RUNTIME_BUNDLED_FLATBUFFERS FALSE)
  if(TARGET anet_micro_runtime_flatbuffers_headers)
    set(_ANET_MICRO_RUNTIME_BUNDLED_FLATBUFFERS TRUE)
    get_target_property(_fb_inc anet_micro_runtime_flatbuffers_headers _ANET_MICRO_RUNTIME_FB_INC)
    target_include_directories(anet_micro_runtime_flatbuffers_headers SYSTEM INTERFACE
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/anet_micro_runtime/third_party>")
    install(TARGETS anet_micro_runtime_flatbuffers_headers EXPORT anet_micro_runtimeTargets)
    install(DIRECTORY "${_fb_inc}/flatbuffers"
      DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/anet_micro_runtime/third_party"
      FILES_MATCHING PATTERN "*.h")
  endif()
  set(_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/anet_micro_runtime")
  configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/anet_micro_runtime_config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/anet_micro_runtime-config.cmake"
    INSTALL_DESTINATION "${_cmake_dir}")
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/anet_micro_runtime-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion)
  install(EXPORT anet_micro_runtimeTargets
    FILE anet_micro_runtime-targets.cmake
    NAMESPACE anet_micro_runtime::
    DESTINATION "${_cmake_dir}")
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/anet_micro_runtime-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/anet_micro_runtime-config-version.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/anet_micro_runtime_codegen.cmake"
    "${PROJECT_SOURCE_DIR}/anet_runtime/micro/tools/generate_cc_arrays.py"
    DESTINATION "${_cmake_dir}")
endif()
