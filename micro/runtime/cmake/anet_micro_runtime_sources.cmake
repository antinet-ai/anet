# --- 1. Default System & Shared Test Support Sources --------------------------
set(ANET_MICRO_RUNTIME_SYSTEM_DEFAULT_SRCS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/debug_log.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/micro_time.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/system_setup.cc"
)

file(GLOB _anet_micro_runtime_flexbuffers_test_data_srcs CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/*_flexbuffers_generated_data.cc"
  "${PROJECT_SOURCE_DIR}/signal/micro/kernels/*_flexbuffers_generated_data.cc")
list(FILTER _anet_micro_runtime_flexbuffers_test_data_srcs EXCLUDE REGEX "/\\.[^/]*$")

set(ANET_MICRO_RUNTIME_TEST_SUPPORT_SRCS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/fake_micro_context.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/conv_test_common.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/kernel_runner.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/mock_micro_graph.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/test_helper_custom_ops.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/test_helpers.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/testing/test_conv_model.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/testdata/conv_test_data.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/testdata/lstm_test_data.cc"
  "${PROJECT_SOURCE_DIR}/signal/testdata/fft_test_data.cc"
  ${_anet_micro_runtime_flexbuffers_test_data_srcs}
)

# --- 2. Core, Kernel, Backend, and Signal Sources -----------------------------
file(GLOB ANET_MICRO_RUNTIME_MICRO_CORE_SRCS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/*.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/arena_allocator/*.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/memory_planner/*.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/internal/*.cc"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/kernel_util.cc")
list(FILTER ANET_MICRO_RUNTIME_MICRO_CORE_SRCS EXCLUDE REGEX "(/\\.[^/]*|_test\\.cc)$")
list(REMOVE_ITEM ANET_MICRO_RUNTIME_MICRO_CORE_SRCS ${ANET_MICRO_RUNTIME_SYSTEM_DEFAULT_SRCS} ${ANET_MICRO_RUNTIME_TEST_SUPPORT_SRCS})

file(GLOB ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/*.cc")
list(FILTER ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS EXCLUDE
  REGEX "(/\\.[^/]*|(_test|_flexbuffers_generated_data)\\.cc)$")
list(REMOVE_ITEM ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/kernel_util.cc"
  ${ANET_MICRO_RUNTIME_TEST_SUPPORT_SRCS})

foreach(_backend IN ITEMS cmsis_nn esp_nn ethos_u hexagon xtensa)
  string(TOUPPER "${_backend}" _upper)
  set(_bdir "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/${_backend}")
  file(GLOB_RECURSE ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS_${_upper} CONFIGURE_DEPENDS
    "${_bdir}/*.cc" "${_bdir}/*.c" "${_bdir}/*.S" "${_bdir}/*.s")
  list(FILTER ANET_MICRO_RUNTIME_MICRO_KERNEL_SRCS_${_upper} EXCLUDE REGEX "(/\\.[^/]*|_test\\.(cc|c))$")
  file(GLOB_RECURSE ANET_MICRO_RUNTIME_MICRO_KERNEL_HDRS_${_upper} CONFIGURE_DEPENDS "${_bdir}/*.h")
  list(FILTER ANET_MICRO_RUNTIME_MICRO_KERNEL_HDRS_${_upper} EXCLUDE REGEX "(/\\.[^/]*|_test\\.h)$")
endforeach()

file(GLOB ANET_MICRO_RUNTIME_SIGNAL_SRCS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/signal/micro/kernels/*.cc"
  "${PROJECT_SOURCE_DIR}/signal/src/*.cc"
  "${PROJECT_SOURCE_DIR}/signal/src/kiss_fft_wrappers/*.cc")
list(FILTER ANET_MICRO_RUNTIME_SIGNAL_SRCS EXCLUDE
  REGEX "(/\\.[^/]*|(_test|_flexbuffers_generated_data)\\.cc)$")

# --- 3. Public Header Sets (FILE_SET HEADERS) ---------------------------------
file(GLOB ANET_MICRO_RUNTIME_MICRO_PUBLIC_HDRS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/signal/micro/kernels/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/arena_allocator/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/c/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/compression/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/internal/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/internal/reference/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/internal/reference/integer_ops/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/memory_planner/*.h"
  "${PROJECT_SOURCE_DIR}/anet_runtime/micro/schema/*.h")
list(FILTER ANET_MICRO_RUNTIME_MICRO_PUBLIC_HDRS EXCLUDE
  REGEX "(/\\.[^/]*|(_test|_test_helpers|_flexbuffers_generated_data)\\.h)$")
foreach(_src IN LISTS ANET_MICRO_RUNTIME_TEST_SUPPORT_SRCS)
  string(REGEX REPLACE "\\.cc$" ".h" _hdr "${_src}")
  list(REMOVE_ITEM ANET_MICRO_RUNTIME_MICRO_PUBLIC_HDRS "${_hdr}")
endforeach()

file(GLOB ANET_MICRO_RUNTIME_SIGNAL_PUBLIC_HDRS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/signal/src/*.h")
list(FILTER ANET_MICRO_RUNTIME_SIGNAL_PUBLIC_HDRS EXCLUDE REGEX "(/\\.[^/]*|_test\\.h)$")

# --- 4. Unit, Example, and Integration Test Registration ----------------------
function(_anet_micro_runtime_add_unit_tests)
  cmake_parse_arguments(ARG "" "PREFIX" "DIRS;LABELS;DEPS" ${ARGN})
  set(_globs "")
  foreach(_dir IN LISTS ARG_DIRS)
    list(APPEND _globs "${PROJECT_SOURCE_DIR}/${_dir}/*_test.cc")
  endforeach()
  file(GLOB _test_srcs CONFIGURE_DEPENDS ${_globs})
  list(FILTER _test_srcs EXCLUDE REGEX "/\\.[^/]*$")
  foreach(_src IN LISTS _test_srcs)
    cmake_path(GET _src STEM _stem)
    set(_assets "")
    set(_deps ${ARG_DEPS})
    if(_stem STREQUAL "memory_arena_threshold_test")
      if(CMAKE_CROSSCOMPILING OR ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS OR ANET_MICRO_RUNTIME_CO_PROCESSOR)
        continue()
      endif()
      set(_assets "${PROJECT_SOURCE_DIR}/anet_runtime/micro/models/keyword_scrambled.tflite")
    elseif(_stem STREQUAL "ethos_u_test")
      set(_assets "${PROJECT_SOURCE_DIR}/anet_runtime/micro/models/person_detect_vela.tflite")
    elseif(_stem STREQUAL "decompress_test")
      if(NOT ANET_MICRO_RUNTIME_ENABLE_COMPRESSION)
        continue()
      endif()
    elseif(_stem STREQUAL "kiss_fft_wrappers_test")
      list(APPEND _deps anet_micro_runtime::kissfft)
    endif()
    anet_micro_runtime_add_cc_test(
      NAME "${ARG_PREFIX}${_stem}"
      SRCS "${_src}"
      ASSETS ${_assets}
      DEPS ${_deps}
      LABELS ${ARG_LABELS})
  endforeach()
endfunction()

function(anet_micro_runtime_register_tests)
  _anet_micro_runtime_add_unit_tests(
    PREFIX "anet_micro_runtime_"
    DIRS
      anet_runtime/micro
      anet_runtime/micro/arena_allocator
      anet_runtime/micro/memory_planner
      anet_runtime/micro/testing
    LABELS unit core)
  _anet_micro_runtime_add_unit_tests(
    PREFIX "anet_micro_runtime_kernel_"
    DIRS anet_runtime/micro/kernels
    LABELS unit kernel)
  # The kernels' FlexBuffer test data are committed generated files; each generator is built and
  # its output compared with the committed file, so the data cannot drift from their source.
  if(NOT CMAKE_CROSSCOMPILING)
    set(_generator_dir "${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/test_data_generation")
    foreach(_data IN ITEMS circular_buffer detection_postprocess)
      set(_generator "anet_micro_runtime_generate_${_data}_flexbuffers_data")
      add_executable(${_generator} "${_generator_dir}/generate_${_data}_flexbuffers_data.cc")
      target_link_libraries(${_generator} PRIVATE anet_micro_runtime::test_support)
      add_test(NAME ${_generator}
        COMMAND "${CMAKE_COMMAND}"
          "-DGENERATOR=$<TARGET_FILE:${_generator}>"
          "-DCOMMITTED=${PROJECT_SOURCE_DIR}/anet_runtime/micro/kernels/${_data}_flexbuffers_generated_data.cc"
          -P "${PROJECT_SOURCE_DIR}/cmake/anet_micro_runtime_check_generated.cmake")
      set_tests_properties(${_generator} PROPERTIES LABELS "unit kernel")
    endforeach()
  endif()
  if(ANET_MICRO_RUNTIME_ENABLE_SIGNAL)
    _anet_micro_runtime_add_unit_tests(
      PREFIX "anet_micro_runtime_signal_"
      DIRS signal/micro/kernels signal/src signal/src/kiss_fft_wrappers
      DEPS anet_micro_runtime::signal
      LABELS unit signal)
  endif()

  if(ANET_MICRO_RUNTIME_BUILD_EXAMPLES)
    set(_ex "${PROJECT_SOURCE_DIR}/anet_runtime/micro/examples")
    anet_micro_runtime_add_cc_test(NAME anet_micro_runtime_detection_responder_test LABELS example
      SRCS
        "${_ex}/person_detection/detection_responder_test.cc"
        "${_ex}/person_detection/detection_responder.cc")
    anet_micro_runtime_add_cc_test(NAME anet_micro_runtime_hello_world_test LABELS example
      SRCS "${_ex}/hello_world/hello_world_test.cc"
      ASSETS
        "${_ex}/hello_world/models/hello_world_float.tflite"
        "${_ex}/hello_world/models/hello_world_int8.tflite")
    anet_micro_runtime_add_cc_test(NAME anet_micro_runtime_image_provider_test LABELS example
      SRCS
        "${_ex}/person_detection/image_provider_test.cc"
        "${_ex}/person_detection/image_provider.cc"
        "${_ex}/person_detection/model_settings.cc")
    anet_micro_runtime_add_cc_test(NAME anet_micro_runtime_person_detection_test LABELS example
      SRCS
        "${_ex}/person_detection/person_detection_test.cc"
        "${_ex}/person_detection/model_settings.cc"
      ASSETS
        "${_ex}/person_detection/testdata/no_person.bmp"
        "${_ex}/person_detection/testdata/person.bmp"
        "${PROJECT_SOURCE_DIR}/anet_runtime/micro/models/person_detect.tflite")
    if(ANET_MICRO_RUNTIME_ENABLE_SIGNAL)
      file(GLOB _ms_wavs CONFIGURE_DEPENDS "${_ex}/micro_speech/testdata/*.wav")
      anet_micro_runtime_add_cc_test(NAME anet_micro_runtime_micro_speech_test DEPS anet_micro_runtime::signal LABELS example
        SRCS "${_ex}/micro_speech/micro_speech_test.cc"
        ASSETS
          "${_ex}/micro_speech/models/audio_preprocessor_int8.tflite"
          "${_ex}/micro_speech/models/micro_speech_quantized.tflite"
          ${_ms_wavs})
    endif()
  endif()

  if(ANET_MICRO_RUNTIME_BUILD_INTEGRATION_TESTS AND ANET_MICRO_RUNTIME_ENABLE_SIGNAL)
    foreach(_op IN ITEMS add conv leaky_relu pad quantize strided_slice sub transpose_conv)
      set(_seanet_dir "${PROJECT_SOURCE_DIR}/anet_runtime/micro/integration_tests/seanet/${_op}")
      file(GLOB _seanet_assets CONFIGURE_DEPENDS
        "${_seanet_dir}/*.tflite" "${_seanet_dir}/*.csv")
      anet_micro_runtime_add_cc_test(
        NAME "anet_micro_runtime_seanet_${_op}_integration_test"
        SRCS
          "${_seanet_dir}/integration_tests.cc"
          "${PROJECT_SOURCE_DIR}/python/anet_runtime_micro/python_ops_resolver.cc"
        ASSETS ${_seanet_assets}
        DEPS anet_micro_runtime::signal
        LABELS integration seanet)
    endforeach()
  endif()
endfunction()
