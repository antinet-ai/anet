cmake_minimum_required(VERSION 3.25)
project(anet_micro VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ANET_MICRO_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/micro"
    CACHE PATH "Folder filled by micro/scripts/fetch-third-party")
set(ANET_MICRO_KERNELS "reference" CACHE STRING "Kernel library: reference, cmsis_nn or esp_nn")
set_property(CACHE ANET_MICRO_KERNELS PROPERTY STRINGS reference cmsis_nn esp_nn)
option(ANET_MICRO_BUILD_TESTS "Build the anet-micro test program" ON)
option(ANET_MICRO_FUZZ "Build the libFuzzer target (clang only)" OFF)
option(ANET_MICRO_BUILD_REPLAY "Build the program that replays fuzz inputs (not with ANET_MICRO_FUZZ)" ON)
option(ANET_MICRO_DEVICE "Build for a device without an operating system (set by a toolchain)" OFF)

if(ANET_MICRO_DEVICE)
  enable_language(ASM)
  include("${ANET_MICRO_TARGET_SUPPORT}")
endif()

# ESP-IDF's C library headers declare ssize_t and the stdio cookie types only with GNU extensions,
# which ESP-IDF builds everything with (specs/0112).
if(ANET_MICRO_ESP32S3 OR ANET_MICRO_ESP32)
  set(CMAKE_CXX_EXTENSIONS ON)
endif()

foreach(item flatbuffers kissfft)
  if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/${item}")
    message(FATAL_ERROR
      "${ANET_MICRO_THIRD_PARTY}/${item} is missing: run micro/scripts/fetch-third-party")
  endif()
endforeach()

if(ANET_MICRO_KERNELS STREQUAL "cmsis_nn")
  if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/cmsis-nn")
    message(FATAL_ERROR "cmsis-nn is missing: run micro/scripts/fetch-third-party")
  endif()
  add_subdirectory("${ANET_MICRO_THIRD_PARTY}/cmsis-nn" cmsis-nn EXCLUDE_FROM_ALL SYSTEM)
  set(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
elseif(ANET_MICRO_KERNELS STREQUAL "esp_nn")
  # ESP-NN's kernels are Xtensa assembly built inside ESP-IDF, so only the esp32s3 settings, which
  # bring ESP-IDF in, may choose them (specs/0112, ES3-3).
  if(NOT ANET_MICRO_ESP32S3)
    message(FATAL_ERROR "ANET_MICRO_KERNELS=esp_nn needs micro/targets/esp32s3/settings.cmake")
  endif()
  set(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS "esp_nn" CACHE STRING "" FORCE)
  set(ANET_MICRO_RUNTIME_BACKEND_TARGETS "idf::esp-nn;idf::esp_timer" CACHE STRING "" FORCE)
elseif(ANET_MICRO_KERNELS STREQUAL "reference" AND (ANET_MICRO_ESP32S3 OR ANET_MICRO_ESP32))
  # The runtime is compiled against ESP-IDF's C library either way. With no ESP-IDF target linked
  # to it, CMake 4.0.3 refuses to generate ESP-IDF's xtensa component (found 2026-11-27), so the
  # reference build links ESP-IDF's timer as the ESP-NN build does.
  set(ANET_MICRO_RUNTIME_BACKEND_TARGETS "idf::esp_timer" CACHE STRING "" FORCE)
elseif(NOT ANET_MICRO_KERNELS STREQUAL "reference")
  message(FATAL_ERROR "ANET_MICRO_KERNELS must be reference, cmsis_nn or esp_nn")
endif()

# An NPU the device image drives (specs/0074, ETU-2): Arm's Ethos-U driver is built for the
# configuration named here and the runtime's Ethos-U kernel runs the operator Vela writes. Empty
# leaves the build as it was, with the operator registered but empty.
set(ANET_MICRO_NPU "" CACHE STRING
  "NPU of the device image: empty, ethos-u55-128, ethos-u65-256, ethos-u85-256 or stm32n6-neural-art")
set_property(CACHE ANET_MICRO_NPU PROPERTY STRINGS "" ethos-u55-128 ethos-u65-256 ethos-u85-256 stm32n6-neural-art)
set(ANET_MICRO_ETHOS_U OFF)
if(ANET_MICRO_NPU MATCHES "^ethos-u")
  set(ANET_MICRO_ETHOS_U ON)
endif()
if(ANET_MICRO_NPU)
  if(NOT ANET_MICRO_NPU MATCHES "^(ethos-u55-128|ethos-u65-256|ethos-u85-256|stm32n6-neural-art)$")
    message(FATAL_ERROR
      "ANET_MICRO_NPU must be empty, ethos-u55-128, ethos-u65-256, ethos-u85-256 or stm32n6-neural-art, not ${ANET_MICRO_NPU}")
  endif()
  if(NOT ANET_MICRO_DEVICE)
    message(FATAL_ERROR "ANET_MICRO_NPU needs a device build: use a target's toolchain file")
  endif()
endif()
if(ANET_MICRO_ETHOS_U)
  if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/ethos-u-core-driver")
    message(FATAL_ERROR "ethos-u-core-driver is missing: run micro/scripts/fetch-third-party")
  endif()
  set(ETHOSU_TARGET_NPU_CONFIG "${ANET_MICRO_NPU}" CACHE STRING "" FORCE)
  set(ETHOSU_LOG_SEVERITY "warning" CACHE STRING "" FORCE)
  add_subdirectory("${ANET_MICRO_THIRD_PARTY}/ethos-u-core-driver" ethos-u-core-driver EXCLUDE_FROM_ALL SYSTEM)
  set(ANET_MICRO_RUNTIME_CO_PROCESSOR "ethos_u" CACHE STRING "" FORCE)
endif()

set(ANET_MICRO_RUNTIME_FLATBUFFERS_DIR "${ANET_MICRO_THIRD_PARTY}/flatbuffers" CACHE PATH "" FORCE)
set(ANET_MICRO_RUNTIME_KISSFFT_DIR "${ANET_MICRO_THIRD_PARTY}/kissfft" CACHE PATH "" FORCE)
set(ANET_MICRO_RUNTIME_ENABLE_SIGNAL ON CACHE BOOL "" FORCE)
set(ANET_MICRO_RUNTIME_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ANET_MICRO_RUNTIME_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(runtime EXCLUDE_FROM_ALL SYSTEM)
if(ANET_MICRO_DEVICE)
  anet_micro_describe_device(anet_micro_runtime_micro)
endif()

set(ANET_MICRO_WARNINGS -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion -Werror)

# The device-side checks of a model's bytes, on every target: its signature (specs/0105 N6-3,
# specs/0112 ES3-6) through Monocypher's Ed25519 and SHA-512, fetched like the tier's other items,
# and the SHA-256 its records carry.
if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/monocypher")
  message(FATAL_ERROR "monocypher is missing: run micro/scripts/fetch-third-party")
endif()
add_library(anet_micro_model_signature STATIC
  src/model_signature.c
  src/sha256.cc
  "${ANET_MICRO_THIRD_PARTY}/monocypher/src/monocypher.c"
  "${ANET_MICRO_THIRD_PARTY}/monocypher/src/optional/monocypher-ed25519.c")
target_include_directories(anet_micro_model_signature
  PUBLIC src
  PRIVATE "${ANET_MICRO_THIRD_PARTY}/monocypher/src" "${ANET_MICRO_THIRD_PARTY}/monocypher/src/optional")
set_source_files_properties(src/model_signature.c src/sha256.cc PROPERTIES COMPILE_OPTIONS
  "${ANET_MICRO_WARNINGS}")

# The operators the image registers (specs/0133 BDG-2): every one unless a target names a list.
set(ANET_MICRO_OPERATOR_LIST "${CMAKE_CURRENT_SOURCE_DIR}/operators/all.txt"
    CACHE FILEPATH "File naming the operators the runtime registers")
set(ANET_MICRO_OPERATORS_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/operators_generated.cc")
add_custom_command(
  OUTPUT "${ANET_MICRO_OPERATORS_SOURCE}"
  COMMAND "${CMAKE_COMMAND}" -DLIST=${ANET_MICRO_OPERATOR_LIST}
          -DSCHEMA=${CMAKE_CURRENT_SOURCE_DIR}/runtime/anet_runtime/micro/schema/schema_generated.h
          -DOUTPUT=${ANET_MICRO_OPERATORS_SOURCE} -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/operator_list.cmake"
  DEPENDS "${ANET_MICRO_OPERATOR_LIST}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/operator_list.cmake"
  VERBATIM)

add_library(anet_micro STATIC
  src/anet_micro.cc
  src/model_check.cc
  src/subgraph_calls.cc
  "${ANET_MICRO_OPERATORS_SOURCE}"
  src/trees/trees.cc)
target_include_directories(anet_micro PUBLIC include PRIVATE src)
target_link_libraries(anet_micro PUBLIC anet_micro_runtime::micro anet_micro_runtime::signal
  PRIVATE anet_micro_model_signature)
target_compile_options(anet_micro PRIVATE ${ANET_MICRO_WARNINGS}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti>)

# ST's Neural-ART runtime, built bare-metal for relocatable models, and the backend that installs
# and runs them (specs/0105, N6-4, N6-5 and N6-8). The runtime is ST's, fetched and unedited, so its
# warnings are not the tier's.
if(ANET_MICRO_NPU STREQUAL "stm32n6-neural-art")
  set(ANET_MICRO_ST_NPU "${ANET_MICRO_THIRD_PARTY}/stm32n6/Middlewares/stedgeai-lib/Npu")
  if(NOT IS_DIRECTORY "${ANET_MICRO_ST_NPU}/ll_aton")
    message(FATAL_ERROR "stm32n6-npu-runtime is missing: run micro/scripts/fetch-third-party")
  endif()
  set(ANET_MICRO_ST_NPU_SOURCES "")
  foreach(source IN ITEMS ecloader.c ll_aton.c ll_aton_cipher.c ll_aton_dbgtrc.c ll_aton_debug.c
                          ll_aton_lib.c ll_aton_lib_sw_operators.c ll_aton_profiler.c
                          ll_aton_reloc_network.c ll_aton_rt_main.c ll_aton_runtime.c ll_aton_util.c
                          ll_sw_float.c ll_sw_integer.c)
    list(APPEND ANET_MICRO_ST_NPU_SOURCES "${ANET_MICRO_ST_NPU}/ll_aton/${source}")
  endforeach()
  list(APPEND ANET_MICRO_ST_NPU_SOURCES
    "${ANET_MICRO_ST_NPU}/Devices/STM32N6xx/npu_cache.c"
    "${ANET_MICRO_ST_NPU}/Devices/STM32N6xx/mcu_cache.c")
  add_library(anet_micro_n6_npu STATIC ${ANET_MICRO_ST_NPU_SOURCES} src/stm32n6/npu_backend.c)
  target_include_directories(anet_micro_n6_npu SYSTEM PUBLIC
    "${ANET_MICRO_ST_NPU}/ll_aton" "${ANET_MICRO_ST_NPU}/Devices/STM32N6xx" "${ANET_MICRO_ST_NPU}/../Inc")
  target_compile_definitions(anet_micro_n6_npu PUBLIC
    LL_ATON_PLATFORM=LL_ATON_PLAT_STM32N6
    LL_ATON_OSAL=LL_ATON_OSAL_BARE_METAL
    LL_ATON_RT_MODE=LL_ATON_RT_ASYNC
    LL_ATON_SW_FALLBACK
    LL_ATON_RT_RELOC
    LL_ATON_EB_DBG_INFO
    LL_ATON_DBG_BUFFER_INFO_EXCLUDED=1)
  target_link_libraries(anet_micro_n6_npu PUBLIC anet_micro_model_signature anet_micro_stm32n6_board)
  set_source_files_properties(${ANET_MICRO_ST_NPU_SOURCES} PROPERTIES COMPILE_OPTIONS
    "-std=gnu11;-w")
  set_source_files_properties(src/stm32n6/npu_backend.c PROPERTIES COMPILE_OPTIONS "${ANET_MICRO_WARNINGS}")
endif()

# The serial link's frames and its state record (specs/0112, ES3-7 and ES3-8), shared by every
# firmware that speaks the link, the chat firmware of specs/0113 included.
add_library(anet_micro_link_frames STATIC
  src/link/frames.c
  src/link/state_record.cc)
target_include_directories(anet_micro_link_frames PUBLIC src)
target_link_libraries(anet_micro_link_frames PUBLIC anet_micro_model_signature)
target_compile_options(anet_micro_link_frames PRIVATE ${ANET_MICRO_WARNINGS}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti>)

# The device side of the serial link (specs/0112, ES3-6 to ES3-9): two signed model slots and the
# requests that run them, on any target.
add_library(anet_micro_link STATIC
  src/link/service.cc
  src/link/service_requests.cc)
target_include_directories(anet_micro_link PUBLIC src)
target_link_libraries(anet_micro_link PUBLIC anet_micro anet_micro_link_frames)
target_compile_options(anet_micro_link PRIVATE ${ANET_MICRO_WARNINGS}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti>)

# English text to speech for boards with a speaker (specs/0125): an imported formant synthesizer
# compiled as one translation unit, so only anet_speech_say is seen outside it.
add_library(anet_micro_speech STATIC speech/anet_speech.c)
target_include_directories(anet_micro_speech PUBLIC speech)
target_compile_options(anet_micro_speech PRIVATE ${ANET_MICRO_WARNINGS})

enable_testing()

if(NOT ANET_MICRO_DEVICE)
  add_executable(anet_micro_speech_tests speech/tests/speech_tests.c)
  target_link_libraries(anet_micro_speech_tests PRIVATE anet_micro_speech)
  target_compile_options(anet_micro_speech_tests PRIVATE ${ANET_MICRO_WARNINGS})
  add_test(NAME anet_micro_speech_tests COMMAND anet_micro_speech_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/targets/esp32s3/chat/tests/story-openings.txt")
endif()

# The ESP32-S3's chat firmware (specs/0113) and its host checks, with Antinet Codon Beta.
set(ANET_CHAT_TEST_MODEL
  "${ANET_MICRO_THIRD_PARTY}/antinet-codon/antinet-codon-1.0.0-beta.1-54m-2bit.bin"
  CACHE FILEPATH "The chat model the host checks run")
set(ANET_MICRO_ESP32S3_IMAGE "decision" CACHE STRING
  "The ESP32-S3 image the build makes: decision (specs/0112) or chat (specs/0113)")
set_property(CACHE ANET_MICRO_ESP32S3_IMAGE PROPERTY STRINGS decision chat)
if(NOT ANET_MICRO_ESP32S3_IMAGE MATCHES "^(decision|chat)$")
  message(FATAL_ERROR "ANET_MICRO_ESP32S3_IMAGE must be decision or chat")
endif()
if(NOT ANET_MICRO_DEVICE OR (ANET_MICRO_ESP32S3 AND ANET_MICRO_ESP32S3_IMAGE STREQUAL "chat") OR
   (ANET_MICRO_ESP32 AND ANET_MICRO_ESP32_IMAGE STREQUAL "chat"))
  add_subdirectory(targets/esp32s3/chat)
endif()

include(cmake/embed.cmake)

if(ANET_MICRO_BUILD_TESTS)
  add_subdirectory(tests)
elseif(ANET_MICRO_STM32F401_IMAGE STREQUAL "link")
  add_subdirectory(targets/stm32f401-nucleo/firmware)
elseif(ANET_MICRO_ESP32)
  add_subdirectory(targets/esp32/chat/firmware)
elseif(ANET_MICRO_ESP32S3 AND ANET_MICRO_ESP32S3_IMAGE STREQUAL "chat")
  add_subdirectory(targets/esp32s3/chat/firmware)
elseif(ANET_MICRO_ESP32S3)
  add_subdirectory(targets/esp32s3/firmware)
endif()

if(ANET_MICRO_FUZZ)
  add_subdirectory(fuzz)
elseif(ANET_MICRO_BUILD_REPLAY)
  add_subdirectory(replay)
endif()
