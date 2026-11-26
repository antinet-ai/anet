# The ESP32-S3 firmware image (specs/0112): the link's service, built when the build is for the
# ESP32-S3 and its tests are off, since ESP-IDF builds one executable per build directory.
set(ANET_MICRO_DEVICE_KEY_FILE "" CACHE FILEPATH
  "The 32-byte device key the firmware verifies models with (anet-sign micro-model --public-out)")
set(ANET_MICRO_ESP32S3_INTERNAL_ARENA_BYTES 131072 CACHE STRING
  "Arena in internal RAM, tried first for each model")
set(ANET_MICRO_ESP32S3_EXTERNAL_ARENA_BYTES 4194304 CACHE STRING
  "Arena in PSRAM, for models whose arena does not fit in internal RAM")
set(ANET_MICRO_ESP32S3_SERVICE_PRIORITY 1 CACHE STRING
  "FreeRTOS priority of the task that serves the link and runs models; 1 is just above idle")

if(NOT ANET_MICRO_DEVICE_KEY_FILE OR NOT EXISTS "${ANET_MICRO_DEVICE_KEY_FILE}")
  message(FATAL_ERROR "the firmware needs ANET_MICRO_DEVICE_KEY_FILE, a 32-byte device key file")
endif()
file(SIZE "${ANET_MICRO_DEVICE_KEY_FILE}" device_key_size)
if(NOT device_key_size EQUAL 32)
  message(FATAL_ERROR "${ANET_MICRO_DEVICE_KEY_FILE} holds ${device_key_size} bytes, not 32")
endif()
foreach(number IN ITEMS ANET_MICRO_ESP32S3_INTERNAL_ARENA_BYTES ANET_MICRO_ESP32S3_EXTERNAL_ARENA_BYTES
                        ANET_MICRO_ESP32S3_SERVICE_PRIORITY)
  if(NOT "${${number}}" MATCHES "^[0-9]+$")
    message(FATAL_ERROR "${number} must be a whole number, not ${${number}}")
  endif()
endforeach()

set(device_key_source "${CMAKE_CURRENT_BINARY_DIR}/anet_device_key.cc")
add_custom_command(
  OUTPUT "${device_key_source}"
  COMMAND "${CMAKE_COMMAND}" -DINPUT=${ANET_MICRO_DEVICE_KEY_FILE} -DOUTPUT=${device_key_source}
          -DSYMBOL=anet_device_key -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  DEPENDS "${ANET_MICRO_DEVICE_KEY_FILE}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  VERBATIM)

add_executable(anet_micro_firmware firmware.c "${device_key_source}")
target_link_libraries(anet_micro_firmware PRIVATE anet_micro_link
  idf::freertos idf::esp_system idf::esp_timer idf::esp_psram idf::esp_partition
  idf::esp_driver_usb_serial_jtag idf::vfs)
target_compile_definitions(anet_micro_firmware PRIVATE
  ANET_MICRO_ESP32S3_INTERNAL_ARENA_BYTES=${ANET_MICRO_ESP32S3_INTERNAL_ARENA_BYTES}u
  ANET_MICRO_ESP32S3_EXTERNAL_ARENA_BYTES=${ANET_MICRO_ESP32S3_EXTERNAL_ARENA_BYTES}u
  ANET_MICRO_ESP32S3_SERVICE_PRIORITY=${ANET_MICRO_ESP32S3_SERVICE_PRIORITY}
  ANET_MICRO_ESP32S3_KERNELS_NAME="${ANET_MICRO_KERNELS}")
target_compile_options(anet_micro_firmware PRIVATE ${ANET_MICRO_WARNINGS})
cmake_language(EVAL CODE
  "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable anet_micro_firmware)")
