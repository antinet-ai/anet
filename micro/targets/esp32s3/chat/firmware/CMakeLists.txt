# The ESP32-S3 chat firmware image (specs/0113): the chat link's service with Antinet Codon, built
# when the build is for the ESP32-S3, its tests are off and ANET_MICRO_ESP32S3_IMAGE is chat.
set(ANET_MICRO_DEVICE_KEY_FILE "" CACHE FILEPATH
  "The 32-byte device key the firmware verifies models with (anet-sign micro-model --public-out)")
set(ANET_CHAT_STEP_BOUND_MS 30000 CACHE STRING
  "Longest time one generation step may take before the task watchdog restarts the board")
set(ANET_CHAT_SERVICE_PRIORITY 1 CACHE STRING
  "FreeRTOS priority of the task that serves the link and generates replies; 1 is just above idle")
option(ANET_CHAT_PREFETCH "Prefetch the staged model through the data cache's autoload" ON)
option(ANET_CHAT_DIAGNOSTICS "Measure read speeds and step timings at boot instead of serving silently (specs/0115)" OFF)

if(NOT ANET_MICRO_DEVICE_KEY_FILE OR NOT EXISTS "${ANET_MICRO_DEVICE_KEY_FILE}")
  message(FATAL_ERROR "the firmware needs ANET_MICRO_DEVICE_KEY_FILE, a 32-byte device key file")
endif()
file(SIZE "${ANET_MICRO_DEVICE_KEY_FILE}" device_key_size)
if(NOT device_key_size EQUAL 32)
  message(FATAL_ERROR "${ANET_MICRO_DEVICE_KEY_FILE} holds ${device_key_size} bytes, not 32")
endif()
foreach(number IN ITEMS ANET_CHAT_STEP_BOUND_MS ANET_CHAT_SERVICE_PRIORITY)
  if(NOT "${${number}}" MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "${number} must be a whole number above zero, not ${${number}}")
  endif()
endforeach()
if(ANET_CHAT_PREFETCH)
  set(prefetch 1)
else()
  set(prefetch 0)
endif()
if(ANET_CHAT_DIAGNOSTICS)
  set(diagnostics 1)
  set(diagnostics_source chat_diagnostics.c)
else()
  set(diagnostics 0)
  set(diagnostics_source "")
endif()

set(device_key_source "${CMAKE_CURRENT_BINARY_DIR}/anet_device_key.cc")
add_custom_command(
  OUTPUT "${device_key_source}"
  COMMAND "${CMAKE_COMMAND}" -DINPUT=${ANET_MICRO_DEVICE_KEY_FILE} -DOUTPUT=${device_key_source}
          -DSYMBOL=anet_device_key -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  DEPENDS "${ANET_MICRO_DEVICE_KEY_FILE}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  VERBATIM)

add_executable(anet_chat_firmware chat_firmware.c ${diagnostics_source} "${device_key_source}")
target_link_libraries(anet_chat_firmware PRIVATE anet_chat_link
  idf::freertos idf::esp_system idf::esp_timer idf::esp_psram idf::esp_partition
  idf::esp_driver_usb_serial_jtag idf::vfs idf::heap)
target_compile_definitions(anet_chat_firmware PRIVATE
  ANET_CHAT_STEP_BOUND_MS=${ANET_CHAT_STEP_BOUND_MS}u
  ANET_CHAT_SERVICE_PRIORITY=${ANET_CHAT_SERVICE_PRIORITY}
  ANET_CHAT_PREFETCH=${prefetch}
  ANET_CHAT_DIAGNOSTICS=${diagnostics})
target_compile_options(anet_chat_firmware PRIVATE ${ANET_MICRO_WARNINGS})
# Every restart, a panic's included, switches the cache autoload off first (chat_firmware.c).
target_link_options(anet_chat_firmware PRIVATE "-Wl,--wrap=esp_restart_noos")
cmake_language(EVAL CODE
  "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable anet_chat_firmware)")
