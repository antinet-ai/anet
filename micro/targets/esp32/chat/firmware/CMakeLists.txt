# The original ESP32's chat firmware image (specs/0122): the chat link's service with Antinet Codon
# Story, built when the build is for the original ESP32, its tests are off and ANET_MICRO_ESP32_IMAGE
# is chat.
set(ANET_MICRO_DEVICE_KEY_FILE "" CACHE FILEPATH
  "The 32-byte device key the firmware verifies models with (anet-sign micro-model --public-out)")
set(ANET_CHAT_STEP_BOUND_MS 30000 CACHE STRING
  "Longest time one generation step may take before the task watchdog restarts the board")
set(ANET_CHAT_SERVICE_PRIORITY 1 CACHE STRING
  "FreeRTOS priority of the task that serves the link and generates replies; 1 is just above idle")

set(ANET_CHAT_DISPLAY none CACHE STRING
  "The board's screen (specs/0123): none or tft320x240 (the 320 x 240 SPI TFT built onto the board)")
if(ANET_CHAT_DISPLAY STREQUAL "tft320x240")
  set(display 3)
  set(screen_directory "${PROJECT_SOURCE_DIR}/targets/esp32s3/chat/firmware/screen")
  set(display_sources "${screen_directory}/chat_screen.c" "${screen_directory}/screen_font.c"
    "${screen_directory}/panel_tft320x240.c")
  set(display_libraries idf::esp_driver_spi idf::esp_driver_gpio)
  # The stories the board writes on its own start from these openings (specs/0124).
  set(story_openings "${PROJECT_SOURCE_DIR}/targets/esp32s3/chat/tests/story-openings.txt")
  set(story_openings_source "${CMAKE_CURRENT_BINARY_DIR}/anet_story_openings.cc")
  add_custom_command(
    OUTPUT "${story_openings_source}"
    COMMAND "${CMAKE_COMMAND}" -DINPUT=${story_openings} -DOUTPUT=${story_openings_source}
            -DSYMBOL=anet_story_openings -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${story_openings}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    VERBATIM)
  list(APPEND display_sources "${story_openings_source}")
elseif(ANET_CHAT_DISPLAY STREQUAL "none")
  set(display 0)
  set(screen_directory "")
  set(display_sources "")
  set(display_libraries "")
else()
  message(FATAL_ERROR "ANET_CHAT_DISPLAY must be none or tft320x240 on the original ESP32, not ${ANET_CHAT_DISPLAY}")
endif()

option(ANET_CHAT_SPEECH "Read the stories aloud through the board's speaker (specs/0125)" OFF)
if(ANET_CHAT_SPEECH)
  if(NOT ANET_CHAT_DISPLAY STREQUAL "tft320x240")
    message(FATAL_ERROR "ANET_CHAT_SPEECH needs the board's screen (ANET_CHAT_DISPLAY=tft320x240)")
  endif()
  set(speech 1)
  set(speech_sources speech_board.c)
  set(speech_libraries anet_micro_speech idf::esp_driver_dac)
else()
  set(speech 0)
  set(speech_sources "")
  set(speech_libraries "")
endif()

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

set(device_key_source "${CMAKE_CURRENT_BINARY_DIR}/anet_device_key.cc")
add_custom_command(
  OUTPUT "${device_key_source}"
  COMMAND "${CMAKE_COMMAND}" -DINPUT=${ANET_MICRO_DEVICE_KEY_FILE} -DOUTPUT=${device_key_source}
          -DSYMBOL=anet_device_key -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  DEPENDS "${ANET_MICRO_DEVICE_KEY_FILE}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
  VERBATIM)

set(shared_board "${PROJECT_SOURCE_DIR}/targets/esp32s3/chat/firmware/board")
add_executable(anet_chat_firmware chat_firmware.c "${shared_board}/chat_board.c" ${display_sources}
  ${speech_sources}
  "${device_key_source}")
target_include_directories(anet_chat_firmware PRIVATE "${shared_board}" ${screen_directory})
target_link_libraries(anet_chat_firmware PRIVATE anet_chat_link
  idf::freertos idf::esp_system idf::esp_timer idf::esp_partition idf::esp_driver_uart idf::heap
  ${display_libraries} ${speech_libraries})
target_compile_definitions(anet_chat_firmware PRIVATE
  ANET_CHAT_DISPLAY=${display}
  ANET_CHAT_SPEECH=${speech}
  ANET_CHAT_STEP_BOUND_MS=${ANET_CHAT_STEP_BOUND_MS}u
  ANET_CHAT_SERVICE_PRIORITY=${ANET_CHAT_SERVICE_PRIORITY})
target_compile_options(anet_chat_firmware PRIVATE ${ANET_MICRO_WARNINGS})
cmake_language(EVAL CODE
  "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable anet_chat_firmware)")
