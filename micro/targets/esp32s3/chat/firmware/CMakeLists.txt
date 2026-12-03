# The ESP32-S3 chat firmware image (specs/0113): the chat link's service with Antinet Codon, built
# when the build is for the ESP32-S3, its tests are off and ANET_MICRO_ESP32S3_IMAGE is chat.
set(ANET_MICRO_DEVICE_KEY_FILE "" CACHE FILEPATH
  "The 32-byte device key the firmware verifies models with (anet-sign micro-model --public-out)")
set(ANET_CHAT_STEP_BOUND_MS 30000 CACHE STRING
  "Longest time one generation step may take before the task watchdog restarts the board")
set(ANET_CHAT_SERVICE_PRIORITY 1 CACHE STRING
  "FreeRTOS priority of the task that serves the link and generates replies; 1 is just above idle")
option(ANET_CHAT_PREFETCH "Prefetch the staged model through the data cache's autoload" ON)
set(ANET_CHAT_DISPLAY none CACHE STRING
  "The status screen (specs/0121): none, ssd1306 (128 x 64 over I2C) or st7735s (128 x 128 over SPI)")
set(ANET_CHAT_DISPLAY_SDA 8 CACHE STRING "GPIO of the SSD1306's I2C data line")
set(ANET_CHAT_DISPLAY_SCL 9 CACHE STRING "GPIO of the SSD1306's I2C clock line")
set(ANET_CHAT_DISPLAY_ADDRESS 0x3C CACHE STRING "The SSD1306's 7-bit I2C address")
set(ANET_CHAT_DISPLAY_CS 10 CACHE STRING "GPIO of the ST7735S's chip select (CS)")
set(ANET_CHAT_DISPLAY_DC 9 CACHE STRING "GPIO of the ST7735S's register or data select (RS)")
set(ANET_CHAT_DISPLAY_RST 8 CACHE STRING "GPIO of the ST7735S's reset (RST)")
set(ANET_CHAT_DISPLAY_SDI 11 CACHE STRING "GPIO of the ST7735S's SPI data line (SDI)")
set(ANET_CHAT_DISPLAY_CLK 12 CACHE STRING "GPIO of the ST7735S's SPI clock (CLK)")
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

if(ANET_CHAT_DISPLAY STREQUAL "ssd1306")
  set(display 1)
  set(display_pins ANET_CHAT_DISPLAY_SDA ANET_CHAT_DISPLAY_SCL)
  if(NOT ANET_CHAT_DISPLAY_ADDRESS MATCHES "^0x[0-7][0-9A-Fa-f]$")
    message(FATAL_ERROR
      "ANET_CHAT_DISPLAY_ADDRESS must be a 7-bit address such as 0x3C, not ${ANET_CHAT_DISPLAY_ADDRESS}")
  endif()
  set(display_sources screen/chat_screen.c screen/screen_font.c screen/panel_ssd1306.c)
  set(display_libraries idf::esp_lcd idf::esp_driver_i2c)
elseif(ANET_CHAT_DISPLAY STREQUAL "st7735s")
  set(display 2)
  set(display_pins ANET_CHAT_DISPLAY_CS ANET_CHAT_DISPLAY_DC ANET_CHAT_DISPLAY_RST
    ANET_CHAT_DISPLAY_SDI ANET_CHAT_DISPLAY_CLK)
  set(display_sources screen/chat_screen.c screen/screen_font.c screen/panel_st7735s.c)
  set(display_libraries idf::esp_driver_spi idf::esp_driver_gpio)
elseif(ANET_CHAT_DISPLAY STREQUAL "none")
  set(display 0)
  set(display_pins "")
  set(display_sources "")
  set(display_libraries "")
else()
  message(FATAL_ERROR "ANET_CHAT_DISPLAY must be none, ssd1306 or st7735s, not ${ANET_CHAT_DISPLAY}")
endif()
set(display_pin_numbers "")
foreach(pin IN LISTS display_pins)
  if(NOT "${${pin}}" MATCHES "^(0|[1-9][0-9]?)$" OR "${${pin}}" GREATER 48)
    message(FATAL_ERROR "${pin} must be an ESP32-S3 GPIO from 0 to 48, not ${${pin}}")
  endif()
  if("${${pin}}" IN_LIST display_pin_numbers)
    message(FATAL_ERROR "the status screen's pins need a GPIO each; ${pin} repeats ${${pin}}")
  endif()
  list(APPEND display_pin_numbers "${${pin}}")
endforeach()

add_executable(anet_chat_firmware chat_firmware.c board/chat_board.c ${diagnostics_source}
  ${display_sources} "${device_key_source}")
target_include_directories(anet_chat_firmware PRIVATE board screen)
target_link_libraries(anet_chat_firmware PRIVATE anet_chat_link
  idf::freertos idf::esp_system idf::esp_timer idf::esp_psram idf::esp_partition
  idf::esp_driver_usb_serial_jtag idf::vfs idf::heap ${display_libraries})
target_compile_definitions(anet_chat_firmware PRIVATE
  ANET_CHAT_STEP_BOUND_MS=${ANET_CHAT_STEP_BOUND_MS}u
  ANET_CHAT_SERVICE_PRIORITY=${ANET_CHAT_SERVICE_PRIORITY}
  ANET_CHAT_PREFETCH=${prefetch}
  ANET_CHAT_DIAGNOSTICS=${diagnostics}
  ANET_CHAT_DISPLAY=${display}
  ANET_CHAT_DISPLAY_SDA=${ANET_CHAT_DISPLAY_SDA}
  ANET_CHAT_DISPLAY_SCL=${ANET_CHAT_DISPLAY_SCL}
  ANET_CHAT_DISPLAY_ADDRESS=${ANET_CHAT_DISPLAY_ADDRESS}
  ANET_CHAT_DISPLAY_CS=${ANET_CHAT_DISPLAY_CS}
  ANET_CHAT_DISPLAY_DC=${ANET_CHAT_DISPLAY_DC}
  ANET_CHAT_DISPLAY_RST=${ANET_CHAT_DISPLAY_RST}
  ANET_CHAT_DISPLAY_SDI=${ANET_CHAT_DISPLAY_SDI}
  ANET_CHAT_DISPLAY_CLK=${ANET_CHAT_DISPLAY_CLK})
target_compile_options(anet_chat_firmware PRIVATE ${ANET_MICRO_WARNINGS})
# Every restart, a panic's included, switches the cache autoload off first (chat_firmware.c).
target_link_options(anet_chat_firmware PRIVATE "-Wl,--wrap=esp_restart_noos")
cmake_language(EVAL CODE
  "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable anet_chat_firmware)")
