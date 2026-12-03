# ESP-IDF v6.1.1 as a library of the micro build (specs/0112, ES3-2): the components the images
# need are built from IDF_PATH with this target's settings, ESP-NN is added as one more component,
# and each device executable becomes a flashable image with its bootloader and partition table.
set(ANET_MICRO_DEVICE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
# anet_esp_require.h, the check every Espressif image uses in place of ESP_ERROR_CHECK.
include_directories("${ANET_MICRO_DEVICE_DIRECTORY}")

if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/esp-nn")
  message(FATAL_ERROR "esp-nn is missing: run micro/scripts/fetch-third-party")
endif()

# The chat image (specs/0113) has its own partition table and settings over the shared ones.
set(ANET_MICRO_ESP32S3_PARTITIONS "${ANET_MICRO_DEVICE_DIRECTORY}/partitions.csv")
set(ANET_MICRO_ESP32S3_IMAGE_DEFAULTS "")
set(ANET_MICRO_ESP32S3_IMAGE_COMPONENTS "")
if(ANET_MICRO_ESP32S3_IMAGE STREQUAL "chat")
  set(ANET_MICRO_ESP32S3_PARTITIONS "${ANET_MICRO_DEVICE_DIRECTORY}/chat/firmware/partitions.csv")
  set(ANET_MICRO_ESP32S3_IMAGE_DEFAULTS "${ANET_MICRO_DEVICE_DIRECTORY}/chat/firmware/sdkconfig.defaults")
  # The status screen's driver is built only into a chat image that asks for it (specs/0121).
  if(ANET_CHAT_DISPLAY STREQUAL "ssd1306")
    set(ANET_MICRO_ESP32S3_IMAGE_COMPONENTS esp_lcd esp_driver_i2c)
  elseif(ANET_CHAT_DISPLAY STREQUAL "st7735s")
    set(ANET_MICRO_ESP32S3_IMAGE_COMPONENTS esp_driver_spi esp_driver_gpio)
  endif()
endif()

# Kconfig takes the partition table's path as a string, so it is written with this checkout's
# absolute path beside the build's sdkconfig.
set(ANET_MICRO_ESP32S3_PARTITION_DEFAULTS "${CMAKE_BINARY_DIR}/sdkconfig.partitions")
file(WRITE "${ANET_MICRO_ESP32S3_PARTITION_DEFAULTS}"
  "CONFIG_PARTITION_TABLE_CUSTOM_FILENAME=\"${ANET_MICRO_ESP32S3_PARTITIONS}\"\n")

include("$ENV{IDF_PATH}/tools/cmake/idf.cmake")
idf_build_component("${ANET_MICRO_THIRD_PARTY}/esp-nn")
idf_build_process(esp32s3
  COMPONENTS
    bootloader
    partition_table
    esptool_py
    esp_system
    esp_psram
    esp_timer
    esp_partition
    esp_driver_usb_serial_jtag
    freertos
    vfs
    spi_flash
    heap
    esp_rom
    esp_hw_support
    esp-nn
    ${ANET_MICRO_ESP32S3_IMAGE_COMPONENTS}
  SDKCONFIG "${CMAKE_BINARY_DIR}/sdkconfig"
  SDKCONFIG_DEFAULTS
    "${ANET_MICRO_DEVICE_DIRECTORY}/sdkconfig.defaults"
    ${ANET_MICRO_ESP32S3_IMAGE_DEFAULTS}
    "${ANET_MICRO_ESP32S3_PARTITION_DEFAULTS}"
  BUILD_DIR "${CMAKE_BINARY_DIR}")

function(anet_micro_make_device_executable target)
  target_sources(${target} PRIVATE "${ANET_MICRO_DEVICE_DIRECTORY}/console.c")
  target_link_libraries(${target} PRIVATE
    idf::freertos idf::esp_system idf::esp_timer idf::esp_psram idf::esp_driver_usb_serial_jtag
    idf::vfs)
  # The program's stack is console.c's array; its ends get the names the tests read.
  target_link_options(${target} PRIVATE
    "-Wl,--defsym=__stack_limit=anet_micro_program_stack"
    "-Wl,--defsym=__stack_top=anet_micro_program_stack+32768")
  # Test buffers too large for the internal RAM go to the PSRAM's zeroed section.
  target_compile_definitions(${target} PRIVATE
    ANET_MICRO_LARGE_BUFFER_SECTION=".ext_ram.bss.anet_micro")
  # ESP-IDF attaches its image and flash steps in the directory that ran idf_build_process, so the
  # call waits until the top-level directory is processed. A deferred call expands its arguments
  # when it runs, where ESP-IDF's own `target` variable names the chip, so the name is written in.
  cmake_language(EVAL CODE
    "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable [[${target}]])")
endfunction()

# The runtime needs no device description on this target: its timer and log are ESP-IDF's.
function(anet_micro_describe_device target)
endfunction()
