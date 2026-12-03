# ESP-IDF v6.1.1 as a library of the micro build for the original ESP32 (specs/0122, E32-1): the
# components the images need are built from IDF_PATH with this target's settings, and each device
# executable becomes a flashable image with its bootloader and partition table. The chip has no
# PSRAM and no vector unit, so no ESP-NN and no PSRAM component. It runs the chat firmware only.
set(ANET_MICRO_DEVICE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
# anet_esp_require.h, the check every Espressif image uses in place of ESP_ERROR_CHECK.
include_directories("${CMAKE_CURRENT_LIST_DIR}/../esp32s3")
# The link's frames are cut to 17 KiB here, which leaves the chat's context more of the chip's
# 520 KB of RAM; 17 KiB still holds the host's 16 KiB upload chunks and their offset.
add_compile_definitions(ANET_MICRO_LINK_MAX_PAYLOAD=17408)

# The chip runs the chat firmware only (specs/0122): its partition table and its settings over the
# shared ones.
set(ANET_MICRO_ESP32_IMAGE "chat" CACHE STRING "The ESP32 image the build makes: chat (specs/0122)")
if(NOT ANET_MICRO_ESP32_IMAGE STREQUAL "chat")
  message(FATAL_ERROR "ANET_MICRO_ESP32_IMAGE must be chat")
endif()
set(ANET_MICRO_ESP32_PARTITIONS "${ANET_MICRO_DEVICE_DIRECTORY}/chat/firmware/partitions.csv")
set(ANET_MICRO_ESP32_IMAGE_DEFAULTS "${ANET_MICRO_DEVICE_DIRECTORY}/chat/firmware/sdkconfig.defaults")

# Kconfig takes the partition table's path as a string, so it is written with this checkout's
# absolute path beside the build's sdkconfig.
set(ANET_MICRO_ESP32_PARTITION_DEFAULTS "${CMAKE_BINARY_DIR}/sdkconfig.partitions")
file(WRITE "${ANET_MICRO_ESP32_PARTITION_DEFAULTS}"
  "CONFIG_PARTITION_TABLE_CUSTOM_FILENAME=\"${ANET_MICRO_ESP32_PARTITIONS}\"\n")

include("$ENV{IDF_PATH}/tools/cmake/idf.cmake")
idf_build_process(esp32
  COMPONENTS
    bootloader
    partition_table
    esptool_py
    esp_system
    esp_timer
    esp_partition
    esp_driver_uart
    freertos
    vfs
    spi_flash
    heap
    esp_rom
    esp_hw_support
    esp_driver_spi
    esp_driver_gpio
    esp_driver_dac
  SDKCONFIG "${CMAKE_BINARY_DIR}/sdkconfig"
  SDKCONFIG_DEFAULTS
    "${ANET_MICRO_DEVICE_DIRECTORY}/sdkconfig.defaults"
    ${ANET_MICRO_ESP32_IMAGE_DEFAULTS}
    "${ANET_MICRO_ESP32_PARTITION_DEFAULTS}"
  BUILD_DIR "${CMAKE_BINARY_DIR}")

function(anet_micro_make_device_executable target)
  target_sources(${target} PRIVATE "${ANET_MICRO_DEVICE_DIRECTORY}/console.c")
  target_link_libraries(${target} PRIVATE
    idf::freertos idf::esp_system idf::esp_timer idf::esp_driver_uart idf::vfs)
  # The program's stack is console.c's array; its ends get the names the tests read.
  target_link_options(${target} PRIVATE
    "-Wl,--defsym=__stack_limit=anet_micro_program_stack"
    "-Wl,--defsym=__stack_top=anet_micro_program_stack+32768")
  # ESP-IDF attaches its image and flash steps in the directory that ran idf_build_process, so the
  # call waits until the top-level directory is processed.
  cmake_language(EVAL CODE
    "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL idf_build_executable [[${target}]])")
endfunction()

# The runtime needs no device description on this target: its timer and log are ESP-IDF's.
function(anet_micro_describe_device target)
endfunction()
