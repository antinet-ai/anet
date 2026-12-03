# The original Espressif ESP32 (Xtensa LX6, no PSRAM, 4 MB of flash) through ESP-IDF v6.1.1, for
# its chat firmware (specs/0122), used
# as a library of this build (specs/0122, E32-1). Read as an initial cache beside ESP-IDF's own
# toolchain file:
#
#   cmake -C micro/targets/esp32/settings.cmake \
#     -DCMAKE_TOOLCHAIN_FILE=$IDF_PATH/tools/cmake/toolchain-esp32.cmake ...
set(ANET_MICRO_DEVICE ON CACHE BOOL "Build for a device without an operating system")
set(ANET_MICRO_ESP32 ON CACHE BOOL "The image is for the original ESP32 through ESP-IDF")
set(ANET_MICRO_KERNELS "reference" CACHE STRING "Kernel library: the reference kernels on this chip")
set(ANET_MICRO_BUILD_REPLAY OFF CACHE BOOL "Build the program that replays fuzz inputs")
set(ANET_MICRO_TARGET_SUPPORT "${CMAKE_CURRENT_LIST_DIR}/device.cmake" CACHE FILEPATH
    "The target's device support")
