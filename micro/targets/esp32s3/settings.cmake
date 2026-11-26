# Espressif ESP32-S3 (Xtensa LX7 with SIMD) through ESP-IDF v6.1.1, used as a library of this build
# (specs/0112, ES3-2 and ES3-3). Read as an initial cache beside ESP-IDF's own toolchain file:
#
#   cmake -C micro/targets/esp32s3/settings.cmake \
#     -DCMAKE_TOOLCHAIN_FILE=$IDF_PATH/tools/cmake/toolchain-esp32s3.cmake ...
#
# ESP-IDF's toolchain file must be the toolchain file itself: it writes its compiler flags to
# response files only then, and otherwise takes the build to be one of its external projects.
set(ANET_MICRO_DEVICE ON CACHE BOOL "Build for a device without an operating system")
set(ANET_MICRO_ESP32S3 ON CACHE BOOL "The image is for the ESP32-S3 through ESP-IDF")
set(ANET_MICRO_KERNELS "esp_nn" CACHE STRING "Kernel library: reference or esp_nn")
set(ANET_MICRO_BUILD_REPLAY OFF CACHE BOOL "Build the program that replays fuzz inputs")
set(ANET_MICRO_TARGET_SUPPORT "${CMAKE_CURRENT_LIST_DIR}/device.cmake" CACHE FILEPATH
    "The target's device support")
