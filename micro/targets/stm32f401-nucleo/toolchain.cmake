# The STM32F401RE (Cortex-M4F with the DSP extension and a single-precision FPU, no NPU) on the
# NUCLEO-F401RE board (specs/0132, F4-2). Images are flashed through the board's ST-LINK drive.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR cortex-m4)
set(CMAKE_C_COMPILER arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER arm-none-eabi-g++)
set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(ANET_MICRO_CPU_FLAGS "-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mthumb")
set(CMAKE_C_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -ffunction-sections -fdata-sections")
set(CMAKE_CXX_FLAGS_INIT
    "${ANET_MICRO_CPU_FLAGS} -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -fno-threadsafe-statics")
set(CMAKE_ASM_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -Wl,--gc-sections")

set(ANET_MICRO_DEVICE ON CACHE BOOL "Build for a device without an operating system" FORCE)
set(ANET_MICRO_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
set(ANET_MICRO_RUNTIME_SYSTEM_TARGET "cortex_m_generic" CACHE STRING "" FORCE)
set(CMSIS_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/micro/cmsis-core" CACHE PATH "" FORCE)
set(ANET_MICRO_TARGET_SUPPORT "${CMAKE_CURRENT_LIST_DIR}/device.cmake" CACHE FILEPATH "" FORCE)
set(ANET_MICRO_BUILD_REPLAY OFF CACHE BOOL "" FORCE)
# 512 KiB of flash holds the runtime with every operator only without the runtime's own error
# texts (62 KiB of strings, measured 2026-12-03), so its kernels report failures by status alone
# here; the tier's own refusals keep their texts (specs/0132).
set(ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS ON CACHE BOOL "" FORCE)
set(ANET_MICRO_TARGET_NAME "stm32f401-nucleo" CACHE STRING "" FORCE)
# The clock board.c sets; the board-families image turns cycle counts into microseconds with it.
set(ANET_MICRO_CORE_CLOCK_HZ 84000000 CACHE STRING "" FORCE)

# 96 KiB of RAM holds neither the person detection model's arena, the link tests' 200 KiB service
# buffer nor a million-byte digest input (specs/0132, F4-4).
set(ANET_MICRO_TEST_SMALL_RAM ON CACHE BOOL "" FORCE)
