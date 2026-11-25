# The STM32N657 (Cortex-M55 with ST's Neural-ART NPU) on the STM32N6570-DK board (specs/0105,
# N6-2). Images are loaded by the debugger into AXISRAM1 and 2 in the board's development boot.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR cortex-m55)
set(CMAKE_C_COMPILER arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER arm-none-eabi-g++)
set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(ANET_MICRO_CPU_FLAGS "-mcpu=cortex-m55 -mfloat-abi=hard -mthumb")
set(CMAKE_C_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -ffunction-sections -fdata-sections")
set(CMAKE_CXX_FLAGS_INIT
    "${ANET_MICRO_CPU_FLAGS} -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -fno-threadsafe-statics")
set(CMAKE_ASM_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -x assembler-with-cpp")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -Wl,--gc-sections")

set(ANET_MICRO_DEVICE ON CACHE BOOL "Build for a device without an operating system" FORCE)
set(ANET_MICRO_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
set(ANET_MICRO_NPU "stm32n6-neural-art" CACHE STRING "" FORCE)
set(ANET_MICRO_RUNTIME_SYSTEM_TARGET "cortex_m_generic" CACHE STRING "" FORCE)
set(CMSIS_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/micro/cmsis-core" CACHE PATH "" FORCE)
set(ANET_MICRO_TARGET_SUPPORT "${CMAKE_CURRENT_LIST_DIR}/device.cmake" CACHE FILEPATH "" FORCE)
set(ANET_MICRO_BUILD_REPLAY OFF CACHE BOOL "" FORCE)
