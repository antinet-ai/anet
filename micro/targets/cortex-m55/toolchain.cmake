# Cortex-M55 with Helium on Arm's MPS3 AN547 board image, run under QEMU (specs/0069, MIC-14).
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
set(CMAKE_ASM_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${ANET_MICRO_CPU_FLAGS} -Wl,--gc-sections")

set(ANET_MICRO_DEVICE ON CACHE BOOL "Build for a device without an operating system" FORCE)
set(ANET_MICRO_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
set(ANET_MICRO_RUNTIME_SYSTEM_TARGET "cortex_m_generic" CACHE STRING "" FORCE)
set(CMSIS_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/micro/cmsis-core" CACHE PATH "" FORCE)
set(CMAKE_CROSSCOMPILING_EMULATOR
    qemu-system-arm;-machine;mps3-an547;-nographic;-semihosting-config;enable=on,target=native;-kernel
    CACHE STRING "" FORCE)

set(ANET_MICRO_TARGET_SUPPORT "${CMAKE_CURRENT_LIST_DIR}/device.cmake" CACHE FILEPATH "" FORCE)
