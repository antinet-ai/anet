# Turns an executable into an STM32N6570-DK image (specs/0105, N6-2): ST's start-up and system
# files, the board bring-up, the HAL modules it uses, the memory layout, the semihosting console
# of the Cortex-M55 target and its heap trap (specs/0069 MIC-15).
set(ANET_MICRO_DEVICE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
set(ANET_MICRO_CORTEX_M55_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../cortex-m55")
set(ANET_MICRO_STM32N6_DRIVERS "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/micro/stm32n6/STM32Cube_FW_N6/Drivers")
set(ANET_MICRO_STM32N6_DEVICE "${ANET_MICRO_STM32N6_DRIVERS}/CMSIS/Device/ST/STM32N6xx")
set(ANET_MICRO_STM32N6_HAL "${ANET_MICRO_STM32N6_DRIVERS}/STM32N6xx_HAL_Driver")

set(ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS
  malloc free calloc realloc _malloc_r _free_r _calloc_r _realloc_r
  _Znwj _Znaj _ZdlPv _ZdaPv _ZdlPvj _ZdaPvj)

# What ST's device header and HAL need to know on every source that includes them.
set(ANET_MICRO_STM32N6_DEFINITIONS STM32N657xx USE_HAL_DRIVER)
set(ANET_MICRO_STM32N6_INCLUDES
  "${ANET_MICRO_DEVICE_DIRECTORY}"
  "${ANET_MICRO_STM32N6_DEVICE}/Include"
  # ST's default TrustZone partition (the image runs secure, with no non-secure world).
  "${ANET_MICRO_STM32N6_DEVICE}/Include/Templates"
  "${ANET_MICRO_STM32N6_HAL}/Inc"
  "${CMSIS_PATH}/CMSIS/Core/Include")

add_library(anet_micro_stm32n6_board STATIC
  "${ANET_MICRO_STM32N6_DEVICE}/Source/Templates/system_stm32n6xx_s.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_cacheaxi.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_cortex.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_gpio.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_pwr.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_pwr_ex.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_ramcfg.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_rcc.c"
  "${ANET_MICRO_STM32N6_HAL}/Src/stm32n6xx_hal_rcc_ex.c")
target_include_directories(anet_micro_stm32n6_board SYSTEM PUBLIC ${ANET_MICRO_STM32N6_INCLUDES})
target_compile_definitions(anet_micro_stm32n6_board PUBLIC ${ANET_MICRO_STM32N6_DEFINITIONS})
# ST's secure system file reaches the non-secure aliases of the core's registers, which the CMSIS
# core header declares only for code built with the security extension.
set_source_files_properties("${ANET_MICRO_STM32N6_DEVICE}/Source/Templates/system_stm32n6xx_s.c"
  TARGET_DIRECTORY anet_micro_stm32n6_board PROPERTIES COMPILE_OPTIONS -mcmse)

function(anet_micro_make_device_executable target)
  target_sources(${target} PRIVATE
    "${ANET_MICRO_STM32N6_DEVICE}/Source/Templates/gcc/startup_stm32n657xx.s"
    "${ANET_MICRO_DEVICE_DIRECTORY}/board.c"
    "${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c")
  target_link_libraries(${target} PRIVATE anet_micro_n6_npu anet_micro_stm32n6_board)
  set(wrap_options "")
  foreach(symbol IN LISTS ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS)
    list(APPEND wrap_options "-Wl,--wrap=${symbol}")
  endforeach()
  target_link_options(${target} PRIVATE
    "-T${ANET_MICRO_DEVICE_DIRECTORY}/stm32n657.ld"
    --specs=nano.specs
    --specs=rdimon.specs
    # The image starts at its own Reset_Handler (board.c), not at the C library's start code.
    -nostartfiles
    "-Wl,-Map=$<TARGET_FILE:${target}>.map"
    ${wrap_options})
  set_source_files_properties("${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c"
    TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS -Wno-unused-parameter)
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${ANET_MICRO_DEVICE_DIRECTORY}/stm32n657.ld")
endfunction()

# The runtime's Cortex-M timer source reads the core's cycle counter through ST's device header.
function(anet_micro_describe_device target)
  target_include_directories(${target} SYSTEM PRIVATE ${ANET_MICRO_STM32N6_INCLUDES})
  target_compile_definitions(${target} PRIVATE ${ANET_MICRO_STM32N6_DEFINITIONS}
    CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE="stm32n6xx.h")
endfunction()
