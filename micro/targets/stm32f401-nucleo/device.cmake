# Turns an executable into a NUCLEO-F401RE image (specs/0132, F4-2): the reset path, clock and
# console, the memory layout, the heap trap of the Cortex-M55 target (specs/0069 MIC-15), and a
# raw binary the ST-LINK drive flashes.
set(ANET_MICRO_DEVICE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
set(ANET_MICRO_CORTEX_M55_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../cortex-m55")
set(ANET_MICRO_STM32F4_DEVICE "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/micro/cmsis-device-f4")

if(NOT IS_DIRECTORY "${ANET_MICRO_STM32F4_DEVICE}/Include")
  message(FATAL_ERROR
    "${ANET_MICRO_STM32F4_DEVICE} is missing; run micro/scripts/fetch-third-party --item cmsis-device-f4")
endif()

set(ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS
  malloc free calloc realloc _malloc_r _free_r _calloc_r _realloc_r
  _Znwj _Znaj _ZdlPv _ZdaPv _ZdlPvj _ZdaPvj)

set(ANET_MICRO_STM32F4_INCLUDES
  "${ANET_MICRO_STM32F4_DEVICE}/Include"
  "${CMSIS_PATH}/CMSIS/Core/Include")

function(anet_micro_make_device_executable target)
  # ST's and Arm's headers are read as system headers, so the tier's warnings apply to the board
  # code and not to theirs.
  if(NOT TARGET anet_micro_stm32f4_board)
    add_library(anet_micro_stm32f4_board OBJECT "${ANET_MICRO_DEVICE_DIRECTORY}/board.c")
    target_include_directories(anet_micro_stm32f4_board SYSTEM PRIVATE ${ANET_MICRO_STM32F4_INCLUDES})
    target_compile_definitions(anet_micro_stm32f4_board PRIVATE STM32F401xE)
    target_compile_options(anet_micro_stm32f4_board PRIVATE ${ANET_MICRO_WARNINGS})
  endif()
  target_sources(${target} PRIVATE "${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c")
  target_link_libraries(${target} PRIVATE anet_micro_stm32f4_board)
  set(wrap_options "")
  foreach(symbol IN LISTS ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS)
    list(APPEND wrap_options "-Wl,--wrap=${symbol}")
  endforeach()
  target_link_options(${target} PRIVATE
    "-T${ANET_MICRO_DEVICE_DIRECTORY}/stm32f401re.ld"
    --specs=nano.specs
    --specs=nosys.specs
    # The image starts at its own Reset_Handler (board.c), not at the C library's start code.
    -nostartfiles
    "-Wl,-Map=$<TARGET_FILE:${target}>.map"
    ${wrap_options})
  # Each trap takes its entry point's parameters only to match its signature.
  set_source_files_properties("${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c"
    TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS -Wno-unused-parameter)
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${ANET_MICRO_DEVICE_DIRECTORY}/stm32f401re.ld")
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${CMAKE_OBJCOPY}" -O binary "$<TARGET_FILE:${target}>" "$<TARGET_FILE:${target}>.bin"
    VERBATIM)
endfunction()

# The runtime's Cortex-M timer source reads the core's cycle counter through ST's device header.
function(anet_micro_describe_device target)
  target_include_directories(${target} SYSTEM PRIVATE ${ANET_MICRO_STM32F4_INCLUDES})
  target_compile_definitions(${target} PRIVATE STM32F401xE
    CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE="stm32f4xx.h")
endfunction()
