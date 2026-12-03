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
  "${ANET_MICRO_DEVICE_DIRECTORY}"
  "${ANET_MICRO_STM32F4_DEVICE}/Include"
  "${CMSIS_PATH}/CMSIS/Core/Include")

# What the build makes: the tier's console programs (the suite and the board-families image,
# specs/0132) or the link firmware (specs/0133), whose RAM and flash leave room for neither the
# full frames nor every operator.
set(ANET_MICRO_STM32F401_IMAGE "console" CACHE STRING "The NUCLEO-F401RE image: console or link")
if(ANET_MICRO_STM32F401_IMAGE STREQUAL "link")
  # Four buffers of the largest payload take 16 KiB at 4 KiB (BDG-3).
  add_compile_definitions(ANET_MICRO_LINK_MAX_PAYLOAD=4100)
  set(ANET_MICRO_OPERATOR_LIST "${CMAKE_CURRENT_LIST_DIR}/../../operators/stm32f401-decisions.txt"
      CACHE FILEPATH "" FORCE)
elseif(NOT ANET_MICRO_STM32F401_IMAGE STREQUAL "console")
  message(FATAL_ERROR "ANET_MICRO_STM32F401_IMAGE must be console or link")
endif()

# The reset path, clock, console and faults every image shares (board.c), with ST's and Arm's
# headers read as system headers, so the tier's warnings apply to the board code and not to theirs.
function(anet_micro_stm32f4_board_object name)
  add_library(${name} OBJECT ${ARGN})
  target_include_directories(${name} SYSTEM PRIVATE ${ANET_MICRO_STM32F4_INCLUDES})
  target_compile_definitions(${name} PRIVATE STM32F401xE)
  target_compile_options(${name} PRIVATE ${ANET_MICRO_WARNINGS})
endfunction()

function(anet_micro_link_stm32f4_image target linker_script)
  target_sources(${target} PRIVATE "${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c")
  set(wrap_options "")
  foreach(symbol IN LISTS ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS)
    list(APPEND wrap_options "-Wl,--wrap=${symbol}")
  endforeach()
  target_link_options(${target} PRIVATE
    "-T${linker_script}"
    --specs=nano.specs
    --specs=nosys.specs
    # The image starts at its own Reset_Handler (board.c), not at the C library's start code.
    -nostartfiles
    "-Wl,-Map=$<TARGET_FILE:${target}>.map"
    ${wrap_options})
  # Each trap takes its entry point's parameters only to match its signature.
  set_source_files_properties("${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c"
    TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS -Wno-unused-parameter)
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${linker_script}")
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${CMAKE_OBJCOPY}" -O binary --gap-fill 0xFF "$<TARGET_FILE:${target}>" "$<TARGET_FILE:${target}>.bin"
    VERBATIM)
endfunction()

function(anet_micro_make_device_executable target)
  if(NOT TARGET anet_micro_stm32f4_console)
    anet_micro_stm32f4_board_object(anet_micro_stm32f4_console
      "${ANET_MICRO_DEVICE_DIRECTORY}/board.c" "${ANET_MICRO_DEVICE_DIRECTORY}/program_console.c")
  endif()
  target_link_libraries(${target} PRIVATE anet_micro_stm32f4_console)
  anet_micro_link_stm32f4_image(${target} "${ANET_MICRO_DEVICE_DIRECTORY}/stm32f401re.ld")
endfunction()

# The link firmware (specs/0133): the shared board code, the firmware's program and its own
# memory layout, which keeps the image clear of the state and slot sectors.
function(anet_micro_make_stm32f401_link_firmware target)
  anet_micro_stm32f4_board_object(anet_micro_stm32f4_link
    "${ANET_MICRO_DEVICE_DIRECTORY}/board.c" "${ANET_MICRO_DEVICE_DIRECTORY}/firmware/link_firmware.c")
  target_include_directories(anet_micro_stm32f4_link PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_compile_definitions(anet_micro_stm32f4_link PRIVATE
    ANET_MICRO_STM32F401_SERVICE_BYTES=${ANET_MICRO_STM32F401_SERVICE_BYTES}
    ANET_MICRO_STM32F401_ARENA_BYTES=${ANET_MICRO_STM32F401_ARENA_BYTES})
  target_link_libraries(${target} PRIVATE anet_micro_stm32f4_link)
  anet_micro_link_stm32f4_image(${target} "${ANET_MICRO_DEVICE_DIRECTORY}/stm32f401re_link.ld")
endfunction()

# The runtime's Cortex-M timer source reads the core's cycle counter through ST's device header.
function(anet_micro_describe_device target)
  target_include_directories(${target} SYSTEM PRIVATE ${ANET_MICRO_STM32F4_INCLUDES})
  target_compile_definitions(${target} PRIVATE STM32F401xE
    CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE="stm32f4xx.h")
endfunction()
