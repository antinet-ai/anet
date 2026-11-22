# Turns an executable into a Corstone simulator image with an Ethos-U NPU (specs/0074, ETU-3): the
# imported Corstone start-up, system set-up (which registers the NPU and enables its interrupt
# before main) and UART syscalls, the console, the fixed semaphore pool, and the heap trap of
# specs/0069 MIC-15. The imported start-up hands over to the C library's _start, so the image links
# with the library's start files. A target's device.cmake sets, before including this file:
#   ANET_MICRO_CORSTONE_LINKER_SCRIPT   the image's memory layout
#   ANET_MICRO_CORSTONE_DEFINITIONS     the platform's UART, NPU base and NPU interrupt
#   ANET_MICRO_DEVICE_HEADER_DIRECTORY  and ANET_MICRO_DEVICE_HEADER, the core's CMSIS description
set(ANET_MICRO_CORSTONE_DIRECTORY
    "${CMAKE_CURRENT_LIST_DIR}/../../runtime/anet_runtime/micro/tools/toolchains/arm/corstonefvp")
set(ANET_MICRO_ETHOS_U_COMMON_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
set(ANET_MICRO_CORTEX_M55_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../cortex-m55")

set(ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS
  malloc free calloc realloc _malloc_r _free_r _calloc_r _realloc_r
  _Znwj _Znaj _ZdlPv _ZdaPv _ZdlPvj _ZdaPvj)

function(anet_micro_make_device_executable target)
  set(corstone_sources
    "${ANET_MICRO_CORSTONE_DIRECTORY}/corstone_startup.c"
    "${ANET_MICRO_CORSTONE_DIRECTORY}/corstone_system.c"
    "${ANET_MICRO_CORSTONE_DIRECTORY}/corstone_syscalls.cc")
  target_sources(${target} PRIVATE
    ${corstone_sources}
    "${ANET_MICRO_ETHOS_U_COMMON_DIRECTORY}/console.c"
    "${ANET_MICRO_ETHOS_U_COMMON_DIRECTORY}/npu_semaphores.c"
    "${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c")
  target_link_libraries(${target} PRIVATE ethosu_core_driver)
  # The imported Corstone files and each trap's unused parameters are built without the tier's
  # warnings-as-errors set, which they were not written for; the vector table fills every
  # interrupt with the default handler and then sets the NPU's. The image writes to the UART
  # directly and never uses stdio, whose buffers come from the heap the image forbids.
  set_source_files_properties(${corstone_sources} "${ANET_MICRO_CORTEX_M55_DIRECTORY}/heap_trap.c"
    TARGET_DIRECTORY ${target} PROPERTIES
      COMPILE_OPTIONS "-Wno-unused-parameter;$<$<COMPILE_LANGUAGE:C>:-Wno-override-init>"
      COMPILE_DEFINITIONS "ANET_MICRO_DEVICE_WITHOUT_STDIO;${ANET_MICRO_CORSTONE_DEFINITIONS}")
  set(wrap_options "")
  foreach(symbol IN LISTS ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS)
    list(APPEND wrap_options "-Wl,--wrap=${symbol}")
  endforeach()
  target_link_options(${target} PRIVATE
    "-T${ANET_MICRO_CORSTONE_LINKER_SCRIPT}"
    --specs=nano.specs
    "-Wl,-Map=$<TARGET_FILE:${target}>.map"
    # The stack test of specs/0076 reads the AN547 script's names for the stack's ends.
    "-Wl,--defsym=__stack_top=__StackTop"
    "-Wl,--defsym=__stack_limit=__STACK_LIMIT"
    ${wrap_options})
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${ANET_MICRO_CORSTONE_LINKER_SCRIPT}")
endfunction()

# The runtime's Cortex-M timer source reads the core's cycle counter through the device header its
# build names.
function(anet_micro_describe_device target)
  target_include_directories(${target} PRIVATE
    "${ANET_MICRO_DEVICE_HEADER_DIRECTORY}"
    "${CMSIS_PATH}/CMSIS/Core/Include")
  target_compile_definitions(${target} PRIVATE
    CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE="${ANET_MICRO_DEVICE_HEADER}")
endfunction()
