# Turns an executable into an AN547 image: start-up code, memory map, semihosting console, and
# the heap allocator's entry points wrapped so that any heap use stops the run (MIC-15).
set(ANET_MICRO_DEVICE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")

set(ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS
  malloc free calloc realloc _malloc_r _free_r _calloc_r _realloc_r
  _Znwj _Znaj _ZdlPv _ZdaPv _ZdlPvj _ZdaPvj)

function(anet_micro_make_device_executable target)
  target_sources(${target} PRIVATE
    "${ANET_MICRO_DEVICE_DIRECTORY}/startup.c"
    "${ANET_MICRO_DEVICE_DIRECTORY}/heap_trap.c")
  set(wrap_options "")
  foreach(symbol IN LISTS ANET_MICRO_WRAPPED_ALLOCATOR_SYMBOLS)
    list(APPEND wrap_options "-Wl,--wrap=${symbol}")
  endforeach()
  target_link_options(${target} PRIVATE
    "-T${ANET_MICRO_DEVICE_DIRECTORY}/an547.ld"
    --specs=nano.specs
    --specs=rdimon.specs
    -nostartfiles
    "-Wl,-Map=$<TARGET_FILE:${target}>.map"
    ${wrap_options})
  # Each trap takes its entry point's parameters only to match its signature.
  set_source_files_properties("${ANET_MICRO_DEVICE_DIRECTORY}/heap_trap.c"
    TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS -Wno-unused-parameter)
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${ANET_MICRO_DEVICE_DIRECTORY}/an547.ld")
endfunction()

# The runtime's Cortex-M timer source reads the core's cycle counter through the device header
# its build names; the board's description is an547_device.h.
function(anet_micro_describe_device target)
  target_include_directories(${target} PRIVATE
    "${ANET_MICRO_DEVICE_DIRECTORY}"
    "${CMSIS_PATH}/CMSIS/Core/Include")
  target_compile_definitions(${target} PRIVATE
    CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE="an547_device.h")
endfunction()
