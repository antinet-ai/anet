# Corstone-300 with an Ethos-U55 (specs/0074, ETU-3). The imported Corstone-300 layout links at the
# non-secure addresses, booting from 0 with INITSVTOR=0, as the AN547 image of specs/0069 does; the
# platform addresses are the Corstone files' defaults (UART0 0x49303000, NPU 0x48102000, IRQ 56).
set(ANET_MICRO_CORSTONE_LINKER_SCRIPT
    "${CMAKE_CURRENT_LIST_DIR}/../../runtime/anet_runtime/micro/tools/toolchains/arm/corstonefvp/corstone300.ld")
set(ANET_MICRO_CORSTONE_DEFINITIONS "")
set(ANET_MICRO_DEVICE_HEADER_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../cortex-m55")
set(ANET_MICRO_DEVICE_HEADER "an547_device.h")
include("${CMAKE_CURRENT_LIST_DIR}/../ethos-u-common/corstone.cmake")
