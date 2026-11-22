# Corstone-320 with an Ethos-U85 (specs/0074, ETU-3). The console and the end of a run go through
# semihosting: the simulator (11.32.cs320_4) showed none of the image's UART0 writes at 0x48203000
# or 0x58203000 on any of its four UARTs (measured 2026-11-22). The NPU is at its secure address
# 0x50004000 on interrupt 16, and the memory layout is corstone320.ld.
set(ANET_MICRO_CORSTONE_LINKER_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/corstone320.ld")
set(ANET_MICRO_CORSTONE_DEFINITIONS
    "ANET_CORSTONE_SEMIHOSTING;ANET_CORSTONE_UART0_BASE=0x48203000UL;ANET_CORSTONE_NPU_BASE=0x50004000UL;ANET_CORSTONE_NPU_IRQ=16")
set(ANET_MICRO_DEVICE_HEADER_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
set(ANET_MICRO_DEVICE_HEADER "corstone320_device.h")
include("${CMAKE_CURRENT_LIST_DIR}/../ethos-u-common/corstone.cmake")
