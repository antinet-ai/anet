# The NUCLEO-F401RE's link firmware (specs/0133), with the site's device key built in: the board
# serves only models whose device signature verifies under it.
set(ANET_MICRO_DEVICE_KEY "" CACHE FILEPATH "The 32-byte device key the firmware verifies models under")
if(NOT EXISTS "${ANET_MICRO_DEVICE_KEY}")
  message(FATAL_ERROR "the link firmware needs ANET_MICRO_DEVICE_KEY, the site's 32-byte device key")
endif()
# The link service's storage and the arena; the link fails when they and the stack outgrow RAM.
set(ANET_MICRO_STM32F401_SERVICE_BYTES 20480 CACHE STRING "Bytes reserved for the link service")
set(ANET_MICRO_STM32F401_ARENA_BYTES 49152 CACHE STRING "Bytes of the model arena")

set(key_sources "")
anet_micro_embed_file(anet_device_key "${ANET_MICRO_DEVICE_KEY}" key_sources)
add_executable(anet_micro_stm32f401_link_firmware ${key_sources})
target_link_libraries(anet_micro_stm32f401_link_firmware PRIVATE anet_micro_link)
anet_micro_make_stm32f401_link_firmware(anet_micro_stm32f401_link_firmware)
