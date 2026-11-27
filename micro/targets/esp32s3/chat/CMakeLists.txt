# Antinet Codon's chat runtime and the chat firmware's side of the link (specs/0113), built for
# the chat image and on the host for the chat tests, the parity tool and the fuzz targets.

add_library(anet_chat_runtime STATIC
  runtime/anet_chat.c
  runtime/anet_chat_kernels.c
  runtime/anet_chat_pack.c
  runtime/anet_chat_tok.c
  runtime/anet_dialogue.c)
target_include_directories(anet_chat_runtime PUBLIC runtime)
# No multiply-add contraction (GCC fuses into madd.s on Xtensa by default), so the board's floats
# are bit-identical to the host's and so are its replies (ES3C-10).
target_compile_options(anet_chat_runtime PRIVATE -ffp-contract=off -Wall -Wextra -Werror)

if(ANET_MICRO_ESP32S3)
  # The board's half: both cores, the PSRAM staging of the model's core and the cache prefetch.
  target_sources(anet_chat_runtime PRIVATE
    runtime/anet_chat_q2_simd.S
    firmware/components/anet_chat/anet_chat_dual.c
    firmware/components/anet_chat_stage/anet_chat_stage.c
    firmware/components/anet_chat_stage/anet_chat_boot.c)
  target_include_directories(anet_chat_runtime PUBLIC
    firmware/components/anet_chat/include firmware/components/anet_chat_stage/include)
  # The runtime's Xtensa paths and the board's IRAM placement are chosen by ESP_PLATFORM.
  target_compile_definitions(anet_chat_runtime PUBLIC ESP_PLATFORM)
  target_link_libraries(anet_chat_runtime PUBLIC
    idf::freertos idf::esp_partition idf::esp_timer idf::heap idf::esp_rom idf::esp_hw_support)
else()
  target_sources(anet_chat_runtime PRIVATE runtime/anet_chat_host_state.c)
  if(NOT APPLE)
    target_link_libraries(anet_chat_runtime PUBLIC m)
  endif()
endif()

add_library(anet_chat_link STATIC link/chat_link.cc link/chat_link_chat.cc)
target_include_directories(anet_chat_link PUBLIC link)
target_link_libraries(anet_chat_link PUBLIC anet_chat_runtime anet_micro_link_frames)
target_compile_options(anet_chat_link PRIVATE ${ANET_MICRO_WARNINGS}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti>)

if(NOT ANET_MICRO_DEVICE)
  if(NOT EXISTS "${ANET_CHAT_TEST_MODEL}")
    message(FATAL_ERROR "${ANET_CHAT_TEST_MODEL} is missing: run micro/scripts/fetch-third-party")
  endif()

  add_library(anet_chat_memory_board STATIC host/memory_board.cc)
  target_include_directories(anet_chat_memory_board PUBLIC host PRIVATE
    "${ANET_MICRO_THIRD_PARTY}/monocypher/src" "${ANET_MICRO_THIRD_PARTY}/monocypher/src/optional")
  target_link_libraries(anet_chat_memory_board PUBLIC anet_chat_link anet_micro_model_signature)
  target_compile_options(anet_chat_memory_board PRIVATE ${ANET_MICRO_WARNINGS})

  add_executable(anet_chat_host host/chat_host_main.cc)
  target_link_libraries(anet_chat_host PRIVATE anet_chat_memory_board)
  target_compile_options(anet_chat_host PRIVATE ${ANET_MICRO_WARNINGS})

  add_executable(anet_chat_tests tests/chat_link_tests.cc tests/chat_session.cc)
  target_link_libraries(anet_chat_tests PRIVATE anet_chat_memory_board)
  target_compile_options(anet_chat_tests PRIVATE ${ANET_MICRO_WARNINGS})
  add_test(NAME anet_chat_tests COMMAND anet_chat_tests "${ANET_CHAT_TEST_MODEL}")

  add_executable(anet_chat_kernel_tests tests/chat_kernel_tests.c)
  target_link_libraries(anet_chat_kernel_tests PRIVATE anet_chat_runtime)
  target_compile_options(anet_chat_kernel_tests PRIVATE -Wall -Wextra -Werror)
  add_test(NAME anet_chat_kernel_tests COMMAND anet_chat_kernel_tests "${ANET_CHAT_TEST_MODEL}")
endif()
