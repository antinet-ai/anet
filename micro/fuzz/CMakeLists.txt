if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "ANET_MICRO_FUZZ needs clang for libFuzzer")
endif()

set(FUZZ_SANITIZERS -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined)
set(INSTRUMENTATION -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined)

# The runtime and the library are instrumented too, so a fault inside the runtime is caught where
# it happens rather than when it reaches our code.
foreach(instrumented anet_micro anet_micro_runtime_micro anet_micro_runtime_signal)
  target_compile_options(${instrumented} PRIVATE ${INSTRUMENTATION})
endforeach()

add_executable(anet_micro_fuzz_load_and_invoke load_and_invoke.cc)
target_link_libraries(anet_micro_fuzz_load_and_invoke PRIVATE anet_micro)
target_compile_options(anet_micro_fuzz_load_and_invoke PRIVATE ${ANET_MICRO_WARNINGS}
  ${FUZZ_SANITIZERS})
target_link_options(anet_micro_fuzz_load_and_invoke PRIVATE ${FUZZ_SANITIZERS})
