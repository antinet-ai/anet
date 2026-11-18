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

# Every input the fuzzer has ever found, run once with the sanitizers: each must be refused with a
# status or answered, with no report (specs/0070, HRD-11). `-runs=0` runs the corpus without
# fuzzing.
add_test(NAME anet_micro_fuzz_regression
  COMMAND anet_micro_fuzz_load_and_invoke -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression")
# LeakSanitizer runs only on Linux; macOS's AddressSanitizer refuses to start with it switched on.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(ANET_MICRO_DETECT_LEAKS 1)
else()
  set(ANET_MICRO_DETECT_LEAKS 0)
endif()
set_tests_properties(anet_micro_fuzz_regression PROPERTIES ENVIRONMENT
  "ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
