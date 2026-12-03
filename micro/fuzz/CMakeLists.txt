if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "ANET_MICRO_FUZZ needs clang for libFuzzer")
endif()

set(FUZZ_SANITIZERS -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined)
set(INSTRUMENTATION -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined)

# The runtime and the library are instrumented too, so a fault inside the runtime is caught where
# it happens rather than when it reaches our code.
foreach(instrumented anet_micro anet_micro_runtime_micro anet_micro_runtime_signal anet_micro_link
                     anet_micro_link_frames anet_micro_model_signature anet_micro_speech)
  target_compile_options(${instrumented} PRIVATE ${INSTRUMENTATION})
endforeach()

add_executable(anet_micro_fuzz_load_and_invoke load_and_invoke.cc
  "${PROJECT_SOURCE_DIR}/replay/run_input.cc")
target_include_directories(anet_micro_fuzz_load_and_invoke PRIVATE
  "${PROJECT_SOURCE_DIR}/replay" "${PROJECT_SOURCE_DIR}/src")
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

# Structure-aware targets that build a one-operator model around fuzzed operator inputs, so the
# Decode and detection post-processing kernels run on almost every input (specs/0076, FUP-2 and
# FUP-3).
foreach(structured_target decode detection_postprocess)
  set(fuzz_executable anet_micro_fuzz_${structured_target})
  add_executable(${fuzz_executable} ${structured_target}.cc built_model.cc
    "${PROJECT_SOURCE_DIR}/replay/run_input.cc")
  target_include_directories(${fuzz_executable} PRIVATE
    "${PROJECT_SOURCE_DIR}/replay" "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${fuzz_executable} PRIVATE anet_micro)
  target_compile_options(${fuzz_executable} PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
  target_link_options(${fuzz_executable} PRIVATE ${FUZZ_SANITIZERS})
endforeach()

# Every finding of the two structure-aware targets, minimised, run once with the sanitizers
# (specs/0076, FUP-4 and FUP-5).
add_test(NAME anet_micro_fuzz_decode_regression
  COMMAND anet_micro_fuzz_decode -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression-decode")
add_test(NAME anet_micro_fuzz_detection_regression
  COMMAND anet_micro_fuzz_detection_postprocess -runs=0
          "${CMAKE_CURRENT_SOURCE_DIR}/regression-detection")
set_tests_properties(anet_micro_fuzz_decode_regression anet_micro_fuzz_detection_regression
  PROPERTIES ENVIRONMENT
  "ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")

# Micro tree files (specs/0112, ES3-16): the loader's checks and the predictor on whatever loads.
add_executable(anet_micro_fuzz_trees trees.cc)
target_link_libraries(anet_micro_fuzz_trees PRIVATE anet_micro)
target_compile_options(anet_micro_fuzz_trees PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
target_link_options(anet_micro_fuzz_trees PRIVATE ${FUZZ_SANITIZERS})
add_test(NAME anet_micro_fuzz_trees_regression
  COMMAND anet_micro_fuzz_trees -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression-trees")
set_tests_properties(anet_micro_fuzz_trees_regression PROPERTIES ENVIRONMENT
  "ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")

# The device side of the serial link (specs/0112, ES3-8): raw bytes into the service, and fuzzed
# models signed with the test key so the loaders behind the signature check read them.
add_executable(anet_micro_fuzz_link link.cc)
target_include_directories(anet_micro_fuzz_link PRIVATE
  "${ANET_MICRO_THIRD_PARTY}/monocypher/src" "${ANET_MICRO_THIRD_PARTY}/monocypher/src/optional")
target_link_libraries(anet_micro_fuzz_link PRIVATE anet_micro_link)
target_compile_options(anet_micro_fuzz_link PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
target_link_options(anet_micro_fuzz_link PRIVATE ${FUZZ_SANITIZERS})
add_test(NAME anet_micro_fuzz_link_regression
  COMMAND anet_micro_fuzz_link -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression-link")
set_tests_properties(anet_micro_fuzz_link_regression PROPERTIES ENVIRONMENT
  "ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")

# The chat firmware's model file loader, Antinet Codon's tokenizer on user text, and the chat link
# over raw bytes (specs/0113, ES3C-11). The tokenizer and link targets read the model file named
# by ANET_CHAT_FUZZ_MODEL.
foreach(instrumented anet_chat_runtime anet_chat_link anet_chat_memory_board)
  target_compile_options(${instrumented} PRIVATE ${INSTRUMENTATION})
endforeach()
foreach(chat_target chat_loader chat_tokenizer chat_link)
  set(fuzz_executable anet_micro_fuzz_${chat_target})
  add_executable(${fuzz_executable} ${chat_target}.cc)
  target_link_libraries(${fuzz_executable} PRIVATE anet_chat_memory_board)
  target_compile_options(${fuzz_executable} PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
  target_link_options(${fuzz_executable} PRIVATE ${FUZZ_SANITIZERS})
endforeach()
# The story model's scored-piece tokenizer blob (specs/0122, E32-10) needs no model file.
add_executable(anet_micro_fuzz_chat_story_tokenizer chat_story_tokenizer.cc)
target_link_libraries(anet_micro_fuzz_chat_story_tokenizer PRIVATE anet_chat_runtime)
target_compile_options(anet_micro_fuzz_chat_story_tokenizer PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
target_link_options(anet_micro_fuzz_chat_story_tokenizer PRIVATE ${FUZZ_SANITIZERS})
foreach(chat_target chat_loader chat_tokenizer chat_link chat_story_tokenizer)
  string(REPLACE "_" "-" chat_corpus "${chat_target}")
  add_test(NAME anet_micro_fuzz_${chat_target}_regression
    COMMAND anet_micro_fuzz_${chat_target} -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression-${chat_corpus}")
  set_tests_properties(anet_micro_fuzz_${chat_target}_regression PROPERTIES ENVIRONMENT
    "ANET_CHAT_FUZZ_MODEL=${ANET_CHAT_TEST_MODEL};ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
endforeach()

# The speech synthesizer (specs/0125, SPK-3) speaks any bytes as text.
add_executable(anet_micro_fuzz_speech speech.cc)
target_link_libraries(anet_micro_fuzz_speech PRIVATE anet_micro_speech)
target_compile_options(anet_micro_fuzz_speech PRIVATE ${ANET_MICRO_WARNINGS} ${FUZZ_SANITIZERS})
target_link_options(anet_micro_fuzz_speech PRIVATE ${FUZZ_SANITIZERS})
add_test(NAME anet_micro_fuzz_speech_regression
  COMMAND anet_micro_fuzz_speech -runs=0 "${CMAKE_CURRENT_SOURCE_DIR}/regression-speech")
set_tests_properties(anet_micro_fuzz_speech_regression PROPERTIES ENVIRONMENT
  "ASAN_OPTIONS=detect_leaks=${ANET_MICRO_DETECT_LEAKS}:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
