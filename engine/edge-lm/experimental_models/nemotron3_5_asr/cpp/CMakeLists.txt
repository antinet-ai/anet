# Nemotron-3.5-ASR experimental runtime: only the model-specific inference
# runtime (greedy RNN-T transducer loop over the encoder + step engines). Shared
# infrastructure it depends on (mel front-end, tokenizer, row-wise argmax
# kernel) stays in the core libraries and is provided at link time by the
# executables.

set(NEMOTRON_ASR_CPP_SRCS runtime/nemotronAsrRuntime.cpp)

add_library(nemotronAsrExperimental STATIC ${NEMOTRON_ASR_CPP_SRCS})
set_target_properties(nemotronAsrExperimental
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

# A static library only needs the core headers to compile; it does not link the
# core libraries (the executables do). Avoid a build-order dependency on the
# core targets so this library compiles independently of a core rebuild.
target_include_directories(
  nemotronAsrExperimental
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${COMMON_INCLUDE_DIRS})
