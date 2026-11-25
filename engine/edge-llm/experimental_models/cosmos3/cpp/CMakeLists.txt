# Cosmos3 experimental runtime: links the core anet_edge_llm libraries (anetEdgeLlmCore,
# anetEdgeLlmBuilder) and only adds Cosmos3-specific code (policy runner, host UniPC
# scheduler, VAE-encoder runner, runtime orchestrator, component builder).

set(COSMOS3_CPP_SRCS
    action/cosmos3Kernels.cu action/cosmos3PolicyRunner.cpp
    action/cosmos3Scheduler.cpp builder/cosmos3Builder.cpp
    multimodal/cosmos3VaeEncoderRunner.cpp runtime/cosmos3Runtime.cpp)

add_library(cosmos3Experimental STATIC ${COSMOS3_CPP_SRCS})

# A static library only needs the core headers to compile; it does not link the
# core libraries (the executables do). Avoid a build-order dependency on the
# anetEdgeLlmCore / anetEdgeLlmBuilder targets so this library compiles independently of
# a core rebuild.
target_include_directories(
  cosmos3Experimental
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${COMMON_INCLUDE_DIRS}
          ${ONNX_PARSER_INCLUDE_DIR})
