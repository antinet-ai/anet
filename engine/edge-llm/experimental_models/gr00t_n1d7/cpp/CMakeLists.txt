# GR00T N1.7 experimental runtime: the component builder for the ONNX route, the
# vision front end, the policy runner, the device-side Euler update and the
# chain that ties them together. The ONNX-less route (anet-edge-llm-build)
# writes the same engine bundle from Python.

set(GR00T_CPP_SRCS
    builder/gr00tBuilder.cpp action/gr00tPolicyRunner.cpp
    action/gr00tPolicy.cpp multimodal/gr00tVisualRunner.cpp
    runtime/gr00tRuntime.cpp action/gr00tKernels.cu)

add_library(gr00tExperimental STATIC ${GR00T_CPP_SRCS})

# A static library only needs the core headers to compile; the executables link
# the core libraries. Avoids a build-order dependency on a core rebuild.
target_include_directories(
  gr00tExperimental
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${COMMON_INCLUDE_DIRS}
          ${ONNX_PARSER_INCLUDE_DIR})
