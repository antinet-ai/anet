add_executable(pi05_policy_build pi05_policy_build.cpp)
target_link_libraries(
  pi05_policy_build PRIVATE pi05Experimental anetEdgeLlmBuilder anetEdgeLlmCore
                            commonLibraryExt ${NV_ONNX_PARSER_LIB})
target_include_directories(
  pi05_policy_build PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${ONNX_PARSER_INCLUDE_DIR}
                            ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(pi05_policy_build)

add_executable(pi05_policy_inference pi05_policy_inference.cpp
                                     pi05_inference_io.cpp)
target_link_libraries(
  pi05_policy_inference PRIVATE pi05Experimental anetEdgeLlmCore
                                anetEdgeLlmApplicationSupport commonLibraryExt)
target_include_directories(pi05_policy_inference PRIVATE ${CMAKE_SOURCE_DIR}/cpp
                                                         ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(pi05_policy_inference)
