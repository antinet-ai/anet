add_executable(cosmos3_policy_build cosmos3_policy_build.cpp)
target_link_libraries(
  cosmos3_policy_build PRIVATE cosmos3Experimental anetEdgeLlmBuilder anetEdgeLlmCore
                               commonLibraryExt ${NV_ONNX_PARSER_LIB})
target_include_directories(
  cosmos3_policy_build
  PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${ONNX_PARSER_INCLUDE_DIR}
          ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(cosmos3_policy_build)

add_executable(cosmos3_policy_inference cosmos3_policy_inference.cpp)
target_link_libraries(
  cosmos3_policy_inference PRIVATE cosmos3Experimental anetEdgeLlmCore
                                   anetEdgeLlmApplicationSupport commonLibraryExt)
target_include_directories(
  cosmos3_policy_inference PRIVATE ${CMAKE_SOURCE_DIR}/cpp
                                   ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(cosmos3_policy_inference)
