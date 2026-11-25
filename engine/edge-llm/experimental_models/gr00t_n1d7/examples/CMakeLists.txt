add_executable(gr00t_policy_build gr00t_policy_build.cpp)
target_link_libraries(
  gr00t_policy_build PRIVATE gr00tExperimental anetEdgeLlmBuilder anetEdgeLlmCore
                             commonLibraryExt ${NV_ONNX_PARSER_LIB})
target_include_directories(
  gr00t_policy_build PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${ONNX_PARSER_INCLUDE_DIR}
                             ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(gr00t_policy_build)

add_executable(gr00t_policy_inference gr00t_policy_inference.cpp)
target_link_libraries(gr00t_policy_inference
                      PRIVATE gr00tExperimental anetEdgeLlmCore commonLibraryExt)
target_include_directories(
  gr00t_policy_inference PRIVATE ${CMAKE_SOURCE_DIR}/cpp ${COMMON_INCLUDE_DIRS})
add_cross_build_link_options(gr00t_policy_inference)
