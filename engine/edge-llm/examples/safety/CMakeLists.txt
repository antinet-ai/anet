# QNX Safety admission requires application-level VM lifecycle coordination.
if(QNX_BUILD AND QNX_SAFE_CUDA)
  return()
endif()

add_executable(llm_inference_safe llm_inference_safe.cpp)
target_include_directories(llm_inference_safe PRIVATE "${CMAKE_SOURCE_DIR}/cpp")
target_include_directories(
  llm_inference_safe SYSTEM PRIVATE ${CUDA_INCLUDE_DIR}
                                    "${CMAKE_SOURCE_DIR}/3rdParty/stb")
target_link_libraries(
  llm_inference_safe PRIVATE anetEdgeLlmSafetyRuntime TensorRT::TensorRTSafe
                             ${CUDART_LIB} ${ANET_EDGE_LLM_SAFETY_CUDA_DRIVER})
set_target_properties(llm_inference_safe PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                    "${CMAKE_BINARY_DIR}/bin")
add_cross_build_link_options(llm_inference_safe)
anet_edge_llm_apply_qnx_warning_suppressions(llm_inference_safe)
