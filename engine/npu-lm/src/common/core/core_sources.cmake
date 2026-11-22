include("${CMAKE_CURRENT_LIST_DIR}/../models/models_sources.cmake")

set(ANET_NPU_LM_CORE_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/corelib_api.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/corelib_model.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/corelib_model_backend.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/corelib_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_ops.cpp"
    ${ANET_NPU_LM_MODELS_CORE_SOURCES})
