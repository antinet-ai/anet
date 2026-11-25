include(CMakePackageConfigHelpers)

set(_anet_edge_llm_export_targets
    commonLibraryExt
    anetEdgeLlmChatTemplate
    xgrammarCore
    anetEdgeLlmCore
    anetEdgeLlmBuilder
    anetEdgeLlmCuteDsl
    NvInfer_anet_edge_llm_plugin)
foreach(_optional_target anet_edge_llm_cutedsl_dispatch
                         anet_edge_llm_cutedsl_cudart_shim)
  if(TARGET ${_optional_target})
    get_target_property(_optional_target_type ${_optional_target} TYPE)
    if(NOT _optional_target_type STREQUAL "INTERFACE_LIBRARY")
      list(APPEND _anet_edge_llm_export_targets ${_optional_target})
    endif()
  endif()
endforeach()
install(
  TARGETS ${_anet_edge_llm_export_targets}
  EXPORT AnetEdgeLlmTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

get_property(_cutedsl_static_library GLOBAL
             PROPERTY ANET_EDGE_LLM_CUTE_DSL_STATIC_LIBRARY)
install(FILES ${_cutedsl_static_library}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/anet_edge_llm)

set(_anet_edge_llm_programs
    llm_build
    llm_inference
    llm_stream
    llm_bench
    visual_build
    audio_build
    action_build
    action_inference
    qwen3_tts_inference
    multistage_inference)
foreach(_anet_edge_llm_program IN LISTS _anet_edge_llm_programs)
  if(TARGET ${_anet_edge_llm_program})
    install(TARGETS ${_anet_edge_llm_program}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endforeach()

install(
  DIRECTORY ${CMAKE_SOURCE_DIR}/cpp/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/anet_edge_llm
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "*.hpp"
  PATTERN "*.cuh"
  PATTERN ".greptile" EXCLUDE
  PATTERN "safety_inference" EXCLUDE)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/3rdParty/nlohmannJson/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY ${CMAKE_SOURCE_DIR}/3rdParty/inja/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(ENABLE_NVTX_PROFILING)
  install(
    DIRECTORY ${NVTX_INCLUDE_DIR}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.hpp")
endif()

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/AnetEdgeLlmConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLlmConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLlm)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLlmConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

install(
  EXPORT AnetEdgeLlmTargets
  FILE AnetEdgeLlmTargets.cmake
  NAMESPACE AnetEdgeLlm::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLlm)
install(
  FILES ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLlmConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLlmConfigVersion.cmake
        ${CMAKE_SOURCE_DIR}/cmake/FindTensorRT.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLlm)
install(FILES ${CMAKE_SOURCE_DIR}/LICENSE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/AnetEdgeLlm)
