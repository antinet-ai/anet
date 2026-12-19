include(CMakePackageConfigHelpers)

set(_anet_edge_lm_export_targets
    commonLibraryExt
    anetEdgeLmChatTemplate
    xgrammarCore
    anetEdgeLmCore
    anetEdgeLmBuilder
    anetEdgeLmCuteDsl
    NvInfer_anet_edge_lm_plugin)
foreach(_optional_target anet_edge_lm_cutedsl_dispatch
                         anet_edge_lm_cutedsl_cudart_shim)
  if(TARGET ${_optional_target})
    get_target_property(_optional_target_type ${_optional_target} TYPE)
    if(NOT _optional_target_type STREQUAL "INTERFACE_LIBRARY")
      list(APPEND _anet_edge_lm_export_targets ${_optional_target})
    endif()
  endif()
endforeach()
install(
  TARGETS ${_anet_edge_lm_export_targets}
  EXPORT AnetEdgeLmTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

get_property(_cutedsl_static_library GLOBAL
             PROPERTY ANET_EDGE_LM_CUTE_DSL_STATIC_LIBRARY)
install(FILES ${_cutedsl_static_library}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/anet_edge_lm)

set(_anet_edge_lm_programs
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
foreach(_anet_edge_lm_program IN LISTS _anet_edge_lm_programs)
  if(TARGET ${_anet_edge_lm_program})
    install(TARGETS ${_anet_edge_lm_program}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endforeach()

install(
  DIRECTORY ${CMAKE_SOURCE_DIR}/cpp/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/anet_edge_lm
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "*.hpp"
  PATTERN "*.cuh"
  PATTERN ".greptile" EXCLUDE
  PATTERN "safety_inference" EXCLUDE)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/3rdParty/nlohmannJson/include/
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
  ${CMAKE_CURRENT_LIST_DIR}/AnetEdgeLmConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLmConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLm)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLmConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

install(
  EXPORT AnetEdgeLmTargets
  FILE AnetEdgeLmTargets.cmake
  NAMESPACE AnetEdgeLm::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLm)
install(
  FILES ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLmConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/AnetEdgeLmConfigVersion.cmake
        ${CMAKE_SOURCE_DIR}/cmake/FindTensorRT.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetEdgeLm)
install(FILES ${CMAKE_SOURCE_DIR}/LICENSE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/AnetEdgeLm)
