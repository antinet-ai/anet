foreach(_required ANET_EDGE_LLM_BINARY_DIR ANET_EDGE_LLM_SOURCE_DIR ANET_EDGE_LLM_GENERATOR)
  if(NOT DEFINED ${_required})
    message(FATAL_ERROR "${_required} is required")
  endif()
endforeach()

# MSVC developer environment recorded when the SDK was configured.
if(ANET_EDGE_LLM_TOOLCHAIN_ENV)
  include("${ANET_EDGE_LLM_TOOLCHAIN_ENV}")
endif()

set(_test_root "${ANET_EDGE_LLM_BINARY_DIR}/installedApplicationsTest")
set(_install_dir "${_test_root}/install")
set(_build_dir "${_test_root}/build")
set(_plugin_loader_build_dir "${_test_root}/pluginLoaderBuild")
file(REMOVE_RECURSE "${_test_root}")

set(_install_command "${CMAKE_COMMAND}" --install "${ANET_EDGE_LLM_BINARY_DIR}"
                     --prefix "${_install_dir}")
if(ANET_EDGE_LLM_CONFIG)
  list(APPEND _install_command --config "${ANET_EDGE_LLM_CONFIG}")
endif()
execute_process(COMMAND ${_install_command} RESULT_VARIABLE _result)
if(_result)
  message(FATAL_ERROR "AnetEdgeLlm installation failed: ${_result}")
endif()

set(_configure_command
    "${CMAKE_COMMAND}" -S "${ANET_EDGE_LLM_SOURCE_DIR}/examples/cpp" -B
    "${_build_dir}" -G "${ANET_EDGE_LLM_GENERATOR}"
    "-DCMAKE_PREFIX_PATH=${_install_dir}")
if(ANET_EDGE_LLM_CONFIG)
  # Single-config generators: build the consumer like the package (MSVC rejects
  # mixing Debug and Release CRTs).
  list(APPEND _configure_command "-DCMAKE_BUILD_TYPE=${ANET_EDGE_LLM_CONFIG}")
endif()
if(TRT_PACKAGE_DIR)
  list(APPEND _configure_command "-DTRT_PACKAGE_DIR=${TRT_PACKAGE_DIR}")
endif()
if(CUDAToolkit_ROOT)
  list(APPEND _configure_command "-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}")
endif()
if(ANET_EDGE_LLM_CUDA_COMPILER)
  list(APPEND _configure_command
       "-DCMAKE_CUDA_COMPILER=${ANET_EDGE_LLM_CUDA_COMPILER}")
endif()
if(ANET_EDGE_LLM_CUDA_ARCHITECTURES)
  execute_process(
    COMMAND ${_configure_command}
            "-DCMAKE_CUDA_ARCHITECTURES=${ANET_EDGE_LLM_CUDA_ARCHITECTURES}"
    RESULT_VARIABLE _result)
else()
  execute_process(COMMAND ${_configure_command} RESULT_VARIABLE _result)
endif()
if(_result)
  message(FATAL_ERROR "Installed application configuration failed: ${_result}")
endif()

set(_build_command "${CMAKE_COMMAND}" --build "${_build_dir}")
if(ANET_EDGE_LLM_CONFIG)
  list(APPEND _build_command --config "${ANET_EDGE_LLM_CONFIG}")
endif()
execute_process(COMMAND ${_build_command} RESULT_VARIABLE _result)
if(_result)
  message(FATAL_ERROR "Installed application build failed: ${_result}")
endif()

if(WIN32)
  set(_executable_suffix ".exe")
else()
  set(_executable_suffix "")
endif()
set(_application_bin_dir "${_build_dir}/bin")
if(NOT EXISTS "${_application_bin_dir}/llm_inference${_executable_suffix}"
   AND ANET_EDGE_LLM_CONFIG)
  set(_application_bin_dir "${_build_dir}/bin/${ANET_EDGE_LLM_CONFIG}")
endif()
set(_application_names
    llm_build
    visual_build
    audio_build
    action_build
    llm_inference
    llm_bench
    action_inference
    qwen3_tts_inference)
if(NOT WIN32)
  list(APPEND _application_names llm_stream)
endif()
foreach(_application_name IN LISTS _application_names)
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" -E env
      "LD_LIBRARY_PATH=${_install_dir}/lib:$ENV{LD_LIBRARY_PATH}"
      "${_application_bin_dir}/${_application_name}${_executable_suffix}" --help
    RESULT_VARIABLE _result
    OUTPUT_QUIET ERROR_QUIET)
  if(_result)
    message(
      FATAL_ERROR "Installed ${_application_name} --help failed: ${_result}")
  endif()
endforeach()

# Verify that an out-of-tree consumer can find the installed plugin without
# ANET_EDGE_LLM_PLUGIN_PATH or an LD_LIBRARY_PATH entry for the AnetEdgeLlm SDK. This
# exercises both the imported Core target's RUNPATH and the loader's bare-name
# fallback; --help on the applications above does not load the plugin.
if(NOT WIN32)
  set(_plugin_loader_configure_command
      "${CMAKE_COMMAND}" -S
      "${ANET_EDGE_LLM_SOURCE_DIR}/unittests/cmake/pluginLoader" -B
      "${_plugin_loader_build_dir}" -G "${ANET_EDGE_LLM_GENERATOR}"
      "-DCMAKE_PREFIX_PATH=${_install_dir}")
  if(TRT_PACKAGE_DIR)
    list(APPEND _plugin_loader_configure_command
         "-DTRT_PACKAGE_DIR=${TRT_PACKAGE_DIR}")
  endif()
  if(CUDAToolkit_ROOT)
    list(APPEND _plugin_loader_configure_command
         "-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}")
  endif()
  execute_process(COMMAND ${_plugin_loader_configure_command}
                  RESULT_VARIABLE _result)
  if(_result)
    message(FATAL_ERROR "Plugin loader smoke configuration failed: ${_result}")
  endif()

  set(_plugin_loader_build_command "${CMAKE_COMMAND}" --build
                                   "${_plugin_loader_build_dir}")
  if(ANET_EDGE_LLM_CONFIG)
    list(APPEND _plugin_loader_build_command --config "${ANET_EDGE_LLM_CONFIG}")
  endif()
  execute_process(COMMAND ${_plugin_loader_build_command}
                  RESULT_VARIABLE _result)
  if(_result)
    message(FATAL_ERROR "Plugin loader smoke build failed: ${_result}")
  endif()

  set(_plugin_loader_bin_dir "${_plugin_loader_build_dir}")
  if(NOT EXISTS
     "${_plugin_loader_bin_dir}/plugin_loader_smoke${_executable_suffix}"
     AND ANET_EDGE_LLM_CONFIG)
    set(_plugin_loader_bin_dir "${_plugin_loader_build_dir}/${ANET_EDGE_LLM_CONFIG}")
  endif()
  set(_trt_runtime_paths)
  if(TRT_PACKAGE_DIR)
    list(APPEND _trt_runtime_paths "${TRT_PACKAGE_DIR}/lib"
         "${TRT_PACKAGE_DIR}/lib64")
  endif()
  list(JOIN _trt_runtime_paths ":" _trt_runtime_path)
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" -E env --unset=ANET_EDGE_LLM_PLUGIN_PATH
      "LD_LIBRARY_PATH=${_trt_runtime_path}"
      "${_plugin_loader_bin_dir}/plugin_loader_smoke${_executable_suffix}"
    RESULT_VARIABLE _result)
  if(_result)
    message(FATAL_ERROR "Installed plugin loader smoke failed: ${_result}")
  endif()
endif()
