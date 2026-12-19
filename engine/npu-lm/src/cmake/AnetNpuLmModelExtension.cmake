# Defines the build interface for native model extensions. Only
# AutoModel/model_extension.h is public; other headers visible in a source-tree
# build are AnetNpuLm implementation details and are not part of this contract.
include_guard(GLOBAL)

# Define the interface consumed by an independently built model extension.
function(anet_npu_lm_add_model_extension_interface target)
    if(TARGET "${target}")
        message(FATAL_ERROR "Target '${target}' already exists")
    endif()
    get_filename_component(
        _anet_npu_lm_source_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)

    add_library("${target}" INTERFACE)
    target_include_directories("${target}" INTERFACE
        "$<BUILD_INTERFACE:${_anet_npu_lm_source_dir}/include>"
        "$<INSTALL_INTERFACE:include>")
    if(ANET_NPU_LM_USE_HRX)
        target_compile_definitions("${target}" INTERFACE ANET_NPU_LM_USE_HRX=1)
    endif()
    set_target_properties("${target}" PROPERTIES
        EXPORT_NAME ModelExtension)
endfunction()
