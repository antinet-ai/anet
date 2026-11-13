set(_ANET_VISION_RUNTIME_PATHS_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(anet_vision_configure_runtime_paths target_chip output_dir)
    string(TOLOWER "${target_chip}" normalized_target_chip)

    set(ANET_VISION_DEFAULT_DATA_DIR "/data/anet/vision")
    if(normalized_target_chip MATCHES "^(rk3576|rv1126b)$")
        set(ANET_VISION_DEFAULT_DATA_DIR "/userdata/anet/vision")
    endif()
    set(ANET_VISION_DEFAULT_APP_DATA_DIR "/opt/anet/vision")

    file(MAKE_DIRECTORY "${output_dir}")
    configure_file(
        "${_ANET_VISION_RUNTIME_PATHS_MODULE_DIR}/runtime-paths.env.in"
        "${output_dir}/runtime-paths.env"
        @ONLY
        NEWLINE_STYLE UNIX)
    configure_file(
        "${_ANET_VISION_RUNTIME_PATHS_MODULE_DIR}/RuntimePathsConfig.h.in"
        "${output_dir}/RuntimePathsConfig.h"
        @ONLY
        NEWLINE_STYLE UNIX)

    set(ANET_VISION_DEFAULT_DATA_DIR "${ANET_VISION_DEFAULT_DATA_DIR}" PARENT_SCOPE)
    set(ANET_VISION_DEFAULT_APP_DATA_DIR "${ANET_VISION_DEFAULT_APP_DATA_DIR}" PARENT_SCOPE)
    set(ANET_VISION_RUNTIME_PATHS_ENV "${output_dir}/runtime-paths.env" PARENT_SCOPE)
    set(ANET_VISION_RUNTIME_PATHS_INCLUDE_DIR "${output_dir}" PARENT_SCOPE)
endfunction()
