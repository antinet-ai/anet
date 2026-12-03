# Adds a source that holds one file's bytes as the array `symbol` to the list `sources_variable`.
function(anet_micro_embed_file symbol input sources_variable)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/${symbol}.cc")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -DINPUT=${input} -DOUTPUT=${output} -DSYMBOL=${symbol}
            -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${input}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    VERBATIM)
  set(${sources_variable} ${${sources_variable}} "${output}" PARENT_SCOPE)
endfunction()
