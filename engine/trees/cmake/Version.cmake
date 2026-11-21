function (write_version)
    message(STATUS "AnetTrees VERSION: ${PROJECT_VERSION}")
    configure_file(
            ${PROJECT_SOURCE_DIR}/cmake/version.h.in
            include/anet_trees/version.h)
endfunction (write_version)
