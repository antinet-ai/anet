# cmake/openvino.cmake
# OpenVINO runtime for the x86-64 CPU build in place of ONNX Runtime
# (specs/0037): Intel's archive, pinned in third-party.lock. Only the core, the
# ONNX reader, the three Intel device plugins and oneTBB are installed.

set(OPENVINO_ROOT_DIR ${CMAKE_SOURCE_DIR}/3rd/openvino-2026.4.1-x86_64/runtime)
set(OPENVINO_LIB_DIR ${OPENVINO_ROOT_DIR}/lib/intel64)
set(OPENVINO_TBB_LIB_DIR ${OPENVINO_ROOT_DIR}/3rdparty/tbb/lib)
if(NOT EXISTS ${OPENVINO_LIB_DIR}/libopenvino.so)
    message(FATAL_ERROR "The OpenVINO runtime is not in ${OPENVINO_ROOT_DIR}; run scripts/fetch-third-party")
endif()

# libopenvino needs oneTBB from the same archive; it is named to the linker
# here because the archive's libraries carry no path to find it themselves.
add_library(openvino_tbb SHARED IMPORTED)
set_target_properties(openvino_tbb PROPERTIES
    IMPORTED_LOCATION ${OPENVINO_TBB_LIB_DIR}/libtbb.so
)

add_library(openvino SHARED IMPORTED)
set_target_properties(openvino PROPERTIES
    IMPORTED_LOCATION ${OPENVINO_LIB_DIR}/libopenvino.so
    INTERFACE_INCLUDE_DIRECTORIES "${OPENVINO_ROOT_DIR}/include"
    INTERFACE_LINK_LIBRARIES openvino_tbb
)

# OpenVINO finds its plugins and the ONNX reader beside libopenvino, by their
# exact file names, so they are installed into the same directory.
install(DIRECTORY ${OPENVINO_LIB_DIR}/
    DESTINATION lib
    FILES_MATCHING
        PATTERN "libopenvino.so*"
        PATTERN "libopenvino_onnx_frontend.so*"
        PATTERN "libopenvino_intel_cpu_plugin.so"
        PATTERN "libopenvino_intel_gpu_plugin.so"
        PATTERN "libopenvino_intel_npu_plugin.so"
)
install(DIRECTORY ${OPENVINO_TBB_LIB_DIR}/
    DESTINATION lib
    FILES_MATCHING
        PATTERN "libtbb.so*"
        PATTERN "libtbbmalloc.so*"
        PATTERN "libhwloc.so*"
    PATTERN "cmake" EXCLUDE
    PATTERN "pkgconfig" EXCLUDE
)
