cmake_minimum_required(VERSION 3.5.0)

include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/json.cmake)

# Built with exceptions, like minja_wrapper, so libanet_accel_rt holds a single variant of nlohmann's inline code
add_library(generative_config STATIC EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_SOURCE_DIR}/config_json_reader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/embedding_tables.cpp
)

set_target_properties(generative_config PROPERTIES
    CXX_STANDARD              17
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(generative_config PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})
target_link_libraries(generative_config
    PRIVATE
    anet_accel_rt_common
    nlohmann_json
)
