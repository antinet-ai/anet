cmake_minimum_required(VERSION 3.5.0)

include(${ANET_ACCEL_EXTERNALS_CMAKE_SCRIPTS}/protobuf.cmake)

protobuf_generate_cpp(PROTO_GENERATIVE_SRC PROTO_GENERATIVE_HEADER generative_scheme.proto)
get_filename_component(PROTO_HEADER_DIRECTORY ${PROTO_GENERATIVE_HEADER} DIRECTORY)

add_library(generative_scheme_proto STATIC EXCLUDE_FROM_ALL ${PROTO_GENERATIVE_SRC} ${PROTO_GENERATIVE_HEADER})
target_link_libraries(generative_scheme_proto libprotobuf-lite)
set_target_properties(generative_scheme_proto PROPERTIES CXX_STANDARD 17 GENERATED TRUE POSITION_INDEPENDENT_CODE ON)
if(CMAKE_HOST_WIN32)
    # The protobuf-generated sources raise these conversion warnings under MSVC.
    target_compile_options(generative_scheme_proto PRIVATE /wd4244)
endif()
get_filename_component(PROTO_HEADER_DIRECTORY ${PROTO_GENERATIVE_HEADER} DIRECTORY)
target_include_directories(generative_scheme_proto
    PUBLIC
    $<BUILD_INTERFACE: ${PROTO_HEADER_DIRECTORY}>
    $<BUILD_INTERFACE: ${Protobuf_INCLUDE_DIRS}>
)

set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/serializer.cpp
)

set(GENERATIVE_SCHEME_CPP_SOURCES ${SRC_FILES} PARENT_SCOPE)