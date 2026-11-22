include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/common_compiler_options.cmake)

# Proto file
get_filename_component(anet_accel_rt_rpc_proto "anet_accel_rt_rpc.proto" ABSOLUTE)
get_filename_component(anet_accel_rt_rpc_proto_path "${anet_accel_rt_rpc_proto}" PATH)
# Generated sources
set(anet_accel_rt_rpc_proto_srcs "${CMAKE_CURRENT_BINARY_DIR}/anet_accel_rt_rpc.pb.cc")
set(anet_accel_rt_rpc_proto_hdrs "${CMAKE_CURRENT_BINARY_DIR}/anet_accel_rt_rpc.pb.h")
set(anet_accel_rt_rpc_grpc_srcs "${CMAKE_CURRENT_BINARY_DIR}/anet_accel_rt_rpc.grpc.pb.cc")
set(anet_accel_rt_rpc_grpc_hdrs "${CMAKE_CURRENT_BINARY_DIR}/anet_accel_rt_rpc.grpc.pb.h")

set(ANET_ACCEL_PROTOBUF_PROTOC $<TARGET_FILE:protobuf::protoc>)
if(ANET_ACCEL_BUILD_SERVICE)
    if(CMAKE_HOST_UNIX)
        set(ANET_ACCEL_GRPC_CPP_PLUGIN_EXECUTABLE "${ANET_ACCEL_EXTERNAL_DIR}/grpc-build/grpc_cpp_plugin")
    else()
        set(ANET_ACCEL_GRPC_CPP_PLUGIN_EXECUTABLE "${ANET_ACCEL_EXTERNAL_DIR}/grpc-build/Release/grpc_cpp_plugin.exe")
    endif()
endif()

add_custom_command(
    OUTPUT "${anet_accel_rt_rpc_proto_srcs}" "${anet_accel_rt_rpc_proto_hdrs}" "${anet_accel_rt_rpc_grpc_srcs}" "${anet_accel_rt_rpc_grpc_hdrs}"
    COMMAND ${ANET_ACCEL_PROTOBUF_PROTOC}
    ARGS
        --grpc_out "${CMAKE_CURRENT_BINARY_DIR}"
        --cpp_out "${CMAKE_CURRENT_BINARY_DIR}"
        -I "${anet_accel_rt_rpc_proto_path}"
        --plugin=protoc-gen-grpc="${ANET_ACCEL_GRPC_CPP_PLUGIN_EXECUTABLE}"
        "${anet_accel_rt_rpc_proto}"
    DEPENDS "${anet_accel_rt_rpc_proto}")
    
add_library(anet_accel_rt_rpc_grpc_proto STATIC EXCLUDE_FROM_ALL
    ${anet_accel_rt_rpc_grpc_srcs}
    ${anet_accel_rt_rpc_grpc_hdrs}
    ${anet_accel_rt_rpc_proto_srcs}
    ${anet_accel_rt_rpc_proto_hdrs})

set_target_properties(anet_accel_rt_rpc_grpc_proto PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(anet_accel_rt_rpc_grpc_proto libprotobuf-lite grpc++_unsecure)
# Include generated *.pb.h files
target_include_directories(anet_accel_rt_rpc_grpc_proto PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
disable_exceptions(anet_accel_rt_rpc_grpc_proto)