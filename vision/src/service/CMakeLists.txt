file(GLOB_RECURSE SERVICE_SRC CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cc"
)

add_library(anet_vision_service OBJECT ${SERVICE_SRC})

# Project headers
target_include_directories(anet_vision_service PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_service PRIVATE anet_vision_common
    SQLiteCpp sqlite3 cryptopp pcap curl anet_vision_xml
    uWebSockets uSockets z openssl_ssl openssl_crypto
    ffmpeg_avcodec ffmpeg_avformat ffmpeg_avutil
    event_core event_extra event
)
# Backend link dependencies for memory allocation and hardware queries
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    target_link_libraries(anet_vision_service PRIVATE bmlib)
endif()

if(ANET_VISION_NN_USE_RKNN_BACKEND)
    target_link_libraries(anet_vision_service PRIVATE rknnrt)
endif()
