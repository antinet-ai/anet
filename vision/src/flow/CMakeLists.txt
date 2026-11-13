file(GLOB_RECURSE FLOW_SRC CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cc"
)

add_library(anet_vision_flow OBJECT ${FLOW_SRC})

# Project headers
target_include_directories(anet_vision_flow PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_flow PRIVATE anet_vision_common
    SQLiteCpp sqlite3 mp4v2
    ffmpeg_avcodec ffmpeg_avformat ffmpeg_avutil
)
