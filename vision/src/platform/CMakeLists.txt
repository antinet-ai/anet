add_library(anet_vision_platform OBJECT
    NetCardOp.cc          NetCardOp.h
    NetCardOpConfig.cc
    NetworkManagerConfig.h
    NetCardOpInternal.h
    SystemReboot.cc       SystemReboot.h
    SystemTime.cc         SystemTime.h
    WatchDog.cc           WatchDog.h
)

target_include_directories(anet_vision_platform PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_platform PRIVATE anet_vision_common)
