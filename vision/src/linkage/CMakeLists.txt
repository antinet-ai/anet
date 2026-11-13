add_library(anet_vision_linkage OBJECT
    AlarmOutputController.cc AlarmOutputController.h
    LinkAgeAlarmOutput.cc LinkAgeAlarmOutput.h
    LinkAgeAlarm.cc       LinkAgeAlarm.h
    LinkAgeAudioDevice.cc LinkAgeAudioDevice.h
    LinkAgeBase.cc        LinkAgeBase.h
    LinkAgeBaseCommon.h
    LinkAgeTask.cc        LinkAgeTask.h

    LinkAgeBaseCommon.cc
)

# Project headers (linkage/ references util/, service/ via src/)
target_include_directories(anet_vision_linkage PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_linkage PRIVATE anet_vision_common)
