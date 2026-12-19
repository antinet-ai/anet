cmake_minimum_required(VERSION 3.5.0)

set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/vdevice_generative.cpp

    ${ANET_ACCEL_RT_COMMON_DIR}/common/generative/serializer/serializer.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/llm/llm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/text2image/text2image.cpp
)

set(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES} ${SRC_FILES} PARENT_SCOPE)