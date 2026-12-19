cmake_minimum_required(VERSION 3.5.0)

set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/generative_common.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llm/llm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/vlm/vlm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/speech2text/speech2text.cpp
)

# Add tokenizer source files when enabled
if(ANET_ACCEL_BUILD_CLIENT_TOKENIZER)
    list(APPEND SRC_FILES
        ${ANET_ACCEL_RT_TOKENIZER_DIR}/anet_accel_tokenizer.cpp
    )
endif()

set(ANET_ACCEL_RT_CPP_SOURCES ${ANET_ACCEL_RT_CPP_SOURCES} ${SRC_FILES} PARENT_SCOPE)