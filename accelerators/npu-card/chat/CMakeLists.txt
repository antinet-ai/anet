# The card's chat library (specs/0093): the generation context that continues a conversation on
# the card, the tool-call parser and the generation stream, built against runtime line 5. Built
# offline by accelerators/scripts/build-npu-card-chat: the runtime and the externals are given as
# paths, and nothing is fetched.
cmake_minimum_required(VERSION 3.20)

project(anet-card-chat VERSION 5.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(ANET_CARD_CHAT_RUNTIME "" CACHE PATH "The built card runtime: include/ and lib/libanet_accel_rt.so")
set(ANET_CARD_CHAT_JSON_DIR "" CACHE PATH "The pinned JSON library's source")
set(ANET_CARD_CHAT_MINJA_DIR "" CACHE PATH "The pinned template engine's source")
foreach(required ANET_CARD_CHAT_RUNTIME ANET_CARD_CHAT_JSON_DIR ANET_CARD_CHAT_MINJA_DIR)
    if(NOT IS_DIRECTORY "${${required}}")
        message(FATAL_ERROR "${required} must name a directory, got '${${required}}'")
    endif()
endforeach()

add_library(anet_accel_rt SHARED IMPORTED)
set_target_properties(anet_accel_rt PROPERTIES
    IMPORTED_LOCATION "${ANET_CARD_CHAT_RUNTIME}/lib/libanet_accel_rt.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ANET_CARD_CHAT_RUNTIME}/include")

add_library(anet-card-chat STATIC
    src/generation_context/deconfigure.cpp
    src/generation_context/generation_context.cpp
    src/generation_stream/generation_stream.cpp
    src/tool_parsers/tool_call_parser.cpp)
target_include_directories(anet-card-chat PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/src
    ${CMAKE_CURRENT_LIST_DIR}/thirdparty/libguarded/include)
# The externals as system headers: their warnings are theirs.
target_include_directories(anet-card-chat SYSTEM PUBLIC
    ${ANET_CARD_CHAT_JSON_DIR}/include
    ${ANET_CARD_CHAT_MINJA_DIR}/include)
target_compile_options(anet-card-chat PRIVATE -Wall -Wextra)
target_link_libraries(anet-card-chat PUBLIC anet_accel_rt)

add_executable(anet-card-chat-tests tests/chat_tests.cpp)
target_link_libraries(anet-card-chat-tests PRIVATE anet-card-chat)
