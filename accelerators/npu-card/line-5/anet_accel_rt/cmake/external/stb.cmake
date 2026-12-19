cmake_minimum_required(VERSION 3.11.0)

include(FetchContent)

FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb
    GIT_TAG 5736b15f7ea0ffb08dd38af21067c314d6a3aae9 # stb_image_resize.h 0.97
    GIT_SHALLOW TRUE
    SOURCE_DIR ${ANET_ACCEL_EXTERNAL_DIR}/stb-src
    SUBBUILD_DIR ${ANET_ACCEL_EXTERNAL_DIR}/stb-subbuild
)

FetchContent_GetProperties(stb)
if(NOT stb_POPULATED)
    FetchContent_Populate(stb)
    if (NOT ANET_ACCEL_EXTERNALS_EXCLUDE_TARGETS)
        add_library(stb INTERFACE)
        target_include_directories(stb INTERFACE ${stb_SOURCE_DIR})
    endif()
endif()
