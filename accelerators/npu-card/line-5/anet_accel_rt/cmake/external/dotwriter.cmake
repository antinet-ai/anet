cmake_minimum_required(VERSION 3.11.0)

include(FetchContent)

FetchContent_Declare(
    dotwriter
    GIT_REPOSITORY https://github.com/anet_accel-ai/DotWriter
    GIT_TAG e5fa8f281adca10dd342b1d32e981499b8681daf # Version master
    GIT_SHALLOW TRUE
    SOURCE_DIR ${ANET_ACCEL_EXTERNAL_DIR}/dotwriter-src
    SUBBUILD_DIR ${ANET_ACCEL_EXTERNAL_DIR}/dotwriter-subbuild
)

# https://stackoverflow.com/questions/65527126/disable-install-for-fetchcontent
FetchContent_GetProperties(dotwriter)
if(NOT dotwriter_POPULATED)
    FetchContent_Populate(dotwriter)
    if (NOT ANET_ACCEL_EXTERNALS_EXCLUDE_TARGETS)
        add_subdirectory(${dotwriter_SOURCE_DIR} ${dotwriter_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()