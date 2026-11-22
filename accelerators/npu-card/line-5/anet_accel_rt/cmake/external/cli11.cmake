cmake_minimum_required(VERSION 3.11.0)

include(FetchContent)

FetchContent_Declare(
    cli11
    GIT_REPOSITORY https://github.com/anet_accel-ai/CLI11.git
    GIT_TAG 242adfdb23957d30e3e56831e474020d0ac6c86c # v2.2.0-anet_accel
    GIT_SHALLOW TRUE
    SOURCE_DIR ${ANET_ACCEL_EXTERNAL_DIR}/cli11-src
    SUBBUILD_DIR ${ANET_ACCEL_EXTERNAL_DIR}/cli11-subbuild
)

# https://stackoverflow.com/questions/65527126/disable-install-for-fetchcontent
FetchContent_GetProperties(cli11)
if(NOT cli11_POPULATED)
    FetchContent_Populate(cli11)
    if (NOT ANET_ACCEL_EXTERNALS_EXCLUDE_TARGETS)
        add_subdirectory(${cli11_SOURCE_DIR} ${cli11_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()
