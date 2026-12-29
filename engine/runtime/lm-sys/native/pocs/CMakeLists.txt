# dependencies

find_package(Threads REQUIRED)


include_directories(${CMAKE_CURRENT_SOURCE_DIR})

if (EMSCRIPTEN)
else()
    if (NOT ANET_BACKEND_DL AND ANET_CPU)
        add_subdirectory(vdot)
    endif()
endif()
