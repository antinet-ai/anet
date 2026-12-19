# dependencies

find_package(Threads REQUIRED)


include_directories(${CMAKE_CURRENT_SOURCE_DIR})

if (EMSCRIPTEN)
else()
    if (NOT ANET_BACKEND_DL)
        add_subdirectory(vdot)
    endif()
endif()
