cmake_minimum_required(VERSION 3.19 FATAL_ERROR)

# scikit-build-core entry point for the AnetTrees Python wheel

project(anet_trees_python LANGUAGES NONE)

# resolve _TL_CPP_SRC
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/CMakeLists.txt")
    set(_TL_CPP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/cpp_src")
else()
    set(_TL_CPP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
get_filename_component(_TL_CPP_SRC "${_TL_CPP_SRC}" ABSOLUTE)

if(WIN32)
    set(_TL_LIBNAME "anet_trees.dll")
elseif(APPLE)
    set(_TL_LIBNAME "libanet_trees.dylib")
else()
    set(_TL_LIBNAME "libanet_trees.so")
endif()

option(ANET_TREES_USE_SYSTEM_LIBANET_TREES
        "Don't bundle pre-existing libanet_trees into the wheel; the runtime loader will find it on the host"
         OFF)
set(ANET_TREES_SYSTEM_LIBANET_TREES_DIR "" CACHE PATH
        "Directory where pre-existing libanet_trees library exists")
# ensure valid configuration for pre-existing lib
if(ANET_TREES_SYSTEM_LIBANET_TREES_DIR AND NOT ANET_TREES_USE_SYSTEM_LIBANET_TREES)
    message(FATAL_ERROR
        "'ANET_TREES_SYSTEM_LIBANET_TREES_DIR' was set but 'ANET_TREES_USE_SYSTEM_LIBANET_TREES' was not;
        'ANET_TREES_USE_SYSTEM_LIBANET_TREES' must be set if using 'ANET_TREES_SYSTEM_LIBANET_TREES_DIR'")
endif()
set(ANET_TREES_PREBUILT_LIB_DIR "${_TL_CPP_SRC}/build" CACHE PATH
    "Directory holding prebuild libanet_trees to place in wheel")

if(ANET_TREES_USE_SYSTEM_LIBANET_TREES)
    # if using the systems libanet_trees library at a specified path then configure the path at build time
    if(ANET_TREES_SYSTEM_LIBANET_TREES_DIR)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/path_config.py.in"
            "${CMAKE_CURRENT_BINARY_DIR}/anet_trees/path_config.py"
            @ONLY
        )
        install(FILES "${CMAKE_CURRENT_BINARY_DIR}/anet_trees/path_config.py"
                DESTINATION anet_trees
                COMPONENT AnetTreesPython)
    endif()
    message(STATUS
        "anet_trees-python: ANET_TREES_USE_SYSTEM_LIBANET_TREES=ON, not bundling libanet_trees; "
        "runtime will use the specified path if set, else fall back to sys.base_prefix/lib"
    )
    return()
endif()

if (EXISTS "${ANET_TREES_PREBUILT_LIB_DIR}/${_TL_LIBNAME}")
    # lib pre-existing, rename resolved file path and install
    file(REAL_PATH "${ANET_TREES_PREBUILT_LIB_DIR}/${_TL_LIBNAME}" _TL_LIB_RESOLVED)
    message(STATUS
        "anet_trees-python: bundling pre-built ${_TL_LIB_RESOLVED} into the wheel "
        "as anet_trees/lib/${_TL_LIBNAME}")
    install(FILES "${_TL_LIB_RESOLVED}"
            DESTINATION "anet_trees/lib"
            RENAME "${_TL_LIBNAME}"
            COMPONENT "AnetTreesPython")
else()
    # lib doesn't exist, build from source
    message(STATUS "anet_trees-python: building libanet_trees from sources at ${_TL_CPP_SRC}")

    set(_ANET_TREES_FOR_PYTHON_WHEEL ON CACHE BOOL "" FORCE)
    add_subdirectory("${_TL_CPP_SRC}" anet_trees_cpp_build)
    install(FILES $<TARGET_FILE:anet_trees>
            DESTINATION anet_trees/lib
            RENAME "${_TL_LIBNAME}"
            COMPONENT AnetTreesPython)
endif()
