cmake_minimum_required(VERSION 3.5.0)

project(gstanet_accel)

include(GNUInstallDirs)

find_package(AnetAccelRT 4.24.0 EXACT REQUIRED)

# GST_PLUGIN_DEFINE needs PACKAGE to be defined
set(GST_ANET_ACCEL_PACKAGE_NAME "anet_accel")
set(GST_ANET_ACCEL_VERSION "1.0")

include(find_libs_for_gstreamer.cmake)

set(GSTANET_ACCEL_SOURCES
    gst-anet_accel/gstanet_accelplugin.cpp
    gst-anet_accel/sync_gstanet_accelnet.cpp
    gst-anet_accel/sync_gst_anet_accelsend.cpp
    gst-anet_accel/sync_gst_anet_accelrecv.cpp
    gst-anet_accel/gstanet_accelnet.cpp
    gst-anet_accel/gstanet_accel_allocator.cpp
    gst-anet_accel/gstanet_acceldevicestats.cpp
    gst-anet_accel/common.cpp
    gst-anet_accel/network_group_handle.cpp
    gst-anet_accel/metadata/anet_accel_buffer_flag_meta.cpp
    gst-anet_accel/metadata/tensor_meta.cpp
    gst-anet_accel/anet_accel_events/anet_accel_events.cpp)

# dmabuf is supported only on linux
if (UNIX)
    list(APPEND GSTANET_ACCEL_SOURCES gst-anet_accel/gstanet_accel_dmabuf_allocator.cpp gst-anet_accel/os/linux/dma_buf_allocator_wrapper.cpp)
elseif (MSVC)
    list(APPEND GSTANET_ACCEL_SOURCES gst-anet_accel/os/windows/dma_buf_allocator_wrapper.cpp)
endif ()

add_library(gstanet_accel SHARED ${GSTANET_ACCEL_SOURCES})

set_property(TARGET gstanet_accel PROPERTY CXX_STANDARD 14)

set_target_properties(gstanet_accel PROPERTIES
    CXX_STANDARD              14
    CXX_STANDARD_REQUIRED     YES
    CXX_EXTENSIONS            NO
    C_VISIBILITY_PRESET       hidden
    CXX_VISIBILITY_PRESET     hidden
    # VISIBILITY_INLINES_HIDDEN YES
)

if (UNIX)
    set(ANET_ACCEL_RT_COMPILE_OPTIONS
        ${ANET_ACCEL_RT_COMPILE_OPTIONS}
        -DVERSION="${GST_ANET_ACCEL_VERSION}"
        -DPACKAGE="${GST_ANET_ACCEL_PACKAGE_NAME}"
    )
elseif (WIN32)
    set(ANET_ACCEL_RT_COMPILE_OPTIONS
        ${ANET_ACCEL_RT_COMPILE_OPTIONS}
        /DWIN32_LEAN_AND_MEAN
        /DNOMINMAX                  # NOMINMAX is required in order to play nice with std::min/std::max (otherwise Windows.h defines it's own)
        /D_ANET_ACCEL_EXPORTING
        /wd4201                     # Anonymous union/struct
        /wd4251                     # C++ ABI with STL
        -DVERSION="${GST_ANET_ACCEL_VERSION}"
        -DPACKAGE="${GST_ANET_ACCEL_PACKAGE_NAME}"
    )
else()
    message(FATAL_ERROR "Unexpeced host, stopping build")
endif()

target_compile_options(gstanet_accel PRIVATE ${ANET_ACCEL_RT_COMPILE_OPTIONS})

set(GST_METADATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gst-anet_accel/metadata/")

if (UNIX)
    target_include_directories(gstanet_accel PRIVATE ${GSTREAMER_VIDEO_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/gst-anet_accel ${CMAKE_CURRENT_SOURCE_DIR}/gst-anet_accel/os/linux ${GST_METADATA_DIR})
    target_link_libraries(gstanet_accel AnetAccelRT::libanet_accel_rt ${GSTREAMER_VIDEO_LDFLAGS} -lgstallocators-1.0)
else()
    target_include_directories(gstanet_accel PRIVATE ${GSTREAMER_INCLUDE_DIRS} ${GSTREAMER_VIDEO_INCLUDE_DIRS} ${GLIB_INCLUDE_DIRS} ${GLIBCONFIG_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/gst-anet_accel ${CMAKE_CURRENT_SOURCE_DIR}/gst-anet_accel/os/windows ${GST_METADATA_DIR})
    target_link_libraries(gstanet_accel AnetAccelRT::libanet_accel_rt ${GSTREAMER_LIBRARIES} ${GSTREAMER_BASE_LIBRARIES} ${GSTREAMER_VIDEO_LIBRARIES} ${GLIB_LIBRARIES} ${GOBJECT_LIBRARIES} -lgstallocators-1.0)
endif()

if (UNIX)
    set(GSTREAMER_LIB_DEST "${CMAKE_INSTALL_LIBDIR}/${CMAKE_SYSTEM_PROCESSOR}-linux-gnu/gstreamer-1.0/")
    set(PUBLIC_HEADER_DEST "${CMAKE_INSTALL_INCLUDEDIR}/gstreamer-1.0/gst/anet_accel")
elseif (MSVC)
    if ("${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "AMD64" OR "${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "x64")
        set(GSTREAMER_DEST "C:\\gstreamer\\1.0\\msvc_x86_64")
    else()
        message(FATAL_ERROR "AnetAccelRT GStreamer elements installation is not supported on this architecture.")
    endif()
    set(GSTREAMER_LIB_DEST "${GSTREAMER_DEST}\\lib\\gstreamer-1.0")
    set(PUBLIC_HEADER_DEST "${CMAKE_INSTALL_INCLUDEDIR}\\gstreamer-1.0\\gst\\anet_accel")
endif()

# Install command using the set variables
install(TARGETS gstanet_accel
    RUNTIME DESTINATION "${GSTREAMER_LIB_DEST}"
    LIBRARY DESTINATION "${GSTREAMER_LIB_DEST}"
    ARCHIVE DESTINATION "${GSTREAMER_LIB_DEST}"
    CONFIGURATIONS Release)

# Install the entire gst-anet_accel/include directory and its contents
install(DIRECTORY gst-anet_accel/include
    DESTINATION ${PUBLIC_HEADER_DEST}
)

install(FILES
    gst-anet_accel/metadata/tensor_meta.hpp
    DESTINATION ${PUBLIC_HEADER_DEST}
)
