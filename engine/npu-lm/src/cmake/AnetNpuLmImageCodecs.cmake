# JPEG/PNG/WebP codecs for ImageReader (src/common/image/image_reader.cpp).
#
#   - libjpeg-turbo (IJG + BSD-3-Clause + zlib licenses), built as a static
#     library. libjpeg-turbo refuses add_subdirectory(), so it goes through
#     ExternalProject. Only the libjpeg API is built (WITH_TURBOJPEG=OFF): that is
#     the API Pillow decodes with, and it keeps out the libspng/zlib copy that the
#     TurboJPEG API bundles. SIMD is used wherever NASM is on PATH.
#   - lodepng (zlib license), placed in include/lodepng by scripts/fetch-externals.
#   - libwebp (BSD-3-Clause), decoder only (libwebpdecoder), built as a static
#     library through ExternalProject: the version Pillow 12 ships, so WebP
#     pixels match the reference's.
#
# Defines the INTERFACE target anet_npu_lm_image_codecs. Link it from anything that
# compiles image_reader.cpp.
include_guard(GLOBAL)
include(ExternalProject)
include(${CMAKE_CURRENT_LIST_DIR}/AnetNpuLmArchives.cmake)

set(ANET_NPU_LM_LIBJPEG_TURBO_VERSION 3.2.0)
set(_anet_npu_lm_ljt_prefix ${CMAKE_BINARY_DIR}/libjpeg-turbo)
if(MSVC)
    set(_anet_npu_lm_ljt_lib ${_anet_npu_lm_ljt_prefix}/lib/jpeg-static.lib)
else()
    set(_anet_npu_lm_ljt_lib ${_anet_npu_lm_ljt_prefix}/lib/libjpeg.a)
endif()

set(_anet_npu_lm_ljt_args
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DENABLE_SHARED=OFF
    -DENABLE_STATIC=ON
    -DWITH_TURBOJPEG=OFF
    -DWITH_TOOLS=OFF
    -DWITH_TESTS=OFF
    # MSVC: use the C runtime DLL, like anet_npu_lm, instead of libjpeg-turbo's static default.
    -DWITH_CRT_DLL=ON)
if(CMAKE_C_COMPILER)
    list(APPEND _anet_npu_lm_ljt_args -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
endif()

# Short working directories: the default <name>-prefix/src/<name>-build layout
# plus CMake's try-compile and MSBuild's .tlog paths exceeds Windows' 260-char
# MAX_PATH on CI runners with deep work directories.
set(_anet_npu_lm_ljt_work ${CMAKE_BINARY_DIR}/ljt)
anet_npu_lm_archive_url(_anet_npu_lm_ljt_source libjpeg-turbo
    6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e
    https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${ANET_NPU_LM_LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${ANET_NPU_LM_LIBJPEG_TURBO_VERSION}.tar.gz)
ExternalProject_Add(anet_npu_lm_libjpeg_turbo
    URL ${_anet_npu_lm_ljt_source}
    URL_HASH SHA256=6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    EXCLUDE_FROM_ALL TRUE
    PREFIX ${_anet_npu_lm_ljt_work}
    DOWNLOAD_DIR ${_anet_npu_lm_ljt_work}/dl
    SOURCE_DIR ${_anet_npu_lm_ljt_work}/s
    BINARY_DIR ${_anet_npu_lm_ljt_work}/b
    STAMP_DIR ${_anet_npu_lm_ljt_work}/st
    TMP_DIR ${_anet_npu_lm_ljt_work}/t
    INSTALL_DIR ${_anet_npu_lm_ljt_prefix}
    CMAKE_ARGS ${_anet_npu_lm_ljt_args}
    BUILD_BYPRODUCTS ${_anet_npu_lm_ljt_lib})

# The include directory must exist at configure time for the imported target.
file(MAKE_DIRECTORY ${_anet_npu_lm_ljt_prefix}/include)
add_library(anet_npu_lm_libjpeg STATIC IMPORTED GLOBAL)
set_target_properties(anet_npu_lm_libjpeg PROPERTIES
    IMPORTED_LOCATION ${_anet_npu_lm_ljt_lib}
    INTERFACE_INCLUDE_DIRECTORIES ${_anet_npu_lm_ljt_prefix}/include)
add_dependencies(anet_npu_lm_libjpeg anet_npu_lm_libjpeg_turbo)

set(ANET_NPU_LM_LIBWEBP_VERSION 1.6.0)
set(_anet_npu_lm_webp_prefix ${CMAKE_BINARY_DIR}/libwebp)
if(MSVC)
    set(_anet_npu_lm_webp_lib ${_anet_npu_lm_webp_prefix}/lib/libwebpdecoder.lib)
else()
    set(_anet_npu_lm_webp_lib ${_anet_npu_lm_webp_prefix}/lib/libwebpdecoder.a)
endif()
set(_anet_npu_lm_webp_args
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=OFF
    -DWEBP_USE_THREAD=OFF
    -DWEBP_BUILD_ANIM_UTILS=OFF
    -DWEBP_BUILD_CWEBP=OFF
    -DWEBP_BUILD_DWEBP=OFF
    -DWEBP_BUILD_GIF2WEBP=OFF
    -DWEBP_BUILD_IMG2WEBP=OFF
    -DWEBP_BUILD_VWEBP=OFF
    -DWEBP_BUILD_WEBPINFO=OFF
    -DWEBP_BUILD_LIBWEBPMUX=OFF
    -DWEBP_BUILD_WEBPMUX=OFF
    -DWEBP_BUILD_EXTRAS=OFF
    # MSVC: the C runtime DLL, like anet_npu_lm (and libjpeg-turbo above)
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL
    -DCMAKE_POLICY_DEFAULT_CMP0091=NEW)
if(CMAKE_C_COMPILER)
    list(APPEND _anet_npu_lm_webp_args -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
endif()
set(_anet_npu_lm_webp_work ${CMAKE_BINARY_DIR}/wbp)
anet_npu_lm_archive_url(_anet_npu_lm_webp_source libwebp
    e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
    https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${ANET_NPU_LM_LIBWEBP_VERSION}.tar.gz)
ExternalProject_Add(anet_npu_lm_libwebp
    URL ${_anet_npu_lm_webp_source}
    URL_HASH SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    EXCLUDE_FROM_ALL TRUE
    PREFIX ${_anet_npu_lm_webp_work}
    DOWNLOAD_DIR ${_anet_npu_lm_webp_work}/dl
    SOURCE_DIR ${_anet_npu_lm_webp_work}/s
    BINARY_DIR ${_anet_npu_lm_webp_work}/b
    STAMP_DIR ${_anet_npu_lm_webp_work}/st
    TMP_DIR ${_anet_npu_lm_webp_work}/t
    INSTALL_DIR ${_anet_npu_lm_webp_prefix}
    CMAKE_ARGS ${_anet_npu_lm_webp_args}
    BUILD_BYPRODUCTS ${_anet_npu_lm_webp_lib})

file(MAKE_DIRECTORY ${_anet_npu_lm_webp_prefix}/include)
add_library(anet_npu_lm_libwebpdecoder STATIC IMPORTED GLOBAL)
set_target_properties(anet_npu_lm_libwebpdecoder PROPERTIES
    IMPORTED_LOCATION ${_anet_npu_lm_webp_lib}
    INTERFACE_INCLUDE_DIRECTORIES ${_anet_npu_lm_webp_prefix}/include)
add_dependencies(anet_npu_lm_libwebpdecoder anet_npu_lm_libwebp)

add_library(anet_npu_lm_image_codecs INTERFACE)
target_sources(anet_npu_lm_image_codecs INTERFACE ${CMAKE_CURRENT_LIST_DIR}/../include/lodepng/lodepng.cpp)
target_link_libraries(anet_npu_lm_image_codecs INTERFACE anet_npu_lm_libjpeg anet_npu_lm_libwebpdecoder)
