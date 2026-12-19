# Audio codecs for AudioReader (src/common/audio/audio_decoder.cpp).
#
#   - libopus 1.6.1, libogg 1.3.6 and libvorbis 1.3.7 (all BSD-3-Clause), built
#     as static libraries through ExternalProject from pinned release tarballs.
#     libvorbis finds libogg through the shared install prefix.
#   - dr_wav/dr_flac/dr_mp3 (public domain or MIT-0), header-only, placed in
#     include/dr_libs by scripts/fetch-externals and compiled into audio_decoder.cpp.
#
# Defines the INTERFACE target anet_npu_lm_audio_codecs. Link it from anything that
# compiles audio_decoder.cpp.
include_guard(GLOBAL)
include(ExternalProject)
include(${CMAKE_CURRENT_LIST_DIR}/AnetNpuLmArchives.cmake)

set(_anet_npu_lm_audio_prefix ${CMAKE_BINARY_DIR}/audio-codecs)
if(MSVC)
    set(_anet_npu_lm_lib_prefix "")
    set(_anet_npu_lm_lib_suffix ".lib")
else()
    set(_anet_npu_lm_lib_prefix "lib")
    set(_anet_npu_lm_lib_suffix ".a")
endif()
foreach(_lib opus ogg vorbis vorbisfile)
    set(_anet_npu_lm_${_lib}_lib ${_anet_npu_lm_audio_prefix}/lib/${_anet_npu_lm_lib_prefix}${_lib}${_anet_npu_lm_lib_suffix})
endforeach()

set(_anet_npu_lm_audio_args
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_PREFIX_PATH=${_anet_npu_lm_audio_prefix}
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_TESTING=OFF)
if(CMAKE_C_COMPILER)
    list(APPEND _anet_npu_lm_audio_args -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
endif()

# Short working directories keep MSBuild under Windows' 260-char MAX_PATH on
# CI runners with deep work directories (see AnetNpuLmImageCodecs.cmake). `urls` is
# a list of mirrors tried in order; the SHA-256 pins the exact tarball.
function(_anet_npu_lm_audio_project name lock_name urls sha256 byproduct)
    set(_work ${CMAKE_BINARY_DIR}/ac/${name})
    anet_npu_lm_archive_url(_source ${lock_name} ${sha256} "${urls}")
    ExternalProject_Add(anet_npu_lm_${name}
        URL ${_source}
        URL_HASH SHA256=${sha256}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        EXCLUDE_FROM_ALL TRUE
        PREFIX ${_work}
        DOWNLOAD_DIR ${_work}/dl
        SOURCE_DIR ${_work}/s
        BINARY_DIR ${_work}/b
        STAMP_DIR ${_work}/st
        TMP_DIR ${_work}/t
        INSTALL_DIR ${_anet_npu_lm_audio_prefix}
        CMAKE_ARGS ${_anet_npu_lm_audio_args} ${ARGN}
        BUILD_BYPRODUCTS ${byproduct})
endfunction()

# xiph/opus has no GitHub release asset for 1.6.1, and downloads.xiph.org
# redirects to ftp.osuosl.org, whose certificate's revocation server Windows
# (schannel) cannot always reach (CRYPT_E_REVOCATION_OFFLINE). The extra
# mirrors serve the identical tarball under certificates from other CAs.
_anet_npu_lm_audio_project(opus opus
    "https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz;https://ftp.osuosl.org/pub/xiph/releases/opus/opus-1.6.1.tar.gz;https://mirror.csclub.uwaterloo.ca/xiph/releases/opus/opus-1.6.1.tar.gz;https://distfiles.gentoo.org/distfiles/cb/opus-1.6.1.tar.gz"
    6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
    ${_anet_npu_lm_opus_lib}
    -DOPUS_BUILD_PROGRAMS=OFF
    -DOPUS_INSTALL_PKG_CONFIG_MODULE=OFF
    -DOPUS_INSTALL_CMAKE_CONFIG_MODULE=OFF)
_anet_npu_lm_audio_project(ogg libogg
    "https://github.com/xiph/ogg/releases/download/v1.3.6/libogg-1.3.6.tar.gz;https://downloads.xiph.org/releases/ogg/libogg-1.3.6.tar.gz;https://ftp.osuosl.org/pub/xiph/releases/ogg/libogg-1.3.6.tar.gz"
    83e6704730683d004d20e21b8f7f55dcb3383cdf84c0daedf30bde175f774638
    ${_anet_npu_lm_ogg_lib}
    -DINSTALL_DOCS=OFF)
# libvorbis 1.3.7 declares cmake_minimum_required(VERSION 2.8.12), which
# CMake 4 rejects; let it configure under 3.5 policies (older CMake ignores
# this variable).
_anet_npu_lm_audio_project(vorbis libvorbis
    "https://github.com/xiph/vorbis/releases/download/v1.3.7/libvorbis-1.3.7.tar.gz;https://downloads.xiph.org/releases/vorbis/libvorbis-1.3.7.tar.gz;https://ftp.osuosl.org/pub/xiph/releases/vorbis/libvorbis-1.3.7.tar.gz"
    0e982409a9c3fc82ee06e08205b1355e5c6aa4c36bca58146ef399621b0ce5ab
    "${_anet_npu_lm_vorbis_lib};${_anet_npu_lm_vorbisfile_lib}"
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
ExternalProject_Add_StepDependencies(anet_npu_lm_vorbis configure anet_npu_lm_ogg)

# The include directory must exist at configure time for the imported targets.
file(MAKE_DIRECTORY ${_anet_npu_lm_audio_prefix}/include)
add_library(anet_npu_lm_audio_codecs INTERFACE)
foreach(_lib vorbisfile vorbis ogg opus)
    add_library(anet_npu_lm_${_lib}_imported STATIC IMPORTED GLOBAL)
    set_target_properties(anet_npu_lm_${_lib}_imported PROPERTIES
        IMPORTED_LOCATION ${_anet_npu_lm_${_lib}_lib}
        INTERFACE_INCLUDE_DIRECTORIES ${_anet_npu_lm_audio_prefix}/include)
    target_link_libraries(anet_npu_lm_audio_codecs INTERFACE anet_npu_lm_${_lib}_imported)
endforeach()
add_dependencies(anet_npu_lm_vorbisfile_imported anet_npu_lm_vorbis)
add_dependencies(anet_npu_lm_vorbis_imported anet_npu_lm_vorbis)
add_dependencies(anet_npu_lm_ogg_imported anet_npu_lm_ogg)
add_dependencies(anet_npu_lm_opus_imported anet_npu_lm_opus)

# The decoders do wrapping integer arithmetic on corrupt input (e.g. FLAC LPC
# prediction); make signed overflow defined there instead of undefined.
get_filename_component(_anet_npu_lm_audio_decoder_src ${CMAKE_CURRENT_LIST_DIR}/../common/audio/audio_decoder.cpp ABSOLUTE)
set_source_files_properties(${_anet_npu_lm_audio_decoder_src} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fwrapv>")
