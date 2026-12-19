find_package(AnetLm REQUIRED
    PATHS
        "${CMAKE_BINARY_DIR}"  # Reuse the package from the build.
        ${OpenVINO_DIR}  # AnetLm may be installed alongside OpenVINO.
    NO_CMAKE_FIND_ROOT_PATH
)

include(FetchContent)
FetchContent_Declare(stb_image_write
    URL https://raw.githubusercontent.com/nothings/stb/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31/stb_image_write.h
    URL_HASH SHA256=cbd5f0ad7a9cf4468affb36354a1d2338034f2c12473cf1a8e32053cb6914a05
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(stb_image_write)
file(COPY_FILE "${stb_image_write_SOURCE_DIR}/stb_image_write.h" "${CMAKE_BINARY_DIR}/stb_image_write.h" ONLY_IF_DIFFERENT)

include(FetchContent)
include(${CMAKE_CURRENT_SOURCE_DIR}/../fetch_opencv.cmake)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

FetchContent_Declare(indicators
    URL https://github.com/p-ranav/indicators/archive/refs/tags/v2.3.tar.gz
    URL_HASH SHA256=70da7a693ff7a6a283850ab6d62acf628eea17d386488af8918576d0760aef7b)
FetchContent_MakeAvailable(indicators)

# create main sample executable
add_executable(text2video text2video.cpp imwrite_video.cpp)

target_include_directories(text2video PRIVATE ${CMAKE_BINARY_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../image_generation/" "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/cpp/src/")
anet_lm_link_opencv(text2video core imgproc videoio imgcodecs)
target_link_libraries(text2video PRIVATE openvino::anet_lm indicators::indicators)

if(UNIX AND NOT APPLE)
    set_target_properties(text2video PROPERTIES
        INSTALL_RPATH "$ORIGIN/../lib"
    )
elseif(APPLE)
    set_target_properties(text2video PROPERTIES
        INSTALL_RPATH "@loader_path/../lib"
    )
endif()

set_target_properties(text2video PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS text2video
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

# create taylorseer text2video sample executable
add_executable(taylorseer_text2video taylorseer_text2video.cpp imwrite_video.cpp)

target_include_directories(taylorseer_text2video PRIVATE ${CMAKE_BINARY_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../image_generation/" "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/cpp/src/")
anet_lm_link_opencv(taylorseer_text2video core imgproc videoio imgcodecs)
target_link_libraries(taylorseer_text2video PRIVATE openvino::anet_lm indicators::indicators)

if(UNIX AND NOT APPLE)
    set_target_properties(taylorseer_text2video PROPERTIES
        INSTALL_RPATH "$ORIGIN/../lib"
    )
elseif(APPLE)
    set_target_properties(taylorseer_text2video PROPERTIES
        INSTALL_RPATH "@loader_path/../lib"
    )
endif()

set_target_properties(taylorseer_text2video PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS taylorseer_text2video
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

# create LoRA sample executable
add_executable(lora_text2video lora_text2video.cpp imwrite_video.cpp)

target_include_directories(lora_text2video PRIVATE ${CMAKE_BINARY_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../image_generation/" "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/cpp/src/")
anet_lm_link_opencv(lora_text2video core imgproc videoio imgcodecs)
target_link_libraries(lora_text2video PRIVATE openvino::anet_lm indicators::indicators)

if(UNIX AND NOT APPLE)
    set_target_properties(lora_text2video PROPERTIES
        INSTALL_RPATH "$ORIGIN/../lib"
    )
elseif(APPLE)
    set_target_properties(lora_text2video PROPERTIES
        INSTALL_RPATH "@loader_path/../lib"
    )
endif()

set_target_properties(lora_text2video PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS lora_text2video
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)
