find_package(AnetLm REQUIRED
    PATHS
        "${CMAKE_BINARY_DIR}"  # Reuse the package from the build.
        ${OpenVINO_DIR}  # AnetLm may be installed alogside OpenVINO.
    NO_CMAKE_FIND_ROOT_PATH
)

include(FetchContent)
FetchContent_Declare(stb_image
    URL https://raw.githubusercontent.com/nothings/stb/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31/stb_image.h
    URL_HASH SHA256=594c2fe35d49488b4382dbfaec8f98366defca819d916ac95becf3e75f4200b3
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(stb_image)
file(COPY_FILE "${stb_image_SOURCE_DIR}/stb_image.h" "${CMAKE_BINARY_DIR}/stb_image.h" ONLY_IF_DIFFERENT)

FetchContent_Declare(stb_image_resize2
    URL https://raw.githubusercontent.com/nothings/stb/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31/stb_image_resize2.h
    URL_HASH SHA256=9a1725e3b303393be2324cf38456d03a8f7dd93317e15007df365492650354b2
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(stb_image_resize2)
file(COPY_FILE "${stb_image_resize2_SOURCE_DIR}/stb_image_resize2.h" "${CMAKE_BINARY_DIR}/stb_image_resize2.h" ONLY_IF_DIFFERENT)

include(${CMAKE_CURRENT_SOURCE_DIR}/../fetch_opencv.cmake)

# create main sample executable

add_executable(visual_language_chat visual_language_chat.cpp load_image.cpp)
target_include_directories(visual_language_chat PRIVATE "${CMAKE_BINARY_DIR}")
target_link_libraries(visual_language_chat PRIVATE openvino::anet_lm)

set_target_properties(visual_language_chat PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS visual_language_chat
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

# create lora sample executable

add_executable(visual_language_lora visual_language_lora.cpp load_image.cpp)
target_include_directories(visual_language_lora PRIVATE "${CMAKE_BINARY_DIR}")
target_link_libraries(visual_language_lora PRIVATE openvino::anet_lm)

set_target_properties(visual_language_lora PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS visual_language_lora
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

# create encrypted model sample executable

add_executable(encrypted_model_vlm encrypted_model_vlm.cpp load_image.cpp)
target_include_directories(encrypted_model_vlm PRIVATE "${CMAKE_BINARY_DIR}")
target_link_libraries(encrypted_model_vlm PRIVATE openvino::anet_lm)

set_target_properties(encrypted_model_vlm PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS encrypted_model_vlm
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

# create benchmark executable
add_executable(benchmark_vlm benchmark_vlm.cpp load_image.cpp ../text_generation/read_prompt_from_file.cpp)
target_include_directories(benchmark_vlm PRIVATE "${CMAKE_BINARY_DIR}")
target_link_libraries(benchmark_vlm PRIVATE openvino::anet_lm cxxopts::cxxopts)
set_target_properties(benchmark_vlm PROPERTIES
    # Ensure out of box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS benchmark_vlm
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)

add_executable(video_to_text_chat video_to_text_chat.cpp load_video.cpp)
target_include_directories(video_to_text_chat PRIVATE "${CMAKE_BINARY_DIR}")
anet_lm_link_opencv(video_to_text_chat core imgproc videoio imgcodecs)
target_link_libraries(video_to_text_chat PRIVATE openvino::anet_lm cxxopts::cxxopts)

install(TARGETS video_to_text_chat
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)
