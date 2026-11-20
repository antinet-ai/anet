# src/nn/CMakeLists.txt
# NN source code — compiled as OBJECT library, linked into main executable

set(NN_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ── Sophon SDK path (used only for Sophon backend) ──
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    set(SOPHON_ROOT_DIR ${DEVICE_ROOT_DIR})
endif()

# ── Collect NN source files ──
file(GLOB_RECURSE NN_ALL_SRC
    "${NN_DIR}/core/*.h"   "${NN_DIR}/core/*.cc"
    "${NN_DIR}/guard/*.h"  "${NN_DIR}/guard/*.cc"
    "${NN_DIR}/node/*.h"   "${NN_DIR}/node/*.cc"
    "${NN_DIR}/pipeline/*.h" "${NN_DIR}/pipeline/*.cc"
    "${NN_DIR}/utils/*.h"  "${NN_DIR}/utils/*.cc"
)

# ── Device-specific sources ──
# Always include naive device (host memory management)
file(GLOB_RECURSE NN_NAIVE_SRC
    "${NN_DIR}/device/naive/*.h" "${NN_DIR}/device/naive/*.cc"
)
list(APPEND NN_ALL_SRC ${NN_NAIVE_SRC})

if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    file(GLOB_RECURSE NN_SOPHON_SRC
        "${NN_DIR}/device/sophon/*.h" "${NN_DIR}/device/sophon/*.cc"
    )
    list(APPEND NN_ALL_SRC ${NN_SOPHON_SRC})
    set_source_files_properties("${NN_DIR}/device/sophon/qwen3vl/qwen3vl_image_utils.cc"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

if(ANET_VISION_NN_USE_CPU_BACKEND OR ANET_VISION_NN_USE_RKNN_BACKEND)
    file(GLOB_RECURSE NN_CPU_SRC
        "${NN_DIR}/device/cpu/*.h" "${NN_DIR}/device/cpu/*.cc"
    )
    file(GLOB_RECURSE NN_HOST_SRC
        "${NN_DIR}/device/host/*.h" "${NN_DIR}/device/host/*.cc"
    )
    list(APPEND NN_ALL_SRC ${NN_CPU_SRC} ${NN_HOST_SRC})
endif()

if(ANET_VISION_NN_USE_OPENVINO_BACKEND)
    file(GLOB_RECURSE NN_OPENVINO_SRC
        "${NN_DIR}/device/openvino/*.h" "${NN_DIR}/device/openvino/*.cc"
    )
    list(APPEND NN_ALL_SRC ${NN_OPENVINO_SRC})
endif()

if(ANET_VISION_NN_USE_RKNN_BACKEND)
    file(GLOB_RECURSE NN_RKNN_SRC
        "${NN_DIR}/device/rknn/*.h" "${NN_DIR}/device/rknn/*.cc"
    )
    list(APPEND NN_ALL_SRC ${NN_RKNN_SRC})
endif()

# ── Build anet_vision_nn OBJECT library ──
add_library(anet_vision_nn OBJECT ${NN_ALL_SRC})

target_include_directories(anet_vision_nn PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

# ── Backend-specific configuration ──
target_compile_definitions(anet_vision_nn PRIVATE ANET_VISION_NN_NAIVE_ENABLE)

if(ANET_VISION_MODEL_GUARD)
    target_compile_definitions(anet_vision_nn PRIVATE ANET_VISION_HAS_MODEL_GUARD=1)
    target_link_libraries(anet_vision_nn PRIVATE ${ANET_VISION_MODEL_GUARD_LINK_TARGET})
endif()

# Symbol hiding + suppress C++11-era warnings
target_compile_options(anet_vision_nn PRIVATE
    -fvisibility=hidden
    -fvisibility-inlines-hidden
    -Wno-deprecated-declarations
    -Wno-ignored-attributes
)

# Header-only and third-party dependencies
target_link_libraries(anet_vision_nn PRIVATE eigen3 anet_vision_common tokenizers_cpp tokenizers_c)
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    target_link_libraries(anet_vision_nn PRIVATE bmlib bmrt bmcv bmmodel bmvd bmvenc)
endif()
if(ANET_VISION_NN_USE_CPU_BACKEND AND ANET_VISION_NN_USE_OPENVINO_BACKEND)
    target_link_libraries(anet_vision_nn PRIVATE openvino)
elseif(ANET_VISION_NN_USE_CPU_BACKEND)
    target_link_libraries(anet_vision_nn PRIVATE onnxruntime)
endif()
if(ANET_VISION_NN_USE_RKNN_BACKEND)
    target_link_libraries(anet_vision_nn PRIVATE rknnrt)
    if(ANET_VISION_MEDIA_USE_ROCKCHIP_BACKEND)
        target_link_libraries(anet_vision_nn PRIVATE rockchip_rga)
    endif()
endif()

# Ensure all ExternalProject third-party targets are built before compiling NN
add_dependencies(anet_vision_nn third_build)
