# Catalog-only tests: no NPU, no XRT runtime library, so this builds and runs on
# Linux CI as well as Windows.
cmake_minimum_required(VERSION 3.22)
project(model_list_platform_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ANET_NPU_LM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_model_list_platform
    test_model_list_platform.cpp
    "${ANET_NPU_LM_SOURCE_DIR}/common/npu_platform.cpp")
target_include_directories(test_model_list_platform PRIVATE
    "${ANET_NPU_LM_SOURCE_DIR}/include")
target_compile_definitions(test_model_list_platform PRIVATE
    ANET_NPU_LM_TEST_MODEL_LIST_PATH="${ANET_NPU_LM_SOURCE_DIR}/model_list.json"
    ANET_NPU_LM_TEST_VALID_CATALOG_OVERLAY="${CMAKE_CURRENT_LIST_DIR}/fixtures/valid-model-catalog-overlay-v1.json"
    ANET_NPU_LM_TEST_INVALID_CATALOG_OVERLAY="${CMAKE_CURRENT_LIST_DIR}/fixtures/invalid-model-catalog-overlay-v1.json"
    ANET_NPU_LM_TEST_CATALOG_OVERLAY_SCHEMA="${ANET_NPU_LM_SOURCE_DIR}/schemas/model-catalog-overlay-v1.schema.json")

enable_testing()
add_test(NAME test_model_list_platform COMMAND test_model_list_platform)
