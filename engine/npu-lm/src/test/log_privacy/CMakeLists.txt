# log_privacy tests: what the request log does by default (WP-15), and no network client in the sources.
# No NPU, no XRT, no Boost to link, so this builds and runs on Linux CI as well as Windows.
#   cmake -S src/test/log_privacy -B build-log-privacy && cmake --build build-log-privacy && ctest --test-dir build-log-privacy
cmake_minimum_required(VERSION 3.22)
project(log_privacy_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ANET_NPU_LM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

# The switches and the request-body redaction (headers only).
add_executable(test_log_privacy test_log_privacy.cpp)
target_include_directories(test_log_privacy PRIVATE "${ANET_NPU_LM_SOURCE_DIR}/include")

# Source checks: every "Model RAW Output" dump goes through one helper, no source includes a network client.
add_executable(test_log_privacy_sources test_log_privacy_sources.cpp)
target_compile_definitions(test_log_privacy_sources PRIVATE ANET_NPU_LM_SOURCE_DIR="${ANET_NPU_LM_SOURCE_DIR}")

enable_testing()
add_test(NAME test_log_privacy COMMAND test_log_privacy)
add_test(NAME test_log_privacy_sources COMMAND test_log_privacy_sources)
