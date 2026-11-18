load("//python:py_rules.bzl", "anet_micro_runtime_py_library", "anet_micro_runtime_py_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//anet_runtime/micro/kernels:__pkg__"],
    licenses = ["notice"],
)

####################################
# C++ libraries
####################################

anet_micro_runtime_cc_library(
    name = "conv_test_data",
    srcs = ["conv_test_data.cc"],
    hdrs = ["conv_test_data.h"],
    deps = ["//anet_runtime/micro:micro_common"],
)

anet_micro_runtime_cc_library(
    name = "lstm_test_data",
    srcs = ["lstm_test_data.cc"],
    hdrs = [
        "lstm_test_data.h",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:test_helpers",
        "//anet_runtime/micro/kernels:lstm_shared",
        "//anet_runtime/micro/kernels/internal:tensor_utils_no_eigen",
    ],
)

anet_micro_runtime_py_library(
    name = "lstm_test_data_utils",
    srcs = ["lstm_test_data_utils.py"],
    deps = [
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_test(
    name = "lstm_test_data_generator_test",
    srcs = ["lstm_test_data_generator_test.py"],
    deps = [
        ":lstm_test_data_utils",
        "//third_party/py/numpy",
    ],
)
