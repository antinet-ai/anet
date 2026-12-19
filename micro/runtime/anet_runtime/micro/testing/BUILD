load("//python:py_rules.bzl", "anet_micro_runtime_py_binary", "anet_micro_runtime_py_library")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)
load(
    "//anet_runtime/micro:extra_rules.bzl",
    "anet_micro_runtime_kernel_friends",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

package_group(
    name = "anet_runtime_micro",
    packages = ["//..."],
)

package_group(
    name = "kernel_test_friends",
    packages = anet_micro_runtime_kernel_friends(),
)

anet_micro_runtime_cc_library(
    name = "micro_test",
    hdrs = [
        "micro_test.h",
        "micro_test_v2.h",
    ],
    visibility = [
        ":kernel_test_friends",
        ":anet_runtime_micro",
    ],
    deps = [
        "//anet_runtime/micro:debug_log",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_utils",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro:test_helpers",
    ],
)

anet_micro_runtime_cc_library(
    name = "test_all_op_resolver",
    hdrs = [
        "test_all_op_resolver.h",
    ],
    visibility = [
        ":kernel_test_friends",
        ":anet_runtime_micro",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:op_resolvers",
    ],
)

anet_micro_runtime_cc_test(
    name = "test_all_op_resolver_test",
    srcs = [
        "test_all_op_resolver_test.cc",
    ],
    visibility = [
        ":anet_runtime_micro",
    ],
    deps = [
        ":micro_test",
        ":test_all_op_resolver",
    ],
)

anet_micro_runtime_cc_test(
    name = "util_test",
    srcs = [
        "util_test.cc",
    ],
    visibility = [
        ":anet_runtime_micro",
    ],
    deps = [
        ":micro_test",
    ],
)

anet_micro_runtime_cc_test(
    name = "util_v2_test",
    srcs = [
        "util_v2_test.cc",
    ],
    visibility = [
        ":anet_runtime_micro",
    ],
    deps = [
        ":micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "test_conv_model",
    srcs = [
        "test_conv_model.cc",
    ],
    hdrs = [
        "test_conv_model.h",
    ],
    visibility = [
        ":anet_runtime_micro",
    ],
)

anet_micro_runtime_py_library(
    name = "generate_test_models_lib",
    srcs = ["generate_test_models.py"],
    data = ["conv_test_model.tflite"],
    visibility = [
        ":anet_runtime_micro",
    ],
    deps = [],
)

anet_micro_runtime_py_binary(
    name = "generate_test_models",
    srcs = ["generate_test_models.py"],
    data = ["conv_test_model.tflite"],
    tags = [
        "noubsan",  # TODO(b/144512025): Fix raw_to_bitmap_test to fix ubsan failure.
    ],
    deps = [],
)
