load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//python:py_rules.bzl", "pybind_extension", "anet_micro_runtime_oss_manual_tags")

# These targets integrate ANET_MICRO_RUNTIME signal custom ops with full Antinet runtime and
# Antinet runtime. They are marked "manual" in standalone ANET_MICRO_RUNTIME builds because they
# require external @org_anet_framework (and @anet_full_runtime for signal_anet_full_runtime_test)
# dependencies.
package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "signal_ops_registerer",
    srcs = ["signal_ops_registerer.cc"],
    hdrs = ["signal_ops_registerer.h"],
    tags = anet_micro_runtime_oss_manual_tags(),
    deps = [
        "//signal/lite/kernels:signal_ops",
        "@org_anet_framework//anet_runtime:mutable_op_resolver",
    ],
)

pybind_extension(
    name = "pywrap_signal_ops",  # :pywrap_signal_ops.so
    srcs = ["signal_ops_wrapper.cc"],
    tags = anet_micro_runtime_oss_manual_tags(),
    deps = [
        ":signal_ops_registerer",
        "@org_anet_framework//anet_runtime:mutable_op_resolver",
    ],
)

cc_test(
    name = "signal_ops_test",
    size = "small",
    srcs = ["signal_ops_test.cc"],
    tags = anet_micro_runtime_oss_manual_tags(),
    deps = [
        ":signal_ops_registerer",
        "//signal/lite/kernels:signal_ops",
        "//third_party/flatbuffers:runtime_cc",
        "//third_party/anet_runtime/c:common",
        "@com_google_googletest//:gtest_main",
        "@org_anet_framework//anet_runtime:mutable_op_resolver",
        "@org_anet_framework//anet_runtime/kernels:test_util",
        "@org_anet_framework//anet_runtime/schema:schema_fbs",
    ],
)

cc_test(
    name = "signal_anet_full_runtime_test",
    size = "small",
    srcs = ["signal_anet_full_runtime_test.cc"],
    tags = anet_micro_runtime_oss_manual_tags(),
    deps = [
        "//signal/lite/kernels:signal_ops",
        "//third_party/flatbuffers:runtime_cc",
        "//third_party/anet_runtime/c:c_api_opaque",
        "@com_google_googletest//:gtest_main",
        "@anet_full_runtime//anet_full_runtime/c/options:anet_full_runtime_cpu_options",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_api_types",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_buffer_ref",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_common",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_compiled_model",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_environment",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_options",
        "@anet_full_runtime//anet_full_runtime/cc:anet_full_runtime_tensor_buffer",
        "@anet_full_runtime//anet_full_runtime/cc/options:anet_full_runtime_cpu_options",
        "@anet_full_runtime//anet_full_runtime/anet_runtime_support/custom_op",
        "@org_anet_framework//anet_runtime/schema:schema_fbs",
    ],
)
