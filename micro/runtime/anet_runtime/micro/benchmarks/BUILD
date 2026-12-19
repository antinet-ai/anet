# Description:
#   Antinet micro runtimecontroller benchmarks.

load("@bazel_skylib//rules:build_test.bzl", "build_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_binary",
    "anet_micro_runtime_cc_library",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

package_group(
    name = "micro_top_level",
    packages = ["//anet_runtime/micro"],
)

anet_micro_runtime_cc_library(
    name = "micro_benchmark",
    hdrs = [
        "micro_benchmark.h",
    ],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler_interface",
        "//anet_runtime/micro:micro_resource_variable",
        "//anet_runtime/micro:micro_time",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:recording_allocators",
    ],
)

anet_micro_runtime_cc_library(
    name = "keyword_scrambled_model_data",
    srcs = [
        "//anet_runtime/micro/models:generated_keyword_scrambled_model_cc",
    ],
    hdrs = [
        "//anet_runtime/micro/models:generated_keyword_scrambled_model_hdr",
    ],
    visibility = [
        ":micro_top_level",
    ],
)

anet_micro_runtime_cc_binary(
    name = "keyword_benchmark",
    srcs = ["keyword_benchmark.cc"],
    deps = [
        ":keyword_scrambled_model_data",
        ":micro_benchmark",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/kernels:micro_ops",
    ],
)

anet_micro_runtime_cc_library(
    name = "keyword_scrambled_8bit_model_data",
    srcs = [
        "//anet_runtime/micro/models:generated_keyword_scrambled_8bit_model_cc",
    ],
    hdrs = [
        "//anet_runtime/micro/models:generated_keyword_scrambled_8bit_model_hdr",
    ],
    visibility = ["//visibility:private"],
)

anet_micro_runtime_cc_binary(
    name = "keyword_benchmark_8bit",
    srcs = ["keyword_benchmark_8bit.cc"],
    deps = [
        ":keyword_scrambled_8bit_model_data",
        ":micro_benchmark",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/kernels:micro_ops",
    ],
)

anet_micro_runtime_cc_binary(
    name = "person_detection_benchmark",
    srcs = ["person_detection_benchmark.cc"],
    deps = [
        ":micro_benchmark",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:micro_utils",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/examples/person_detection:model_settings",
        "//anet_runtime/micro/examples/person_detection:person_detect_model_data",
        "//anet_runtime/micro/examples/person_detection:simple_images_test_data",
        "//anet_runtime/micro/kernels:micro_ops",
    ],
)

build_test(
    name = "benchmarks_build_test",
    targets = [
        ":keyword_benchmark",
        ":keyword_benchmark_8bit",
        ":person_detection_benchmark",
    ],
)
