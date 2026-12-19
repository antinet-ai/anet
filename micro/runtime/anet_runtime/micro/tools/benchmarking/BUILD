load("@bazel_skylib//rules:build_test.bzl", "build_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_binary",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_defines",
)

package(default_applicable_licenses = ["//:license"])

anet_micro_runtime_cc_library(
    name = "op_resolver",
    hdrs = ["op_resolver.h"],
    visibility = ["//anet_runtime/micro/tools:__subpackages__"],
    deps = ["//anet_runtime/micro:op_resolvers"],
)

anet_micro_runtime_cc_library(
    name = "metrics",
    srcs = ["metrics.cc"],
    hdrs = ["metrics.h"],
    deps = [
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:recording_allocators",
    ],
)

anet_micro_runtime_cc_library(
    name = "generic_benchmark_lib",
    srcs = ["generic_model_benchmark.cc"],
    hdrs = ["show_meta_data.h"],
    defines = anet_micro_runtime_defines() + ["GENERIC_BENCHMARK_NO_META_DATA"],
    deps = [
        ":metrics",
        ":op_resolver",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_context",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:recording_allocators",
        "//anet_runtime/micro:system_setup",
    ],
)

anet_micro_runtime_cc_binary(
    name = "anet_micro_runtime_benchmark",
    deps = [":generic_benchmark_lib"],
)

build_test(
    name = "anet_micro_runtime_benchmark_build_test",
    targets = [":anet_micro_runtime_benchmark"],
)
