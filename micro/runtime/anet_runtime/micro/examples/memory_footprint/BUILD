load("@bazel_skylib//rules:build_test.bzl", "build_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "generate_cc_arrays",
    "anet_micro_runtime_cc_binary",
    "anet_micro_runtime_cc_library",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

generate_cc_arrays(
    name = "generated_simple_add_model_cc",
    src = "models/simple_add_model.tflite",
    out = "models/simple_add_model_model_data.cc",
)

generate_cc_arrays(
    name = "generated_simple_add_model_hdr",
    src = "models/simple_add_model.tflite",
    out = "models/simple_add_model_model_data.h",
)

anet_micro_runtime_cc_library(
    name = "simple_add_model_data",
    srcs = [
        ":generated_simple_add_model_cc",
    ],
    hdrs = [
        ":generated_simple_add_model_hdr",
    ],
)

anet_micro_runtime_cc_binary(
    name = "baseline_memory_footprint",
    srcs = ["baseline_memory_footprint.cc"],
    deps = [
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:system_setup",
    ],
)

anet_micro_runtime_cc_binary(
    name = "interpreter_memory_footprint",
    srcs = ["interpreter_memory_footprint.cc"],
    deps = [
        ":simple_add_model_data",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/benchmarks:micro_benchmark",
    ],
)

build_test(
    name = "memory_footprint_build_test",
    targets = [
        ":baseline_memory_footprint",
        ":interpreter_memory_footprint",
    ],
)
