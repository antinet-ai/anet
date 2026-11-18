load("//python:py_rules.bzl", "anet_micro_runtime_py_binary", "anet_micro_runtime_py_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

anet_micro_runtime_cc_library(
    name = "model",
    srcs = [
        "//anet_runtime/micro/examples/hello_world/models:generated_hello_world_float_model_cc",
        "//anet_runtime/micro/examples/hello_world/models:generated_hello_world_int8_model_cc",
    ],
    hdrs = [
        "//anet_runtime/micro/examples/hello_world/models:generated_hello_world_float_model_hdr",
        "//anet_runtime/micro/examples/hello_world/models:generated_hello_world_int8_model_hdr",
    ],
)

anet_micro_runtime_cc_test(
    name = "hello_world_test",
    srcs = [
        "hello_world_test.cc",
    ],
    visibility = ["//anet_runtime/micro:__subpackages__"],
    deps = [
        ":model",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:recording_allocators",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_py_binary(
    name = "evaluate",
    srcs = ["evaluate.py"],
    data = ["//anet_runtime/micro/examples/hello_world/models:hello_world_float.tflite"],
    deps = [
        "//python/anet_runtime_micro:runtime",
        "//third_party/py/numpy",
        "//third_party/anet_runtime/python:lite",
    ],
)

anet_micro_runtime_py_test(
    name = "evaluate_test",
    srcs = ["evaluate_test.py"],
    data = [
        "//anet_runtime/micro/examples/hello_world/models:hello_world_float.tflite",
        "//anet_runtime/micro/examples/hello_world/models:hello_world_int8.tflite",
    ],
    tags = [
        "noasan",
        "nomsan",
        "noubsan",
    ],
    deps = [
        ":evaluate",
    ],
)
