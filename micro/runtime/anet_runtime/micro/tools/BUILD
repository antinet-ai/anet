load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load(
    "//python:py_rules.bzl",
    "pybind_extension",
    "anet_micro_runtime_py_binary",
    "anet_micro_runtime_py_library",
    "anet_micro_runtime_py_test",
)
load("//anet_runtime/micro:build_def.bzl", "INCOMPATIBLE_WITH_WINDOWS")
load("//anet_runtime/micro:extra_rules.bzl", "anet_micro_runtime_application_friends")
load("//third_party/flatbuffers:build_defs.bzl", "flatbuffer_cc_library", "flatbuffer_py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
    licenses = ["notice"],
)

package_group(
    name = "anet_micro_runtime_tools",
    packages = ["//anet_runtime/micro/tools/..."],
)

package_group(
    name = "application_friends",
    packages = anet_micro_runtime_application_friends(),
)

anet_micro_runtime_py_library(
    name = "flatbuffer_utils",
    srcs = ["flatbuffer_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//anet_runtime/micro/python:schema_util",
        "//third_party/flatbuffers:runtime_py",
    ],
)

anet_micro_runtime_py_library(
    name = "test_utils",
    srcs = ["test_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//third_party/flatbuffers:runtime_py",
    ],
)

anet_micro_runtime_py_test(
    name = "flatbuffer_utils_test",
    srcs = ["flatbuffer_utils_test.py"],
    deps = [
        ":flatbuffer_utils",
        ":test_utils",
        "//anet_runtime/micro/python:schema_py",
    ],
)

anet_micro_runtime_py_library(
    name = "model_editor",
    srcs = ["model_editor.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":tensor_type",
        "//anet_runtime/micro/python:schema_py",
        "//third_party/flatbuffers:runtime_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_test(
    name = "model_editor_test",
    size = "small",
    srcs = ["model_editor_test.py"],
    deps = [
        ":model_editor",
        "//anet_runtime/micro/python:schema_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_library(
    name = "tensor_type",
    srcs = ["tensor_type.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_test(
    name = "tensor_type_test",
    size = "small",
    srcs = ["tensor_type_test.py"],
    deps = [
        ":tensor_type",
        "//anet_runtime/micro/python:schema_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_binary(
    name = "randomize_weights",
    srcs = ["randomize_weights.py"],
    deps = [
        ":flatbuffer_utils",
    ],
)

anet_micro_runtime_py_binary(
    name = "strip_strings",
    srcs = ["strip_strings.py"],
    deps = [
        ":flatbuffer_utils",
    ],
)

anet_micro_runtime_py_binary(
    name = "visualize",
    srcs = ["visualize.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_test(
    name = "visualize_test",
    srcs = ["visualize_test.py"],
    deps = [
        ":test_utils",
        ":visualize",
    ],
)

anet_micro_runtime_py_library(
    name = "generate_cc_arrays_lib",
    srcs = ["generate_cc_arrays.py"],
    deps = [
        "//third_party/py/PIL:pil",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_binary(
    name = "generate_cc_arrays",
    srcs = ["generate_cc_arrays.py"],
    deps = [
        "//third_party/py/PIL:pil",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_binary(
    name = "requantize_flatbuffer",
    srcs = [
        "requantize_flatbuffer.py",
        "requantize_flatbuffer_utils.py",
    ],
    deps = [
        ":flatbuffer_utils",
        "//anet_runtime/micro/python:schema_py",
    ],
)

anet_micro_runtime_py_test(
    name = "requantize_flatbuffer_test",
    srcs = ["requantize_flatbuffer_test.py"],
    data = [
        "simple_fc_int16.tflite",
        "simple_fc_int8.tflite",
    ],
    main = "requantize_flatbuffer_test.py",
    tags = [
        "noasan",
        "nomsan",  # Python doesn't like these symbols
        "noubsan",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":flatbuffer_utils",
        ":requantize_flatbuffer",
        "//python/anet_runtime_micro:runtime",
        "//third_party/py/numpy",
    ],
)

pybind_extension(
    name = "anet_runtime_flatbuffer_align_wrapper",  # :anet_runtime_flatbuffer_align_wrapper.so
    srcs = [
        "anet_runtime_flatbuffer_align_wrapper.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        "//anet_runtime/micro/schema:schema_fbs",
        "//third_party/flatbuffers",
    ],
)

anet_micro_runtime_py_binary(
    name = "anet_runtime_flatbuffer_align",
    srcs = [
        "anet_runtime_flatbuffer_align.py",
    ],
    data = [
        ":anet_runtime_flatbuffer_align_wrapper.so",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
    ],
)

anet_micro_runtime_py_library(
    name = "model_transforms_utils",
    srcs = ["model_transforms_utils.py"],
    data = [
        ":anet_runtime_flatbuffer_align_wrapper.so",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    visibility = [
        ":application_friends",
        ":anet_micro_runtime_tools",
    ],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//anet_runtime/micro/python:schema_util",
    ],
)

anet_micro_runtime_py_library(
    name = "anet_micro_runtime_model_transforms_lib",
    srcs = ["anet_micro_runtime_model_transforms_lib.py"],
    data = [
        ":anet_runtime_flatbuffer_align",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    visibility = [
        ":application_friends",
        ":anet_micro_runtime_tools",
        "//:__subpackages__",
    ],
    deps = [
        ":flatbuffer_utils",
        ":model_transforms_utils",
        "//python/anet_runtime_micro:runtime",
        "//third_party/py/numpy",
    ],
)

cc_binary(
    name = "layer_by_layer_output_tool",
    srcs = ["layer_by_layer.cc"],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":layer_by_layer_schema",
        "//anet_runtime/micro:micro_allocator",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_context",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_resource_variable",
        "//anet_runtime/micro:micro_utils",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro/kernels:kernel_util",
        "//anet_runtime/micro/schema:schema_fbs",
        "//anet_runtime/micro/tools/benchmarking:op_resolver",
        "//third_party/flatbuffers",
    ],
)

build_test(
    name = "layer_by_layer_output_tool_build_test",
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    targets = [":layer_by_layer_output_tool"],
)

anet_micro_runtime_py_binary(
    name = "anet_micro_runtime_model_transforms",
    srcs = ["anet_micro_runtime_model_transforms.py"],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":anet_micro_runtime_model_transforms_lib",
    ],
)

anet_micro_runtime_py_test(
    name = "anet_micro_runtime_model_transforms_test",
    srcs = ["anet_micro_runtime_model_transforms_test.py"],
    data = [
        "//anet_runtime/micro/models",
    ],
    main = "anet_micro_runtime_model_transforms_test.py",
    tags = [
        "noasan",
        "nomsan",
        "noubsan",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":anet_micro_runtime_model_transforms_lib",
        "//anet_runtime/micro/examples/recipes:resource_variables_lib",
    ],
)

anet_micro_runtime_py_binary(
    name = "layer_by_layer_debugger",
    srcs = ["layer_by_layer_debugger.py"],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":flatbuffer_utils",
        ":layer_by_layer_schema_py",
        ":model_transforms_utils",
        "//python/anet_runtime_micro:runtime",
        "//third_party/anet_runtime/python:lite",
    ],
)

flatbuffer_cc_library(
    name = "layer_by_layer_schema",
    srcs = ["layer_by_layer_schema.fbs"],
)

flatbuffer_py_library(
    name = "layer_by_layer_schema_py",
    srcs = ["layer_by_layer_schema.fbs"],
)

anet_micro_runtime_py_binary(
    name = "refresh_compile_commands",
    srcs = ["ci_build/generate_compile_commands.py"],
    main = "ci_build/generate_compile_commands.py",
    visibility = ["//visibility:public"],
)
