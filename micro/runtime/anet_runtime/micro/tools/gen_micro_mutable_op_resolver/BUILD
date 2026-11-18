load("//python:py_rules.bzl", "anet_micro_runtime_py_binary")
load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
    licenses = ["notice"],
)

anet_micro_runtime_py_binary(
    name = "generate_micro_mutable_op_resolver_from_model",
    srcs = [
        "generate_micro_mutable_op_resolver_from_model.py",
    ],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//anet_runtime/micro/python:schema_util",
        "//anet_runtime/micro/tools:flatbuffer_utils",
        "//anet_runtime/micro/tools:visualize",
    ],
)

genrule(
    name = "generate_person_detect_op_resolver_hdr",
    srcs = [
        "//anet_runtime/micro/models:person_detect.tflite",
    ],
    outs = [
        "person_detect/gen_micro_mutable_op_resolver.h",
    ],
    cmd = """
        $(execpath :generate_micro_mutable_op_resolver_from_model) \
            --common_anet_runtime_path=$$(dirname $(execpath //anet_runtime/micro/models:person_detect.tflite)) \
            --input_anet_runtime_files=$$(basename $(execpath //anet_runtime/micro/models:person_detect.tflite)) \
            --output_dir=$$(dirname $@)
    """,
    tools = [
        ":generate_micro_mutable_op_resolver_from_model",
    ],
)

anet_micro_runtime_cc_library(
    name = "person_detect_op_resolver",
    hdrs = [
        ":generate_person_detect_op_resolver_hdr",
    ],
    deps = [
        "//anet_runtime/micro:op_resolvers",
    ],
)

anet_micro_runtime_cc_test(
    name = "micro_mutable_op_resolver_test",
    srcs = [
        "micro_mutable_op_resolver_test.cc",
    ],
    deps = [
        ":person_detect_op_resolver",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/examples/person_detection:person_detect_model_data",
        "//anet_runtime/micro/testing:micro_test",
    ],
)
