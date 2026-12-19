# Description:
#   generated integration test for one specific kernel in a model.
load(
    "//anet_runtime/micro:build_def.bzl",
    "generate_cc_arrays",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

generate_cc_arrays(
    name = "generated_quantize0_model_data_cc",
    src = "quantize0.tflite",
    out = "quantize0_model_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize0_model_data_hdr",
    src = "quantize0.tflite",
    out = "quantize0_model_data.h",
)

generate_cc_arrays(
    name = "generated_quantize1_model_data_cc",
    src = "quantize1.tflite",
    out = "quantize1_model_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize1_model_data_hdr",
    src = "quantize1.tflite",
    out = "quantize1_model_data.h",
)

generate_cc_arrays(
    name = "generated_quantize0_input0_int32_test_data_cc",
    src = "quantize0_input0_int32.csv",
    out = "quantize0_input0_int32_test_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize0_input0_int32_test_data_hdr",
    src = "quantize0_input0_int32.csv",
    out = "quantize0_input0_int32_test_data.h",
)

generate_cc_arrays(
    name = "generated_quantize0_golden_int16_test_data_cc",
    src = "quantize0_golden_int16.csv",
    out = "quantize0_golden_int16_test_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize0_golden_int16_test_data_hdr",
    src = "quantize0_golden_int16.csv",
    out = "quantize0_golden_int16_test_data.h",
)

generate_cc_arrays(
    name = "generated_quantize1_input0_int16_test_data_cc",
    src = "quantize1_input0_int16.csv",
    out = "quantize1_input0_int16_test_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize1_input0_int16_test_data_hdr",
    src = "quantize1_input0_int16.csv",
    out = "quantize1_input0_int16_test_data.h",
)

generate_cc_arrays(
    name = "generated_quantize1_golden_int32_test_data_cc",
    src = "quantize1_golden_int32.csv",
    out = "quantize1_golden_int32_test_data.cc",
)

generate_cc_arrays(
    name = "generated_quantize1_golden_int32_test_data_hdr",
    src = "quantize1_golden_int32.csv",
    out = "quantize1_golden_int32_test_data.h",
)

anet_micro_runtime_cc_library(
    name = "models_and_testdata",
    srcs = [
        "generated_quantize0_golden_int16_test_data_cc",
        "generated_quantize0_input0_int32_test_data_cc",
        "generated_quantize0_model_data_cc",
        "generated_quantize1_golden_int32_test_data_cc",
        "generated_quantize1_input0_int16_test_data_cc",
        "generated_quantize1_model_data_cc",
    ],
    hdrs = [
        "generated_quantize0_golden_int16_test_data_hdr",
        "generated_quantize0_input0_int32_test_data_hdr",
        "generated_quantize0_model_data_hdr",
        "generated_quantize1_golden_int32_test_data_hdr",
        "generated_quantize1_input0_int16_test_data_hdr",
        "generated_quantize1_model_data_hdr",
    ],
)

anet_micro_runtime_cc_test(
    name = "integration_test",
    srcs = [
        "integration_tests.cc",
    ],
    deps = [
        ":models_and_testdata",
        "//python/anet_runtime_micro:python_ops_resolver",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:micro_profiler",
        "//anet_runtime/micro:micro_resource_variable",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:recording_allocators",
        "//anet_runtime/micro:system_setup",
        "//anet_runtime/micro/testing:micro_test",
    ],
)
