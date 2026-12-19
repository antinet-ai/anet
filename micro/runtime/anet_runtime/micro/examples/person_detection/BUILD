# Description:
#   Antinet micro runtime Vision Example.
load("@bazel_skylib//rules:build_test.bzl", "build_test")
load(
    "//anet_runtime/micro:build_def.bzl",
    "generate_cc_arrays",
    "anet_micro_runtime_cc_binary",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)
load(
    "//anet_runtime/micro/tools/toolchains:platform_suites.bzl",
    "anet_micro_runtime_platform_target",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

anet_micro_runtime_cc_library(
    name = "model_settings",
    srcs = [
        "model_settings.cc",
    ],
    hdrs = [
        "model_settings.h",
    ],
)

generate_cc_arrays(
    name = "generated_no_person_bmp_cc",
    src = "testdata/no_person.bmp",
    out = "testdata/no_person_image_data.cc",
)

generate_cc_arrays(
    name = "generated_no_person_bmp_hdr",
    src = "testdata/no_person.bmp",
    out = "testdata/no_person_image_data.h",
)

generate_cc_arrays(
    name = "generated_person_bmp_cc",
    src = "testdata/person.bmp",
    out = "testdata/person_image_data.cc",
)

generate_cc_arrays(
    name = "generated_person_bmp_hdr",
    src = "testdata/person.bmp",
    out = "testdata/person_image_data.h",
)

anet_micro_runtime_cc_library(
    name = "person_detect_model_data",
    srcs = [
        "//anet_runtime/micro/models:generated_person_detect_model_cc",
    ],
    hdrs = [
        "//anet_runtime/micro/models:generated_person_detect_model_hdr",
    ],
)

anet_micro_runtime_cc_library(
    name = "simple_images_test_data",
    srcs = [
        ":generated_no_person_bmp_cc",
        ":generated_person_bmp_cc",
    ],
    hdrs = [
        ":generated_no_person_bmp_hdr",
        ":generated_person_bmp_hdr",
    ],
    deps = [
        ":model_settings",
    ],
)

anet_micro_runtime_cc_test(
    name = "person_detection_test",
    srcs = ["person_detection_test.cc"],
    deps = [
        ":model_settings",
        ":person_detect_model_data",
        ":simple_images_test_data",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

[
    anet_micro_runtime_platform_target(
        name = "person_detection_test_%s" % profile,
        profile = profile,
        target = ":person_detection_test",
    )
    for profile in [
        "corstone300",
        "cortex_m4",
        "cortex_m55",
        "xtensa_hifi3z",
        "xtensa_hifi5",
    ]
]

anet_micro_runtime_cc_library(
    name = "image_provider",
    srcs = [
        "image_provider.cc",
    ],
    hdrs = [
        "image_provider.h",
    ],
    deps = [
        ":model_settings",
        "//anet_runtime/micro:micro_common",
    ],
)

anet_micro_runtime_cc_test(
    name = "image_provider_test",
    srcs = [
        "image_provider_test.cc",
    ],
    deps = [
        ":image_provider",
        ":model_settings",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "detection_responder",
    srcs = [
        "detection_responder.cc",
    ],
    hdrs = [
        "detection_responder.h",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_log",
    ],
)

anet_micro_runtime_cc_test(
    name = "detection_responder_test",
    srcs = [
        "detection_responder_test.cc",
    ],
    deps = [
        ":detection_responder",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_binary(
    name = "person_detection",
    srcs = [
        "main.cc",
        "main_functions.cc",
        "main_functions.h",
    ],
    deps = [
        ":detection_responder",
        ":image_provider",
        ":model_settings",
        ":person_detect_model_data",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_log",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:system_setup",
    ],
)

build_test(
    name = "person_detection_build_test",
    targets = [":person_detection"],
)
