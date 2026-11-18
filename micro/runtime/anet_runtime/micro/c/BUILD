load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

anet_micro_runtime_cc_library(
    name = "c_api_types",
    hdrs = ["c_api_types.h"],
    deps = [
        "//anet_runtime/micro:micro_common",
    ],
)

anet_micro_runtime_cc_library(
    name = "common",
    hdrs = [
        "builtin_op_data.h",
        "common.h",
    ],
    deps = [
        ":c_api_types",
        "//anet_runtime/micro:builtin_op_data",
        "//anet_runtime/micro:micro_common",
    ],
)

anet_micro_runtime_cc_library(
    name = "builtin_op_data",
    hdrs = ["builtin_op_data.h"],
    deps = [
        ":c_api_types",
        ":common",
        "//anet_runtime/micro:builtin_op_data",
    ],
)
