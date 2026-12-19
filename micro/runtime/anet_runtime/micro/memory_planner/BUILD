load("@rules_cc//cc:cc_test.bzl", "cc_test")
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
    name = "micro_memory_planner",
    hdrs = [
        "micro_memory_planner.h",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
    ],
)

anet_micro_runtime_cc_library(
    name = "linear_memory_planner",
    srcs = [
        "linear_memory_planner.cc",
    ],
    hdrs = [
        "linear_memory_planner.h",
    ],
    deps = [
        ":micro_memory_planner",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

anet_micro_runtime_cc_library(
    name = "greedy_memory_planner",
    srcs = [
        "greedy_memory_planner.cc",
    ],
    hdrs = [
        "greedy_memory_planner.h",
    ],
    deps = [
        ":micro_memory_planner",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

cc_test(
    name = "linear_memory_planner_test",
    srcs = [
        "linear_memory_planner_test.cc",
    ],
    deps = [
        ":linear_memory_planner",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

cc_test(
    name = "greedy_memory_planner_test",
    srcs = [
        "greedy_memory_planner_test.cc",
    ],
    deps = [
        ":greedy_memory_planner",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "memory_plan_struct",
    hdrs = [
        "memory_plan_struct.h",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_utils",
    ],
)

anet_micro_runtime_cc_library(
    name = "non_persistent_buffer_planner_shim",
    srcs = ["non_persistent_buffer_planner_shim.cc"],
    hdrs = [
        "non_persistent_buffer_planner_shim.h",
    ],
    deps = [
        ":memory_plan_struct",
        ":micro_memory_planner",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

cc_test(
    name = "non_persistent_buffer_planner_shim_test",
    srcs = [
        "non_persistent_buffer_planner_shim_test.cc",
    ],
    deps = [
        ":non_persistent_buffer_planner_shim",
        "//anet_runtime/micro/testing:micro_test",
    ],
)
