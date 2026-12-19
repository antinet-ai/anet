load(
    "//anet_runtime/micro:build_def.bzl",
    "anet_micro_runtime_cc_library",
    "anet_micro_runtime_cc_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

anet_micro_runtime_cc_library(
    name = "ibuffer_allocator",
    hdrs = [
        "ibuffer_allocator.h",
    ],
    deps = [
        "//anet_runtime/micro:micro_common",
    ],
)

anet_micro_runtime_cc_library(
    name = "non_persistent_arena_buffer_allocator",
    srcs = ["non_persistent_arena_buffer_allocator.cc"],
    hdrs = ["non_persistent_arena_buffer_allocator.h"],
    deps = [
        ":ibuffer_allocator",
        "//anet_runtime/micro:memory_helpers",
        "//anet_runtime/micro:micro_arena_constants",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

anet_micro_runtime_cc_test(
    name = "non_persistent_arena_buffer_allocator_test",
    srcs = ["non_persistent_arena_buffer_allocator_test.cc"],
    deps = [
        ":non_persistent_arena_buffer_allocator",
        "//anet_runtime/micro:test_helpers",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "persistent_arena_buffer_allocator",
    srcs = ["persistent_arena_buffer_allocator.cc"],
    hdrs = ["persistent_arena_buffer_allocator.h"],
    deps = [
        ":ibuffer_allocator",
        "//anet_runtime/micro:memory_helpers",
        "//anet_runtime/micro:micro_arena_constants",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

anet_micro_runtime_cc_test(
    name = "persistent_arena_buffer_allocator_test",
    srcs = ["persistent_arena_buffer_allocator_test.cc"],
    deps = [
        ":persistent_arena_buffer_allocator",
        "//anet_runtime/micro:test_helpers",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "simple_memory_allocator",
    srcs = [
        "single_arena_buffer_allocator.cc",
    ],
    hdrs = [
        "single_arena_buffer_allocator.h",
    ],
    deps = [
        ":ibuffer_allocator",
        "//anet_runtime/micro:memory_helpers",
        "//anet_runtime/micro:micro_arena_constants",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_log",
    ],
)

anet_micro_runtime_cc_test(
    name = "simple_memory_allocator_test",
    srcs = [
        "single_arena_buffer_allocator_test.cc",
    ],
    deps = [
        ":simple_memory_allocator",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:test_helpers",
        "//anet_runtime/micro/testing:micro_test",
    ],
)

anet_micro_runtime_cc_library(
    name = "recording_simple_memory_allocator",
    srcs = [
        "recording_single_arena_buffer_allocator.cc",
    ],
    hdrs = [
        "recording_single_arena_buffer_allocator.h",
    ],
    deps = [
        ":simple_memory_allocator",
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:micro_framework",
    ],
)

anet_micro_runtime_cc_test(
    name = "recording_simple_memory_allocator_test",
    srcs = [
        "recording_single_arena_buffer_allocator_test.cc",
    ],
    deps = [
        ":recording_simple_memory_allocator",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:test_helpers",
        "//anet_runtime/micro/testing:micro_test",
    ],
)
