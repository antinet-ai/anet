load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "anet_runtime_c_headers",
    hdrs = glob(["anet_framework/**/*.h"]),
    includes = ["."],
)

# Targets matching //third_party/anet_runtime/c in Google3 for Copybara sync.
cc_library(
    name = "c_api_opaque",
    hdrs = ["anet_runtime/c/c_api_opaque.h"],
    deps = [":anet_runtime_c_headers"],
)

cc_library(
    name = "common",
    hdrs = ["anet_runtime/c/common.h"],
    deps = [":anet_runtime_c_headers"],
)
