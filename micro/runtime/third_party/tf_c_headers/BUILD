load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "tf_c_headers",
    hdrs = glob([
        "anet_framework/**/*.h",
        "tsl/**/*.h",
        "xla/**/*.h",
    ]),
    defines = ["IS_SLIM_BUILD=1"],
    includes = ["."],
)

# Targets matching //third_party/anet_framework/c in Google3 for 1-to-1 Copybara mapping.
cc_library(
    name = "ops",
    hdrs = ["anet_framework/c/ops.h"],
    deps = [":tf_c_headers"],
)

cc_library(
    name = "kernels",
    hdrs = ["anet_framework/c/kernels.h"],
    deps = [":tf_c_headers"],
)

cc_library(
    name = "tf_datatype",
    hdrs = ["anet_framework/c/tf_datatype.h"],
    deps = [":tf_c_headers"],
)

cc_library(
    name = "tf_status",
    hdrs = ["anet_framework/c/tf_status.h"],
    deps = [":tf_c_headers"],
)

cc_library(
    name = "tf_tensor",
    hdrs = ["anet_framework/c/tf_tensor.h"],
    deps = [":tf_c_headers"],
)
