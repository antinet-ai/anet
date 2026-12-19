load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//python/anet_runtime_micro/signal:__subpackages__"],
    licenses = ["notice"],
)

cc_library(
    name = "kernel_utils",
    srcs = ["kernel_utils.cc"],
    hdrs = ["kernel_utils.h"],
    deps = [
        "//externals/anet_framework/c:kernels",
        "//externals/anet_framework/c:tf_datatype",
        "//externals/anet_framework/c:tf_status",
        "//externals/anet_framework/c:tf_tensor",
    ],
)

cc_library(
    name = "delay_kernel",
    srcs = ["delay_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:circular_buffer",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "energy_kernel",
    srcs = ["energy_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:complex",
        "//signal/src:energy",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "fft_kernel",
    srcs = ["fft_kernels.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:fft_auto_scale",
        "//signal/src:irfft",
        "//signal/src:rfft",
        "//externals/anet_framework/c:kernels",
        "//externals/anet_framework/c:tf_datatype",
    ],
    alwayslink = True,
)

cc_library(
    name = "filter_bank_kernels",
    srcs = ["filter_bank_kernels.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:filter_bank",
        "//signal/src:filter_bank_log",
        "//signal/src:filter_bank_spectral_subtraction",
        "//signal/src:filter_bank_square_root",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "framer_kernel",
    srcs = ["framer_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:circular_buffer",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "overlap_add_kernel",
    srcs = ["overlap_add_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:overlap_add",
        "//externals/anet_framework/c:kernels",
        "//externals/anet_framework/c:tf_datatype",
    ],
    alwayslink = True,
)

cc_library(
    name = "pcan_kernel",
    srcs = ["pcan_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:pcan_argc_fixed",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "stacker_kernel",
    srcs = ["stacker_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:circular_buffer",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)

cc_library(
    name = "window_kernel",
    srcs = ["window_kernel.cc"],
    deps = [
        ":kernel_utils",
        "//signal/src:window",
        "//externals/anet_framework/c:kernels",
    ],
    alwayslink = True,
)
