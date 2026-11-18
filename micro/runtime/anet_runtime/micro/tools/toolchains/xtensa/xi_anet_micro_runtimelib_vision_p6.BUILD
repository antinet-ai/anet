load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

cc_library(
    name = "xi_anet_micro_runtimelib_vision_p6",
    srcs = glob(["**/*.cc"]),
    hdrs = glob(["**/*.h"]),
    copts = [
        "-DINCLUDE_XI_CNN",
        "-DIDMA_APP_USE_XTOS",
        "-DXI_ERROR_LEVEL=XI_ERROR_LEVEL_NO_ERROR",
        "-DCNNRT_PERF_LEVEL=CNNRT_PERF_LEVEL_NONE",
        "-Wno-shadow",
    ],
    includes = [
        "flk/include",
        "kernels/include",
        "runtime/include",
    ],
    linkopts = ["-lidma-xtos"],
)
