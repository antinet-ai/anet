load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

cc_library(
    name = "nnlib_hifi5",
    srcs = glob(
        ["algo/**/*.c"],
        exclude = [
            "algo/layers/cnn/src/xa_nn_cnn_api.c",
            "algo/layers/gru/src/xa_nn_gru_api.c",
            "algo/layers/lstm/src/xa_nn_lstm_api.c",
        ],
    ),
    hdrs = glob([
        "algo/**/*.h",
        "include/**/*.h",
    ]),
    copts = [
        "-x",
        "c",
        "-Wno-shadow",
        "-Wno-unused-function",
        "-Wno-invalid-command-line-argument",
    ],
    defines = [
        "NNLIB_V2=1",
        "MODEL_INT16=1",
        "EIGEN_NO_MALLOC=1",
        "hifi5=1",
    ],
    includes = [
        ".",
        "algo/common/include",
        "algo/kernels",
        "algo/ndsp/hifi5/include",
        "include",
        "include/nnlib",
    ],
)
