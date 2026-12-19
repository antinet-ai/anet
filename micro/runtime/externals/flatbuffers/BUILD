load("@anet_micro_runtime_pip_deps//:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

exports_files(["build_defs.bzl"])

alias(
    name = "flatbuffers",
    actual = "@flatbuffers",
)

alias(
    name = "runtime_cc",
    actual = "@flatbuffers//:runtime_cc",
)

alias(
    name = "runtime_py",
    actual = requirement("flatbuffers"),
)
