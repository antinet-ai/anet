load("//python:py_rules.bzl", "anet_micro_runtime_py_binary", "anet_micro_runtime_py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

anet_micro_runtime_py_binary(
    name = "expand_stamp_vars",
    srcs = ["expand_stamp_vars.py"],
)

anet_micro_runtime_py_test(
    name = "expand_stamp_vars_test",
    srcs = ["expand_stamp_vars_test.py"],
    deps = [
        ":expand_stamp_vars",
    ],
)
