"""Bazel macros wrapping @rules_python's py_* rules for use in this repository.

The anet_micro_runtime_py_library, anet_micro_runtime_py_test, and anet_micro_runtime_py_binary wrappers inject a
dependency on //:anet_runtime_micro_shim, which synthesizes the "anet_runtime_micro"
top-level package namespace at import time (see //:anet_runtime_micro.py).

The shim is necessary because, under Bzlmod, the main repository's runfiles root
is the fixed name "_main" rather than the module name, so the "anet_runtime_micro"
import prefix used throughout this repository's Python sources (e.g. `from
anet_runtime_micro.anet_framework.lite... import x`) no longer resolves on its own as it
did under the legacy WORKSPACE, where the runfiles root took the workspace name.

Any py_* target whose code imports "anet_runtime_micro.*" must depend on the shim.
These wrappers add that dependency automatically so it need not be repeated in
every target. Prefer them over the native py_library/py_test/py_binary for any
target under the anet_runtime_micro namespace.
"""

load("@pybind11_bazel//:build_defs.bzl", _pybind_extension = "pybind_extension", _pybind_library = "pybind_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_binary", "py_library", "py_test")
load("@rules_python//python:packaging.bzl", _py_package = "py_package", _py_wheel = "py_wheel")
load("@rules_python//python:pip.bzl", _compile_pip_requirements = "compile_pip_requirements")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//anet_runtime/micro:build_def.bzl", "INCOMPATIBLE_WITH_WINDOWS")

compile_pip_requirements = _compile_pip_requirements
py_package = _py_package
py_wheel = _py_wheel
pybind_library = _pybind_library

def anet_micro_runtime_oss_manual_tags():
    """Returns ["manual"] in OSS builds for targets requiring external TF/Antinet runtime deps."""
    return ["manual"]

def anet_micro_runtime_tf_shape_inference_copts():
    """Returns copts for shape_inference_utils when building with full TF."""
    return []

def anet_micro_runtime_tf_shape_inference_deps():
    """Returns extra deps for shape_inference_utils when building with full TF."""
    return []

def pybind_extension(name, **kwargs):
    if "manual" in kwargs.get("tags", []):
        _pybind_library(
            name = name + "_pybind_lib",
            **kwargs
        )
        cc_binary(
            name = name + ".so",
            linkshared = True,
            tags = kwargs.get("tags", []),
            deps = [":" + name + "_pybind_lib"],
        )
    else:
        _pybind_extension(name = name, **kwargs)

def anet_micro_runtime_py_library(deps = [], **kwargs):
    py_library(
        deps = deps + [
            "//:anet_runtime_micro_shim",
        ],
        **kwargs
    )

def anet_micro_runtime_py_binary(deps = [], **kwargs):
    py_binary(
        deps = deps + [
            "//:anet_runtime_micro_shim",
        ],
        **kwargs
    )

def anet_micro_runtime_py_test(deps = [], **kwargs):
    py_test(
        deps = deps + [
            "//:anet_runtime_micro_shim",
        ],
        **kwargs
    )

def anet_micro_runtime_whl_test(name, srcs, **kwargs):
    sh_test(
        name = name,
        srcs = srcs,
        args = [
            "$(rootpath :whl)",
        ] + select({
            "@rules_python//python/config_settings:is_python_3.10": ["$(rootpath @python_3_10//:bin/python3)"],
            "@rules_python//python/config_settings:is_python_3.11": ["$(rootpath @python_3_11//:bin/python3)"],
            "@rules_python//python/config_settings:is_python_3.12": ["$(rootpath @python_3_12//:bin/python3)"],
            "@rules_python//python/config_settings:is_python_3.13": ["$(rootpath @python_3_13//:bin/python3)"],
            "@rules_python//python/config_settings:is_python_3.14": ["$(rootpath @python_3_14//:bin/python3)"],
        }),
        data = [
            ":whl",
            "@python_3_10//:bin/python3",
            "@python_3_11//:bin/python3",
            "@python_3_12//:bin/python3",
            "@python_3_13//:bin/python3",
            "@python_3_14//:bin/python3",
        ],
        **kwargs
    )

def py_anet_micro_runtime_signal_library(
        name,
        srcs = [],
        deps = [],
        visibility = None,
        cc_op_defs = [],
        cc_op_kernels = []):
    """Creates build rules for signal custom ops as shared libraries."""
    binary_path = "ops"
    if srcs:
        binary_path_end_pos = srcs[0].rfind("/")
        binary_path = srcs[0][0:binary_path_end_pos]

    binary_name = binary_path + "/_" + (cc_op_kernels[0][1:] if not cc_op_defs else name) + ".so"

    if cc_op_defs:
        library_name = name + "_cc"
        cc_library(
            name = library_name,
            alwayslink = 1,
            copts = ["-pthread"],
            target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
            deps = cc_op_defs + cc_op_kernels,
        )
        cc_binary(
            name = binary_name,
            copts = ["-pthread"],
            linkopts = select({
                "@platforms//os:macos": ["-Wl,-undefined,dynamic_lookup"],
                "//conditions:default": ["-Wl,--unresolved-symbols=ignore-in-object-files"],
            }),
            linkshared = 1,
            target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
            deps = [
                ":" + library_name,
            ],
        )

    anet_micro_runtime_py_library(
        name = name,
        srcs = srcs,
        data = [":" + binary_name] if cc_op_defs else [],
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
        visibility = visibility,
        deps = deps,
    )

def anet_micro_runtime_signal_op_test(
        name,
        srcs,
        data = [],
        deps = [],
        tags = [],
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
        **kwargs):
    """Creates ANET_MICRO_RUNTIME and Antinet runtime test targets for a signal custom op."""
    common_tags = tags + anet_micro_runtime_oss_manual_tags() + [
        "noasan",
        "nomsan",
        "noubsan",
    ]
    anet_micro_runtime_py_test(
        name = name,
        srcs = srcs,
        data = data,
        tags = common_tags,
        target_compatible_with = target_compatible_with,
        deps = deps,
        **kwargs
    )
    anet_micro_runtime_py_test(
        name = name + "_anet_runtime",
        srcs = srcs,
        main = srcs[0],
        data = data + [
            "//signal/lite/register:pywrap_signal_ops.so",
        ],
        env = {"ANET_MICRO_RUNTIME_SIGNAL_USE_ANET_RUNTIME": "1"},
        tags = common_tags,
        target_compatible_with = target_compatible_with,
        deps = deps + [
            "//third_party/anet_runtime/python:lite",
        ],
        **kwargs
    )
