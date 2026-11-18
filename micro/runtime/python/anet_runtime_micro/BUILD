load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load("//python:py_namespace.bzl", "py_namespace")
load(
    "//python:py_rules.bzl",
    "py_package",
    "py_wheel",
    "pybind_extension",
    "anet_micro_runtime_py_library",
    "anet_micro_runtime_py_test",
    "anet_micro_runtime_whl_test",
)
load("//python/tools:expand_stamp_vars.bzl", "expand_stamp_vars")
load(
    "//anet_runtime/micro:build_def.bzl",
    "INCOMPATIBLE_WITH_WINDOWS",
    "anet_micro_runtime_cc_library",
)
load(
    "//anet_runtime/micro:extra_rules.bzl",
    "anet_micro_runtime_python_op_resolver_friends",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

package_group(
    name = "op_resolver_friends",
    packages = anet_micro_runtime_python_op_resolver_friends(),
)

anet_micro_runtime_cc_library(
    name = "python_ops_resolver",
    srcs = [
        "python_ops_resolver.cc",
    ],
    hdrs = [
        "python_ops_resolver.h",
    ],
    visibility = [
        ":op_resolver_friends",
        "//anet_runtime/micro/integration_tests:__subpackages__",
    ],
    deps = [
        "//anet_runtime/micro:micro_compatibility",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro/kernels:micro_ops",
    ],
)

pybind_extension(
    name = "_runtime",
    # target = _runtime.so because pybind_extension() appends suffix
    srcs = [
        "_runtime.cc",
        "compression_utils.h",
        "interpreter_wrapper.cc",
        "interpreter_wrapper.h",
        "numpy_utils.cc",
        "numpy_utils.h",
        "pybind11_lib.h",
        "python_utils.cc",
        "python_utils.h",
        "shared_library.h",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":python_ops_resolver",
        "//anet_runtime/micro:micro_allocator",
        "//anet_runtime/micro:micro_common",
        "//anet_runtime/micro:micro_context",
        "//anet_runtime/micro:micro_framework",
        "//anet_runtime/micro:micro_utils",
        "//anet_runtime/micro:op_resolvers",
        "//anet_runtime/micro:recording_allocators",
        "//anet_runtime/micro/schema:schema_fbs",
        "//third_party/py/numpy:headers",
    ],
)

anet_micro_runtime_py_library(
    name = "runtime",
    srcs = [
        "runtime.py",
    ],
    data = [
        ":_runtime.so",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    visibility = ["//visibility:public"],
    deps = [
        "//anet_runtime/micro/python:schema_py",
        "//third_party/py/numpy",
    ],
)

anet_micro_runtime_py_test(
    name = "runtime_test",
    srcs = ["runtime_test.py"],
    tags = [
        "noasan",
        "nomsan",  # Python doesn't like these symbols in _runtime.so
        "noubsan",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":runtime",
        "//anet_runtime/micro/examples/recipes:add_four_numbers",
        "//anet_runtime/micro/testing:generate_test_models_lib",
        "//third_party/py/numpy",
        "//third_party/anet_runtime/python:lite",
    ],
)

anet_micro_runtime_py_test(
    name = "test_compression_unsupported",
    srcs = ["test_compression_unsupported.py"],
    data = [
        "sine_float.tflite",
    ],
    tags = [
        "noasan",
        "nomsan",  # Python doesn't like these symbols in _runtime.so
        "noubsan",
    ],
    # Only compatible when compression is NOT enabled
    target_compatible_with = select({
        "//:with_compression_enabled": ["@platforms//:incompatible"],
        "@platforms//os:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":runtime",
        "//anet_runtime/micro/tools:model_editor",
    ],
)

anet_micro_runtime_py_library(
    name = "postinstall_check",
    srcs = [
        "postinstall_check.py",
    ],
    data = [
        "sine_float.tflite",
    ],
)

# Generate a version attribute, imported as anet_runtime_micro.__version__, using
# stamp (a.k.a. workspace status) variables.
expand_stamp_vars(
    name = "version",
    out = "_version.py",
    template = "_version.py.in",
)

# Collect the `deps` and their transitive dependences together into a set of
# files to package. The files retain their full path relative to the workspace
# root, which determines the subpackage path at which they're located within
# the Python distribution package.
py_package(
    name = "files_to_package",

    # Only Python subpackage paths matching the following prefixes are included
    # in the files to package. This avoids packaging, e.g., numpy, which is a
    # transitive dependency of the anet_micro_runtime runtime target.  This list may require
    # modification when adding, directly or indirectly, `deps` from other paths
    # in the anet_micro_runtime tree.
    packages = [
        "python.anet_runtime_micro",
        "anet_framework.lite.micro.compression",
        "anet_framework.lite.micro.python",
        "anet_framework.lite.micro.tools",
    ],
    deps = [
        ":postinstall_check",
        ":runtime",
        ":version",
        "//anet_runtime/micro/compression",
        "//anet_runtime/micro/tools:model_editor",
        "//anet_runtime/micro/tools:anet_runtime_flatbuffer_align",
    ],
)

# Relocate `deps` underneath the given Python package namespace, otherwise
# maintaining their full paths relative to the workspace root.
#
# For example:
#   ${workspace_root}/example/hello.py
# becomes:
#   namespace.example.hello
#
# Place `init` at the root of the namespace, regardless of `init`'s path in the
# source tree.
py_namespace(
    name = "namespace",
    init = "__init__.py",
    namespace = "anet_runtime_micro",
    tags = ["manual"],
    deps = [
        ":files_to_package",
    ],
)

expand_stamp_vars(
    name = "description_file",
    out = "README.pypi.md",
    template = "README.pypi.md.in",
)

# Building the :whl or its descendants requires the following build setting to
# supply the Python compatibility tags for the wheel metadata.
string_flag(
    name = "compatibility_tag",
    build_setting_default = "local",
    values = [
        "cp310_cp310_manylinux_2_28_x86_64",
        "cp311_cp311_manylinux_2_28_x86_64",
        "cp312_cp312_manylinux_2_28_x86_64",
        "cp313_cp313_manylinux_2_28_x86_64",
        "cp314_cp314_manylinux_2_28_x86_64",
        "local",
    ],
)

config_setting(
    name = "cp310_cp310_manylinux_2_28_x86_64",
    flag_values = {
        ":compatibility_tag": "cp310_cp310_manylinux_2_28_x86_64",
    },
)

config_setting(
    name = "cp311_cp311_manylinux_2_28_x86_64",
    flag_values = {
        ":compatibility_tag": "cp311_cp311_manylinux_2_28_x86_64",
    },
)

config_setting(
    name = "cp312_cp312_manylinux_2_28_x86_64",
    flag_values = {
        ":compatibility_tag": "cp312_cp312_manylinux_2_28_x86_64",
    },
)

config_setting(
    name = "cp313_cp313_manylinux_2_28_x86_64",
    flag_values = {
        ":compatibility_tag": "cp313_cp313_manylinux_2_28_x86_64",
    },
)

config_setting(
    name = "cp314_cp314_manylinux_2_28_x86_64",
    flag_values = {
        ":compatibility_tag": "cp314_cp314_manylinux_2_28_x86_64",
    },
)

config_setting(
    name = "local",
    flag_values = {
        ":compatibility_tag": "local",
    },
)

py_wheel(
    name = "whl",
    # This macro yields additional targets:
    #
    # - whl.dist: build a properly named file under whl_dist/
    #
    abi = select({
        ":cp310_cp310_manylinux_2_28_x86_64": "cp310",
        ":cp311_cp311_manylinux_2_28_x86_64": "cp311",
        ":cp312_cp312_manylinux_2_28_x86_64": "cp312",
        ":cp313_cp313_manylinux_2_28_x86_64": "cp313",
        ":cp314_cp314_manylinux_2_28_x86_64": "cp314",
        ":local": "none",
    }),
    description_file = ":description_file",
    distribution = "anet_runtime_micro",
    platform = select({
        ":cp310_cp310_manylinux_2_28_x86_64": "manylinux_2_28_x86_64",
        ":cp311_cp311_manylinux_2_28_x86_64": "manylinux_2_28_x86_64",
        ":cp312_cp312_manylinux_2_28_x86_64": "manylinux_2_28_x86_64",
        ":cp313_cp313_manylinux_2_28_x86_64": "manylinux_2_28_x86_64",
        ":cp314_cp314_manylinux_2_28_x86_64": "manylinux_2_28_x86_64",
        ":local": "any",
    }),
    python_tag = select({
        ":cp310_cp310_manylinux_2_28_x86_64": "cp310",
        ":cp311_cp311_manylinux_2_28_x86_64": "cp311",
        ":cp312_cp312_manylinux_2_28_x86_64": "cp312",
        ":cp313_cp313_manylinux_2_28_x86_64": "cp313",
        ":cp314_cp314_manylinux_2_28_x86_64": "cp314",
        ":local": "py3",
    }),
    requires = [
        "flatbuffers",
        "numpy",
        "pyyaml",
    ],
    stamp = 1,  # 1 == always stamp
    strip_path_prefixes = [package_name()],
    summary = "Antinet micro runtime",
    version = "{BUILD_EMBED_LABEL}.dev{STABLE_GIT_COMMIT_TIME}",
    deps = [
        ":namespace",
    ],
)

anet_micro_runtime_whl_test(
    name = "whl_test",
    size = "large",
    srcs = [
        "whl_test.sh",
    ],
    tags = [
        "noasan",
        "nomsan",
        "notap",  # See http://b/294278650#comment4 for more details.
        "noubsan",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
)
