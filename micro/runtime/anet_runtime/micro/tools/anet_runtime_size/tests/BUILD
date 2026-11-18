load("//python:py_rules.bzl", "anet_micro_runtime_py_test")
load("//anet_runtime/micro:build_def.bzl", "INCOMPATIBLE_WITH_WINDOWS")

package(default_applicable_licenses = ["//:license"])

licenses(["notice"])

filegroup(
    name = "test_resources",
    srcs = [
        "gold_simple_add_model_html.txt",
        "gold_simple_add_model_json.txt",
        "simple_add_model.tflite",
    ],
)

anet_micro_runtime_py_test(
    name = "flatbuffer_size_test",
    srcs = ["flatbuffer_size_test.py"],
    data = [
        ":test_resources",
    ],
    main = "flatbuffer_size_test.py",
    tags = [
        "noasan",
        "nomsan",  # Python doesn't like these symbols from flatbuffer_size_wrapper_pybind.so
        "noubsan",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        "//anet_runtime/micro/tools/anet_runtime_size/src:flatbuffer_size",
    ],
)
