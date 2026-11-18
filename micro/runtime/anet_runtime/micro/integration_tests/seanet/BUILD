load(
    "//anet_runtime/micro/tools/toolchains:platform_suites.bzl",
    "anet_micro_runtime_platform_test_suite",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

anet_micro_runtime_platform_test_suite(
    name = "seanet",
    profiles = [
        "cortex_m4",
        "cortex_m55",
        "xtensa_hifi3z",
        "xtensa_hifi5",
    ],
    targets = [
        "//anet_runtime/micro/integration_tests/seanet/add:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/conv:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/leaky_relu:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/pad:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/quantize:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/strided_slice:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/sub:integration_test",
        "//anet_runtime/micro/integration_tests/seanet/transpose_conv:integration_test",
    ],
    visibility = ["//visibility:public"],
)
