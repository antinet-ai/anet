load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//anet_runtime/micro/tools/toolchains:env.bzl",
    "HEXAGON_CONSTRAINTS",
    "HEXAGON_RUNNER_DATA",
    "anet_micro_runtime_hexagon_toolchains",
    "anet_micro_runtime_sh_runner",
)
load(
    "//anet_runtime/micro/tools/toolchains:platform_suites.bzl",
    "anet_micro_runtime_platform_target",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

anet_micro_runtime_hexagon_toolchains()

anet_micro_runtime_sh_runner(
    name = "run_hexagon",
    srcs = ["run_hexagon.sh"],
    data = HEXAGON_RUNNER_DATA,
)

cc_test(
    name = "smoke_test",
    srcs = ["test_smoke.cc"],
    tags = [
        "manual",
        "notap",
    ],
    target_compatible_with = HEXAGON_CONSTRAINTS,
)

anet_micro_runtime_platform_target(
    name = "smoke_test_hexagon",
    profile = "hexagon",
    target = ":smoke_test",
)
