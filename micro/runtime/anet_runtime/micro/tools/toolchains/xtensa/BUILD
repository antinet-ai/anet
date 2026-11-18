load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//anet_runtime/micro/tools/toolchains:env.bzl",
    "XTENSA_CONSTRAINTS",
    "anet_micro_runtime_sh_runner",
    "anet_micro_runtime_xtensa_runner_data",
    "anet_micro_runtime_xtensa_toolchains",
)
load(
    "//anet_runtime/micro/tools/toolchains:platform_suites.bzl",
    "anet_micro_runtime_platform_target",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

CORES = {
    "fusion_f1": {
        "arch_def": "-DHIFI3",
        "core": "P29A_FusionF1",
    },
    "hifi3z": {
        "arch_def": "-DHIFI3",
        "core": "P29A_HiFi3z",
    },
    "hifi5": {
        "arch_def": "-DHIFI5",
        "core": "PRD_H5_RDO_07_01_2022",
    },
    "vision_p6": {
        "arch_def": "-DVISION_P6",
        "core": "P29A_VP6",
    },
}

anet_micro_runtime_xtensa_toolchains(cores = CORES)

[
    anet_micro_runtime_sh_runner(
        name = "run_%s" % name,
        srcs = ["run_xtensa.sh"],
        data = anet_micro_runtime_xtensa_runner_data(core = name),
    )
    for name in CORES.keys()
]

cc_test(
    name = "smoke_test",
    srcs = ["test_smoke.cc"],
    tags = [
        "manual",
        "notap",
    ],
    target_compatible_with = XTENSA_CONSTRAINTS,
)

[
    anet_micro_runtime_platform_target(
        name = "smoke_test_xtensa_%s" % name,
        profile = "xtensa_%s" % name,
        target = ":smoke_test",
    )
    for name in CORES.keys()
]
