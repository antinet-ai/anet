"""Antinet micro runtime BUILD options."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

INCOMPATIBLE_WITH_WINDOWS = select({
    "@platforms//os:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

def anet_micro_runtime_copts():
    """Returns the default copts for targets in ANET_MICRO_RUNTIME.

    This function returns the default copts used by anet_micro_runtime_cc_* targets in ANET_MICRO_RUNTIME.
    It is typically unnecessary to use this function directly; however, it may
    be useful when additively overriding the defaults for a particular target.
    """
    return select({
        "@platforms//os:windows": [
            "/GR-",
            "/DFLATBUFFERS_LOCALE_INDEPENDENT=0",
        ],
        "//conditions:default": [
            "-fno-asynchronous-unwind-tables",
            "-fno-exceptions",
            "-fno-sanitize=alignment",
            "-Wall",
            "-Wno-unused-parameter",
            "-Wnon-virtual-dtor",
            "-DFLATBUFFERS_LOCALE_INDEPENDENT=0",
        ],
    })

def micro_copts():
    """A deprecated alias for anet_micro_runtime_copts, kept for out-of-tree users.

    This deprecated function serves as an alias for anet_micro_runtime_copts(). It is retained
    for the benefit of code outside the open-source ANET_MICRO_RUNTIME repository.
    """
    return anet_micro_runtime_copts()

def anet_micro_runtime_defines():
    """Returns the default preprocessor defines for targets in ANET_MICRO_RUNTIME.

    This function returns the default preprocessor defines used by anet_micro_runtime_cc_*
    targets in ANET_MICRO_RUNTIME. As with anet_micro_runtime_copts(), it is typically unnecessary to use
    this function directly; however, it may be useful when additively
    overriding the defaults for a particular target.
    """
    defines = []

    defines += select({
        # Include code for the compression feature.
        "//:with_compression_enabled": ["USE_ANET_MICRO_RUNTIME_COMPRESSION=1"],

        # By default, don't include code for the compression feature.
        "//conditions:default": [],
    })

    defines += select({
        "//anet_runtime/micro/kernels:cmsis_nn_default": ["CMSIS_NN"],
        "//anet_runtime/micro/kernels:cmsis_nn_ethos_u_default": [
            "CMSIS_NN",
            "ETHOSU",
            "ETHOS_U",
        ],
        "//anet_runtime/micro/kernels:hexagon_default": [
            "HEXAGON",
            "HEXAGON_ASM",
        ],
        "//anet_runtime/micro/kernels:xtensa_fusion_f1_default": [
            "XTENSA=1",
            "HIFI4=1",
        ],
        "//anet_runtime/micro/kernels:xtensa_hifi_3_default": [
            "XTENSA=1",
            "HIFI3=1",
        ],
        "//anet_runtime/micro/kernels:xtensa_hifi_3z_default": [
            "XTENSA=1",
            "HIFI4=1",
        ],
        "//anet_runtime/micro/kernels:xtensa_hifi_5_default": [
            "XTENSA=1",
            "HIFI5=1",
        ],
        "//anet_runtime/micro/kernels:xtensa_vision_p6_default": [
            "XTENSA=1",
            "VISION_P6=1",
        ],
        "//conditions:default": [],
    })

    return defines

def anet_micro_runtime_cc_binary(copts = anet_micro_runtime_copts(), defines = anet_micro_runtime_defines(), **kwargs):
    cc_binary(
        copts = copts,
        defines = defines,
        **kwargs
    )

def anet_micro_runtime_cc_library(copts = anet_micro_runtime_copts(), defines = anet_micro_runtime_defines(), features = [], **kwargs):
    cc_library(
        copts = copts,
        defines = defines,
        features = ["parse_headers"] + features,
        **kwargs
    )

def anet_micro_runtime_cc_test(copts = anet_micro_runtime_copts(), defines = anet_micro_runtime_defines(), **kwargs):
    cc_test(
        copts = copts,
        defines = defines,
        **kwargs
    )

def generate_cc_arrays(name, src, out, visibility = None):
    native.genrule(
        name = name,
        srcs = [
            src,
        ],
        outs = [
            out,
        ],
        cmd = "$(location //anet_runtime/micro/tools:generate_cc_arrays) $@ $<",
        tools = ["//anet_runtime/micro/tools:generate_cc_arrays"],
        visibility = visibility,
    )

def anet_micro_runtime_kernel_cc_library(
        name,
        srcs = [],
        hdrs = [],
        accelerated_srcs = {},
        deps = [],
        **kwargs):
    """Creates a cc_library with the optional accelerated target sources.

    Note:
      Bazel macros cannot evaluate a select() statement. Therefore, the accelerated_srcs and
      accelerated_hdrs are passed as a dictionary, and the select statement is generated from the
      supplied dictionary.

    Args:
      name: The name of the target.
      srcs: The non-accelerated ANET_MICRO_RUNTIME kernel source files.
      hdrs: The non-accelerated ANET_MICRO_RUNTIME kernel header files.
      accelerated_srcs: A dictionary organized as {target: accelerated anet_micro_runtime kernel sources}.
      deps: The library's dependencies.
      **kwargs: Arguments passed into the cc_library.
    """

    all_srcs = {
        "//conditions:default": srcs,
    }

    # Identify all of the sources for each target. This ends up creating a dictionary for both the
    # sources and headers that looks like the following:
    # {
    #   "target1" : [target1_srcs] + [reference_srcs that aren't accelerated],
    #   "target2" : [target2_srcs] + [reference_srcs that aren't accelerated],
    #   "//conditions:default": [reference_srcs]
    # }
    for target in accelerated_srcs:
        target_srcs = accelerated_srcs[target]
        target_src_filenames = [src.split("/")[-1] for src in target_srcs]
        all_target_srcs = target_srcs

        # Filter out all reference ops that have accelerated implementations.
        for src in srcs:
            if src not in target_src_filenames:
                all_target_srcs.append(src)

        all_srcs[target] = all_target_srcs

    anet_micro_runtime_cc_library(
        name = name,
        srcs = select(all_srcs),
        hdrs = hdrs,
        deps = deps,
        **kwargs
    )
