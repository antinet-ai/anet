load(":env.bzl", "anet_micro_runtime_declare_test_platforms")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

exports_files([
    "env.bzl",
    "gcc_toolchain_config.bzl",
    "platform_launcher.sh.tpl",
    "platform_suites.bzl",
    "qemu_exit_code_test.sh",
    "qemu_exit_test_guest.cc",
    "run_qemu.sh",
])

anet_micro_runtime_declare_test_platforms(name = "test_platform")
