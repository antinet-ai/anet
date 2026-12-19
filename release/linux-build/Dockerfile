# The image that builds Linux releases (specs/0079 PUB-13). AlmaLinux 9 with
# glibc 2.34, so a release runs on RHEL 9 and later, Debian 12 and later and
# Ubuntu 22.04 and later. glibc 2.28 (RHEL 8) is out of reach: the
# language-model runtime calls posix_spawn_file_actions_addchdir_np, which glibc has from
# 2.29 only. GCC 14 from the base image's toolset; clang, the Vulkan headers
# and loader, glslc and SPIRV-Headers from the distribution.
#
#   docker build --build-arg BASE=<manylinux_2_34 image for the architecture> -t anet-release-build release/linux-build
ARG BASE
FROM ${BASE}

RUN dnf install -y --setopt=install_weak_deps=False \
        clang-devel llvm-devel vulkan-headers vulkan-loader-devel glslc spirv-headers-devel git \
    && dnf clean all

ARG RUST_TOOLCHAIN=1.98.0
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN" \
    && chmod -R a+w "$RUSTUP_HOME" "$CARGO_HOME"

RUN git config --system --add safe.directory '*'
