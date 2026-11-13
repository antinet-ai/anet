# syntax=docker/dockerfile:1.7
FROM --platform=linux/amd64 ubuntu:22.04@sha256:74b12b11ffa550fba1929ad4d8d16533c34f6612728469671afba1b03b66881c

ARG NODE_VERSION=20.11.0
ARG NODE_SHA256=822780369d0ea309e7d218e41debbd1a03f8cdf354ebf8a4420e89f39cc2e612
ARG RUSTUP_VERSION=1.29.0
ARG RUSTUP_SHA256=4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10
ARG RUST_TOOLCHAIN=1.96.0

ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C.UTF-8 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    RUST_CROSS_TARGET=aarch64-unknown-linux-gnu \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
    PATH=/usr/local/cargo/bin:/usr/local/node/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        autoconf \
        automake \
        binutils-aarch64-linux-gnu \
        build-essential \
        ca-certificates \
        cmake \
        file \
        g++-aarch64-linux-gnu \
        gcc-aarch64-linux-gnu \
        git \
        make \
        patch \
        perl \
        python3 \
        xz-utils \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:${NODE_SHA256} \
    https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz \
    /tmp/node.tar.xz
RUN mkdir -p /usr/local/node \
    && tar -xJf /tmp/node.tar.xz -C /usr/local/node --strip-components=1 \
    && rm /tmp/node.tar.xz

ADD --checksum=sha256:${RUSTUP_SHA256} --chmod=0755 \
    https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init \
    /tmp/rustup-init
RUN /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain ${RUST_TOOLCHAIN} \
        --target aarch64-unknown-linux-gnu \
    && rm /tmp/rustup-init \
    && chmod -R a+rX /usr/local/rustup /usr/local/cargo

WORKDIR /workspace
