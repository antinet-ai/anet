# Build image of the Intel language-model worker (specs/0100 ILM-8): Debian 12 with Rust 1.99.1,
# pinned by the digest of its manifest for each platform, passed in by
# engine/lm/scripts/build-lm-worker. Debian 12's GCC 12 C++ runtime is what the OpenVINO 2026.4.1
# Linux archives the worker links need (GLIBCXX_3.4.30), which the worker's hosts must have too.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# The runtime needs CMake 3.26 or later; Debian 12 ships 3.25, its backports a later release.
# Ninja, not make: GCC's link-time optimisation trips over make's job server under x86-64
# emulation on an arm64 build machine ("write jobserver: Bad file descriptor", seen 2026-11-24).
RUN echo "deb http://deb.debian.org/debian bookworm-backports main" > /etc/apt/sources.list.d/backports.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends -t bookworm-backports cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
