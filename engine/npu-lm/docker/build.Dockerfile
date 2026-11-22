# Build image for the AMD NPU language-model runtime (specs/0084 NLI-3). Ubuntu 26.04 is the first
# Ubuntu release with XRT in its archive. The base is pinned by the digest of its amd64 manifest,
# passed in by engine/npu-lm/scripts/build-npu-lm, since the NPU sits only in x86-64 processors.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        g++=4:15.2.0-5ubuntu1 \
        make=4.4.1-3 \
        cmake=4.2.3-2ubuntu2 \
        ninja-build=1.13.2-1 \
        pkg-config=2.5.1-4 \
        libxrt-dev=1:2.21.75+dfsg-4 \
        libboost-program-options-dev=1.90.0.1ubuntu3 \
        libboost-filesystem-dev=1.90.0.1ubuntu3 \
        uuid-dev=2.41.3-3ubuntu2.2 \
        libdrm-dev=2.4.131-1 \
        cargo=1.93.1ubuntu1 \
        rustc=1.93.1ubuntu1 \
    && rm -rf /var/lib/apt/lists/*
