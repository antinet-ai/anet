# Build image for the accelerator sub-engines (specs/0082 HLO-4). The base is one Ubuntu 24.04
# release pinned by the digest of its manifest for each platform, passed in by
# accelerators/scripts/build-npu-card: the legacy Docker builder ignores --platform when the base is
# named by its multi-platform index and builds the host's architecture instead.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*
