# Build and simulator image for the micro tier's NPU targets (specs/0074, ETU-6). It is built for
# the host's architecture, so an arm64 build machine runs Arm's arm64 simulators natively. The base
# is one Ubuntu 24.04 release pinned by each platform's manifest digest (passed by
# micro/scripts/run-npu-suite), and the toolchain and simulators are copied from the downloads that
# script checked, then checked again here by SHA-256. Installing a simulator accepts Arm's end-user
# licence, which Ibrahim Rayamah approved on 2026-11-22.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG TOOLCHAIN_ARCHIVE
ARG TOOLCHAIN_SHA256
ARG CORSTONE300_ARCHIVE
ARG CORSTONE300_SHA256
ARG CORSTONE320_ARCHIVE
ARG CORSTONE320_SHA256

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake \
        ninja-build \
        python3 \
        xz-utils \
        libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY ${TOOLCHAIN_ARCHIVE} ${CORSTONE300_ARCHIVE} ${CORSTONE320_ARCHIVE} /downloads/
RUN cd /downloads \
    && echo "${TOOLCHAIN_SHA256}  ${TOOLCHAIN_ARCHIVE}" | sha256sum -c - \
    && echo "${CORSTONE300_SHA256}  ${CORSTONE300_ARCHIVE}" | sha256sum -c - \
    && echo "${CORSTONE320_SHA256}  ${CORSTONE320_ARCHIVE}" | sha256sum -c - \
    && mkdir -p /opt/arm-toolchain /tmp/fvp300 /tmp/fvp320 \
    && tar -xJf "${TOOLCHAIN_ARCHIVE}" -C /opt/arm-toolchain --strip-components=1 \
    && tar -xzf "${CORSTONE300_ARCHIVE}" -C /tmp/fvp300 \
    && tar -xzf "${CORSTONE320_ARCHIVE}" -C /tmp/fvp320 \
    && /tmp/fvp300/FVP_Corstone_SSE-300.sh --i-agree-to-the-contained-eula --no-interactive --force -q -d /opt/corstone-300 \
    && /tmp/fvp320/FVP_Corstone_SSE-320_*.sh --i-agree-to-the-contained-eula --no-interactive --force -q -d /opt/corstone-320 \
    && rm -rf /downloads /tmp/fvp300 /tmp/fvp320

ENV PATH=/opt/arm-toolchain/bin:${PATH}
