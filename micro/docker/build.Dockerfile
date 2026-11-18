# The micro tier's build image (specs/0068, MIC-14): the Arm cross compiler with newlib, QEMU for
# the Cortex-M55 board image, clang with libFuzzer and the sanitizers for the fuzz target (llvm-18
# for its symbolizer), and Pillow and NumPy, which the runtime's examples need when its suite builds.
# The base is pinned by digest and every package comes from Ubuntu's archive as it was at
# SNAPSHOT, so the same image is built every time. Ubuntu's snapshot service covers x86-64 but
# not the arm64 ports archive, so the image is x86-64 (the release build machine's platform) and
# runs under emulation on an arm64 machine.
FROM --platform=linux/amd64 ubuntu:24.04@sha256:77eb101c607d6e3d4f5ad0c8a02c2136c689b98aba1f359e6502ba517e5c57ec

ARG SNAPSHOT=20261115T000000Z

# The snapshot service answers only over HTTPS and the base image has no certificate store, so
# ca-certificates comes first from the base image's own archive. After that the archive is read
# only through the dated snapshot; apt checks every index against Ubuntu's archive key either way.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates \
 && rm /etc/apt/sources.list.d/ubuntu.sources \
 && for suite in noble noble-updates noble-security; do \
      echo "deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/${SNAPSHOT} ${suite} main universe"; \
    done > /etc/apt/sources.list \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      binutils-arm-none-eabi \
      clang-18 \
      cmake \
      gcc-arm-none-eabi \
      git \
      libclang-rt-18-dev \
      libnewlib-arm-none-eabi \
      libstdc++-arm-none-eabi-newlib \
      llvm-18 \
      ninja-build \
      python3 \
      python3-numpy \
      python3-pil \
      qemu-system-arm \
 && rm -rf /var/lib/apt/lists/*

ENV CC=clang-18 CXX=clang++-18
WORKDIR /antinet
