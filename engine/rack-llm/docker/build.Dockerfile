# The image that builds the rack language-model runtime (specs/0110 RLR-8). It extends the CUDA
# 13.4.3 release build image of specs/0085 (release/linux-build/cuda.Dockerfile, AlmaLinux 9 with
# GCC 14) with the further CUDA 13.4.3 development packages the runtime's kernels compile against,
# at the component versions of NVIDIA's 13.4.3 manifest, and with uv, checked by SHA-256. Python
# 3.12 is the manylinux base image's own CPython, fixed by that image's digest.
#
#   docker build --build-arg CUDA_IMAGE=<CUDA release build image> --build-arg UV_ARCH=<x86_64|aarch64> \
#     -f engine/rack-llm/docker/build.Dockerfile engine/rack-llm/docker
ARG CUDA_IMAGE
FROM ${CUDA_IMAGE}

RUN dnf install -y --setopt=install_weak_deps=False \
        cuda-nvrtc-devel-13-4-13.4.92 \
        cuda-nvtx-13-4-13.4.92 \
        cuda-profiler-api-13-4-13.4.92 \
        cuda-nvml-devel-13-4-13.4.92 \
        libnvjitlink-devel-13-4-13.4.92 \
        libcusparse-devel-13-4-12.8.6.72 \
        libcusolver-devel-13-4-12.3.5.3 \
        libcurand-devel-13-4-10.4.4.72 \
        libcufft-devel-13-4-12.4.0.43 \
    && dnf clean all

ARG UV_ARCH
ARG UV_VERSION=0.11.6
ARG UV_SHA256_X86_64=0c6bab77a67a445dc849ed5e8ee8d3cb333b6e2eba863643ce1e228075f27943
ARG UV_SHA256_AARCH64=d5be4bf7015ea000378cb3c3aba53ba81a8673458ace9c7fa25a0be005b74802
RUN case "${UV_ARCH:?x86_64 or aarch64}" in \
        x86_64) uv_sha256="$UV_SHA256_X86_64" ;; \
        aarch64) uv_sha256="$UV_SHA256_AARCH64" ;; \
        *) echo "unknown UV_ARCH $UV_ARCH" >&2; exit 2 ;; \
    esac && \
    url="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-${UV_ARCH}-unknown-linux-gnu.tar.gz" && \
    curl -sSfL -o /tmp/uv.tar.gz "$url" \
    && echo "$uv_sha256  /tmp/uv.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 \
    && rm /tmp/uv.tar.gz

ENV UV_PYTHON=/opt/python/cp312-cp312/bin/python3.12 UV_PYTHON_DOWNLOADS=never UV_NO_CONFIG=1
