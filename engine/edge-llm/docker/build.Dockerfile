# Build image for the Thor language-model runtime (specs/0109 TEL-4): Ubuntu 24.04 for arm64, the
# distribution under Jetson Thor's JetPack 7.2, with CUDA 13.2 (JetPack 7.2.2 ships CUDA 13.2.2) and
# TensorRT 11.4 from NVIDIA's Ubuntu 24.04 SBSA repository, which Thor shares with Arm servers.
# NVIDIA's RHEL 9 SBSA repository carries CUDA but no TensorRT (listing read 2026-11-25), so this
# image is Ubuntu rather than the release build image of release/linux-build.
#
# The base is pinned by the digest of its arm64 manifest, passed in by
# engine/edge-llm/scripts/build-edge-llm. Every package is pinned by version; NVIDIA's packages
# come only through its repository key, pinned by SHA-256 below, which apt then uses to check the
# repository's signed index and every package's digest in it. The kernel builder's Python packages
# are pinned by version and SHA-256 in kernel-builder-requirements.txt and installed with
# --require-hashes.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# NVIDIA's repository key 3bf863cc.pub, fingerprint EB69 3B30 35CD 5710 E231 E123 A4B4 6996 3BF8 63CC.
ARG NVIDIA_KEY_SHA256=7eb71103e32e813ea3e1c06bdb01b143f36feb8d83ecac2b0c11c9273f9e6822
ARG NVIDIA_REPOSITORY=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates=20260816ubuntu0.24.04.2 \
        curl=8.5.0-2ubuntu10.16 \
    && curl -sSfL -o /usr/share/keyrings/nvidia-cuda.asc "$NVIDIA_REPOSITORY/3bf863cc.pub" \
    && echo "$NVIDIA_KEY_SHA256  /usr/share/keyrings/nvidia-cuda.asc" | sha256sum -c - \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-cuda.asc] $NVIDIA_REPOSITORY/ /" \
        >/etc/apt/sources.list.d/nvidia-cuda.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils=2.42-4ubuntu2.10 \
        cmake=3.28.3-1build7 \
        g++=4:13.2.0-7ubuntu1 \
        make=4.3-4.1build2 \
        python3=3.12.3-0ubuntu2.1 \
        python3-venv=3.12.3-0ubuntu2.1 \
        cuda-nvcc-13-2=13.2.86-1 \
        cuda-crt-13-2=13.2.86-1 \
        cuda-cccl-13-2=13.2.86-1 \
        cuda-cudart-13-2=13.2.86-1 \
        cuda-cudart-dev-13-2=13.2.86-1 \
        cuda-culibos-dev-13-2=13.2.86-1 \
        cuda-driver-dev-13-2=13.2.86-1 \
        cuda-nvrtc-13-2=13.2.86-1 \
        cuda-nvrtc-dev-13-2=13.2.86-1 \
        libnvvm-13-2=13.2.86-1 \
        libnvptxcompiler-13-2=13.2.86-1 \
        libnvinfer11=11.4.0.106-1+cuda13.4 \
        libnvinfer-dev=11.4.0.106-1+cuda13.4 \
        libnvinfer-headers-dev=11.4.0.106-1+cuda13.4 \
        libnvinfer-safe-headers-dev=11.4.0.106-1+cuda13.4 \
        libnvonnxparsers11=11.4.0.106-1+cuda13.4 \
        libnvonnxparsers-dev=11.4.0.106-1+cuda13.4 \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_PATH=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH

# The CuTe DSL kernel builder. Its [cu13] extra also installs the CUDA 12 runtime libraries, which
# the builder refuses beside the CUDA 13 ones, so they are removed after the install.
COPY kernel-builder-requirements.txt /opt/kernel-builder-requirements.txt
RUN python3 -m venv /opt/kernel-builder \
    && /opt/kernel-builder/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: \
        -r /opt/kernel-builder-requirements.txt \
    && /opt/kernel-builder/bin/pip uninstall -y nvidia-cutlass-dsl-libs-cu12
