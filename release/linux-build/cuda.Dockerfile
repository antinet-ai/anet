# The release build image with CUDA 13.4.3 for the language-model runtime's CUDA backend (specs/0085 CUD-3). It
# extends the image of release/linux-build/Dockerfile (AlmaLinux 9, the platform NVIDIA's RHEL 9
# repositories serve) with the compiler, the runtime and cuBLAS, at pinned versions, from the
# repository for the image's architecture (x86_64, or sbsa for arm64 servers).
#
#   docker build --build-arg RELEASE_IMAGE=<release build image> --build-arg CUDA_REPOSITORY_ARCH=<x86_64|sbsa> \
#     -f release/linux-build/cuda.Dockerfile release/linux-build
ARG RELEASE_IMAGE
FROM ${RELEASE_IMAGE}

ARG CUDA_REPOSITORY_ARCH
# NVIDIA's repository key, fingerprint 610C 7B14 E068 A878 070D A4E9 9CD0 A493 D42D 0685.
ARG CUDA_KEY_SHA256=27e46a2d43e125859fb8a62c3b75bf798aeb95fa6f7d9bf790c1167ed9a0b39c
RUN repository="https://developer.download.nvidia.com/compute/cuda/repos/rhel9/${CUDA_REPOSITORY_ARCH:?x86_64 or sbsa}" \
    && curl -sSfL -o /tmp/cuda-key.pub "$repository/D42D0685.pub" \
    && echo "$CUDA_KEY_SHA256  /tmp/cuda-key.pub" | sha256sum -c - \
    && rpm --import /tmp/cuda-key.pub \
    && rm /tmp/cuda-key.pub \
    && printf '[cuda]\nname=cuda\nbaseurl=%s\nenabled=1\ngpgcheck=1\n' "$repository" >/etc/yum.repos.d/cuda.repo \
    && dnf install -y --setopt=install_weak_deps=False \
        cuda-nvcc-13-4-13.4.92 \
        cuda-cudart-devel-13-4-13.4.92 \
        cuda-culibos-devel-13-4-13.4.92 \
        cuda-driver-devel-13-4-13.4.92 \
        libcublas-devel-13-4-13.8.0.4 \
    && dnf clean all

ENV CUDA_PATH=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
