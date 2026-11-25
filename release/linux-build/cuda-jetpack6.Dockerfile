# The arm64 release build image with CUDA 12.6.3 for Jetson Orin on JetPack 6 (specs/0102 JET-2).
# NVIDIA ships the Jetson toolkit as Ubuntu packages and as redistributable archives; the archives
# (platform `linux-aarch64` in redist/redistrib_12.6.3.json, apart from `linux-sbsa`) unpack into
# this image, so the build keeps the release's glibc 2.34 floor. NVIDIA signs neither the archives
# nor the manifest, so each archive is pinned by the SHA-256 the manifest gives.
#
#   docker build --build-arg RELEASE_IMAGE=<arm64 release build image> \
#     -f release/linux-build/cuda-jetpack6.Dockerfile release/linux-build
ARG RELEASE_IMAGE
FROM ${RELEASE_IMAGE}

# CUDA 12.6's compiler accepts GCC 13 at most as its host compiler.
RUN dnf install -y --setopt=install_weak_deps=False gcc-toolset-13-gcc-c++ xz \
    && dnf clean all

ARG CUDA_REDIST=https://developer.download.nvidia.com/compute/cuda/redist
# Each entry is an archive path under the redistributable folder and its SHA-256 from the manifest.
# The list is written inline because the image builder in use does not take heredocs.
RUN set -eu; \
    mkdir -p /tmp/cuda-archives /usr/local/cuda-12.6; \
    cd /tmp/cuda-archives; \
    for entry in \
        "cuda_nvcc/linux-aarch64/cuda_nvcc-linux-aarch64-12.6.85-archive.tar.xz ef9dfb2c7327e196f8601ed216908de56911578f26e6ab9ac13c3e7dfff784f9" \
        "cuda_cudart/linux-aarch64/cuda_cudart-linux-aarch64-12.6.77-archive.tar.xz d5b8f6f5a2ab34066c267daf5f73f25d2f24ea25d8fa3dce427c196ff07504e7" \
        "cuda_cccl/linux-aarch64/cuda_cccl-linux-aarch64-12.6.77-archive.tar.xz ab8bd5c346ca69c96ac9afb9d317e8cbc0ec8fc32629ca17b38c14b3dede2fb7" \
        "cuda_profiler_api/linux-aarch64/cuda_profiler_api-linux-aarch64-12.6.77-archive.tar.xz f09f8b865fa07093400faaf1ca24133cf9014d5eebe9596d667687a9e16400f9" \
        "libcublas/linux-aarch64/libcublas-linux-aarch64-12.6.4.1-archive.tar.xz 3324e0a995794704874c71397964c4739667c279d3e3cb183e482476df9b57ed"; \
    do \
        path="${entry% *}"; digest="${entry#* }"; \
        curl -sSfL -o archive.tar.xz "$CUDA_REDIST/$path"; \
        echo "$digest  archive.tar.xz" | sha256sum -c -; \
        tar -xJf archive.tar.xz --strip-components=1 -C /usr/local/cuda-12.6; \
        rm archive.tar.xz; \
    done; \
    test -x /usr/local/cuda-12.6/bin/nvcc; \
    test -f /usr/local/cuda-12.6/lib/libcublas_static.a
# The engine's llama.cpp binding searches $CUDA_PATH/lib64; the archives put their libraries in lib.
RUN ln -s lib /usr/local/cuda-12.6/lib64 && rm -rf /tmp/cuda-archives

ENV CUDA_PATH=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH \
    CUDAHOSTCXX=/opt/rh/gcc-toolset-13/root/usr/bin/g++
