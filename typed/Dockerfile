# syntax=docker/dockerfile:1

# anet-typed container images. Three targets:
#   cpu (default)  linux/amd64 and linux/arm64   docker build -t anet-typed .
#   cuda           linux/amd64                   docker build --target cuda -t anet-typed:cuda .
#   cuda12         linux/amd64                   docker build --target cuda12 -t anet-typed:cuda12 .
# release.yml builds cuda12 as cuda12-release instead, from the archives it has just packaged.
# All run `anet-typed serve` as the unprivileged user anet-typed (uid 1000), listen on 0.0.0.0:11435 and
# keep models in the volume /home/anet-typed/.anet-typed. The cuda images need the NVIDIA Container
# Toolkit and a host driver with CUDA 13 support (R580 or newer) for cuda, or CUDA 12 support
# (R525 or newer) for cuda12:
#   docker run -d --gpus=all -v anet-typed:/home/anet-typed/.anet-typed -p 11435:11435 ghcr.io/antinet-ai/anet-typed:cuda
# See docs/distribution.md.

ARG RUST_VERSION=1.98
ARG DEBIAN_RELEASE=trixie
ARG UV_VERSION=0.12.15

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- build: compile anet-typed and stage the release file tree -------------------------------------

# The full rust image already has g++ (ORT links libstdc++), unzip, file and binutils, which the
# build and scripts/package.sh need, so the builder installs nothing.
FROM rust:${RUST_VERSION}-${DEBIAN_RELEASE} AS toolchain

FROM toolchain AS build
ARG TARGETARCH
ARG ANET_TYPED_BUILD_VERSION=0.0.0-dev
WORKDIR /src
COPY . .
# One binary serves both images. On amd64 it is built with ORT's CUDA provider bridge, as in the
# release tarball; it runs on the CPU unless the CUDA libraries are present. amd64 also builds
# the GPU runner, lib/anet-typed/anet-typed-cuda-runner, which loads Microsoft's ONNX Runtime from the
# CUDA pack (docs/decisions/0004-cuda-onnxruntime-builds.md).
RUN --mount=type=cache,id=anet-typed-cargo-registry,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=anet-typed-ort-${TARGETARCH},target=/root/.cache/ort.pyke.io,sharing=locked \
    --mount=type=cache,id=anet-typed-target-${TARGETARCH},target=/src/target,sharing=locked \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) features=anet-typed-runner/cuda ;; \
        arm64) features= ;; \
        *) echo "unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    ANET_TYPED_BUILD_VERSION="${ANET_TYPED_BUILD_VERSION}" \
        cargo build --release --locked -p anet-typed ${features:+--features "$features"}; \
    mkdir -p /out; \
    cp target/release/anet-typed /out/; \
    if [ "${TARGETARCH}" = amd64 ]; then \
        ANET_TYPED_BUILD_VERSION="${ANET_TYPED_BUILD_VERSION}" \
            cargo build --release --locked -p anet-typed --features anet-typed-runner/cuda-dynamic \
            --target-dir target/cuda-dynamic; \
        cp target/cuda-dynamic/release/anet-typed /out/anet-typed-cuda-runner; \
        export ANET_TYPED_CUDA_RUNNER=/out/anet-typed-cuda-runner; \
    fi; \
    ANET_TYPED_CARGO_FEATURES="$features" scripts/package.sh --platform "linux-${TARGETARCH}" \
        --stage /stage /out "${ANET_TYPED_BUILD_VERSION}"; \
    mv "/stage/anet-typed-linux-${TARGETARCH}" /stage/base

# Microsoft's ONNX Runtime CUDA build and the NVIDIA CUDA and cuDNN libraries from NVIDIA's
# wheels, exactly as in the -cuda tarball.
FROM build AS build-cuda
ARG ANET_TYPED_BUILD_VERSION=0.0.0-dev
COPY --from=uv /uv /uvx /usr/local/bin/
RUN --mount=type=cache,id=anet-typed-nvidia-wheels,target=/root/.cache/anet-typed-package/wheels,sharing=locked \
    scripts/package.sh --platform linux-amd64 --cuda --no-base --stage /stage /out \
        "${ANET_TYPED_BUILD_VERSION}"

# The same for CUDA 12 (Microsoft's cuda12 build), exactly as in the -cuda12 tarball.
FROM build AS build-cuda12
ARG ANET_TYPED_BUILD_VERSION=0.0.0-dev
COPY --from=uv /uv /uvx /usr/local/bin/
RUN --mount=type=cache,id=anet-typed-nvidia-wheels,target=/root/.cache/anet-typed-package/wheels,sharing=locked \
    scripts/package.sh --platform linux-amd64 --cuda12 --no-base --stage /stage /out \
        "${ANET_TYPED_BUILD_VERSION}"

# --- runtime ---------------------------------------------------------------------------------

# Debian 13: pyke's ONNX Runtime needs glibc 2.38 or newer. bash (for the health check),
# libstdc++ and zlib (for cuDNN) are part of the slim image already; llama.cpp's libraries (GGUF
# models) also need GCC's OpenMP runtime, libgomp1.
FROM debian:${DEBIAN_RELEASE}-slim AS runtime
ARG ANET_TYPED_UID=1000
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid "${ANET_TYPED_UID}" anet-typed \
    && useradd --uid "${ANET_TYPED_UID}" --gid anet-typed --home-dir /home/anet-typed --create-home \
        --shell /usr/sbin/nologin anet-typed \
    && mkdir -p /home/anet-typed/.anet-typed/models \
    && chown -R anet-typed:anet-typed /home/anet-typed/.anet-typed
# CA roots for pulling models over HTTPS, without apt in this stage, and without building anet-typed
# for cuda12-release.
COPY --from=toolchain /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --chmod=0755 packaging/docker-healthcheck.sh /usr/local/bin/anet-typed-healthcheck
ENV HOME=/home/anet-typed \
    ANET_TYPED_HOST=0.0.0.0:11435 \
    ANET_TYPED_MODELS=/home/anet-typed/.anet-typed/models
EXPOSE 11435
VOLUME ["/home/anet-typed/.anet-typed"]
WORKDIR /home/anet-typed
# Numeric, so runtimes such as Kubernetes can tell it is not root.
USER ${ANET_TYPED_UID}:${ANET_TYPED_UID}
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["/usr/local/bin/anet-typed-healthcheck"]
# The MCP Registry lists `anet-typed mcp` from this image (server.json) and checks this label.
LABEL io.modelcontextprotocol.server.name="io.github.antinet-ai/anet-typed"
ENTRYPOINT ["/usr/bin/anet-typed"]
CMD ["serve"]

FROM runtime AS cuda
COPY --from=build-cuda /stage/base/ /usr/
COPY --from=build-cuda /stage/anet-typed-linux-amd64-cuda/ /usr/
# Read by the NVIDIA Container Toolkit, which mounts the host driver (libcuda.so.1) at run time.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM runtime AS cuda12
COPY --from=build-cuda12 /stage/base/ /usr/
COPY --from=build-cuda12 /stage/anet-typed-linux-amd64-cuda12/ /usr/
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# cuda12 from release.yml's linux-amd64 archives, unpacked into the build context `archives` as
# base/ (anet-typed-linux-amd64) and cuda12/ (anet-typed-linux-amd64-cuda12): the same files as cuda12,
# without compiling them a second time.
FROM runtime AS cuda12-release
COPY --from=archives base/ /usr/
COPY --from=archives cuda12/ /usr/
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM runtime AS cpu
COPY --from=build /stage/base/ /usr/
