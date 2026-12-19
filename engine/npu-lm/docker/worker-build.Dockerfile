# Build image for the AMD NPU language worker (specs/0107 NAB-7): the runtime's own build image of
# specs/0084, passed in as BASE_IMAGE by engine/npu-lm/scripts/build-npu-lm-worker, with the Rust
# toolchain the workspace asks for. The worker links the runtime's bridge, which is built against
# this image's C library, so it is linked in the same image. Ubuntu's own cargo (1.93) is older
# than the workspace's rust-version, so the toolchain is Rust's standalone release; the script
# checks its published SHA-256 and unpacks the .xz before handing it in as the build context.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG RUST_VERSION
COPY rust-${RUST_VERSION}-x86_64-unknown-linux-gnu.tar /tmp/rust.tar
RUN mkdir /tmp/rust \
    && tar -xf /tmp/rust.tar -C /tmp/rust --strip-components=1 \
    && /tmp/rust/install.sh --prefix=/opt/rust \
        --components=rustc,cargo,rust-std-x86_64-unknown-linux-gnu \
    && rm -rf /tmp/rust /tmp/rust.tar

ENV PATH=/opt/rust/bin:${PATH}
