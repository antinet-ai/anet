# The image that builds Linux releases (specs/0079 PUB-13). AlmaLinux 8 with
# glibc 2.28, so a release runs on RHEL 8 and later, Debian 10 and later and
# Ubuntu 20.04 and later; GCC 14 from its toolset, clang for bindgen, Vulkan
# headers from the distribution, and glslc and SPIRV-Headers, which the
# distribution does not ship, from a pinned shaderc tag.
#
#   docker build --build-arg BASE=<manylinux_2_28 image for the architecture> -t anet-release-build release/linux-build
ARG BASE
FROM ${BASE}

RUN dnf install -y --setopt=install_weak_deps=False \
        clang-devel llvm-devel vulkan-headers vulkan-loader-devel python3 git \
    && dnf clean all

# glslc compiles llama.cpp's Vulkan shaders at build time; it is not shipped.
ARG SHADERC_TAG=v2026.4
ARG SHADERC_COMMIT=b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc
RUN git clone --branch "$SHADERC_TAG" --depth 1 https://github.com/google/shaderc /tmp/shaderc \
    && test "$(git -C /tmp/shaderc rev-parse HEAD)" = "$SHADERC_COMMIT" \
    && cd /tmp/shaderc && python3 utils/git-sync-deps \
    && cmake -S /tmp/shaderc -B /tmp/shaderc/build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
        -DSHADERC_SKIP_TESTS=ON -DSHADERC_SKIP_EXAMPLES=ON -DSHADERC_SKIP_COPYRIGHT_CHECK=ON \
        -DSPIRV_SKIP_TESTS=ON -DENABLE_GLSLANG_BINARIES=OFF \
    && cmake --build /tmp/shaderc/build --target glslc_exe -j "$(nproc)" \
    && install -m 0755 /tmp/shaderc/build/glslc/glslc /usr/local/bin/glslc \
    && cmake -S /tmp/shaderc/third_party/spirv-headers -B /tmp/spirv-headers -DSPIRV_HEADERS_ENABLE_TESTS=OFF \
    && cmake --install /tmp/spirv-headers --prefix /usr/local \
    && rm -rf /tmp/shaderc

ARG RUST_TOOLCHAIN=1.98.0
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN" \
    && chmod -R a+w "$RUSTUP_HOME" "$CARGO_HOME"

RUN git config --system --add safe.directory '*'
