# The accelerators build image with clang and its sanitizer and fuzzer runtimes, for the card
# runtime's fuzz target (specs/0104, CFU-1).
ARG BUILD_IMAGE
FROM ${BUILD_IMAGE}

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends clang llvm libclang-rt-18-dev \
    && rm -rf /var/lib/apt/lists/*
