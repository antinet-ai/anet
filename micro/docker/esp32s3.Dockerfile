# Build image for the micro tier's ESP32-S3 target (specs/0112, ES3-2). It is built for the host's
# architecture. The base is the Ubuntu 24.04 release of specs/0074, pinned by each platform's
# manifest digest (passed by micro/scripts/run-esp32s3-suite). ESP-IDF's release archive and
# Espressif's Xtensa toolchain are copied from the downloads that script checked and checked again
# here by SHA-256; ESP-IDF's Python packages install only with the hashes the committed
# requirements file pins.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG IDF_ARCHIVE
ARG IDF_SHA256
ARG TOOLCHAIN_ARCHIVE
ARG TOOLCHAIN_SHA256

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        cmake \
        ninja-build \
        python3 \
        python3-venv \
        unzip \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

COPY ${IDF_ARCHIVE} ${TOOLCHAIN_ARCHIVE} idf-python-requirements.txt /downloads/
RUN cd /downloads \
    && echo "${IDF_SHA256}  ${IDF_ARCHIVE}" | sha256sum -c - \
    && echo "${TOOLCHAIN_SHA256}  ${TOOLCHAIN_ARCHIVE}" | sha256sum -c - \
    && unzip -q "${IDF_ARCHIVE}" -d /opt \
    && mv /opt/esp-idf-v6.1.1 /opt/esp-idf \
    && mkdir -p /opt/xtensa-esp-elf \
    && tar -xJf "${TOOLCHAIN_ARCHIVE}" -C /opt/xtensa-esp-elf --strip-components=1 \
    && python3 -m venv /opt/idf-python \
    && /opt/idf-python/bin/pip install --no-cache-dir --no-deps --require-hashes \
        -r /downloads/idf-python-requirements.txt \
    && rm -rf /downloads

# ESP-IDF v6.1.1 pins CMake 4.0.3 (tools/tools.json); Ubuntu's 3.28 refuses one of its generator
# expressions.
ARG CMAKE_ARCHIVE
ARG CMAKE_SHA256
COPY ${CMAKE_ARCHIVE} /downloads/
RUN cd /downloads \
    && echo "${CMAKE_SHA256}  ${CMAKE_ARCHIVE}" | sha256sum -c - \
    && mkdir -p /opt/cmake \
    && tar -xzf "${CMAKE_ARCHIVE}" -C /opt/cmake --strip-components=1 \
    && rm -rf /downloads

# ESP-IDF checks the installed packages against its constraints file at configure time; this is
# the file the requirements were compiled from (micro/targets/esp32s3/espidf.constraints.v6.1.txt).
COPY espidf.constraints.v6.1.txt /opt/espressif/

# The component manager would reach the network at configure time; the build uses only the
# components in ESP-IDF and the ones micro/ names.
ENV IDF_PATH=/opt/esp-idf \
    IDF_TOOLS_PATH=/opt/espressif \
    IDF_PYTHON_ENV_PATH=/opt/idf-python \
    IDF_COMPONENT_MANAGER=0 \
    PATH=/opt/cmake/bin:/opt/xtensa-esp-elf/bin:/opt/idf-python/bin:${PATH}
