# The image of one anet release (specs/0204): the published archive, installed
# by the release's own install.sh and copied unchanged, on Ubuntu 24.04, the
# system each release is tested on before it is tagged.
#
#   release/image/build.sh --release <n> --page <folder of the release page's files> ...
#
# The build context is this folder; the page's files are the second context
# `page`. There is no `syntax` line, so nothing outside the pinned builder
# reads this file.

# release/image/check-base.sh compares this digest with the one the tag names.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS system

# libgomp1 and libvulkan1 are what `anet` loads beside the C library;
# ca-certificates is what `anet pull` trusts a download by.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 anet \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /data --shell /usr/sbin/nologin anet \
    && install -d -o anet -g anet -m 0755 /data

FROM system AS installed
ARG RELEASE
ARG PLATFORM
# install.sh checks the release workflow's signature with ssh-keygen.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o anet -g anet /install
USER 10001:10001
COPY --from=page --chown=10001:10001 \
    anet-${RELEASE}-${PLATFORM}.tar.gz \
    anet-${RELEASE}-${PLATFORM}.tar.gz.sha256 \
    anet-${RELEASE}-${PLATFORM}.tar.gz.sig \
    install.sh \
    /install/page/
RUN HOME=/install bash /install/page/install.sh \
        --archive "/install/page/anet-${RELEASE}-${PLATFORM}.tar.gz" --no-shell-changes

FROM system
ARG RELEASE
ARG REVISION
COPY --from=installed --chown=root:root /install/.local/share/anet/releases/${RELEASE} /opt/anet
COPY --chmod=0755 start.sh /usr/local/bin/anet-start
COPY --chmod=0755 command.sh /usr/local/bin/anet
COPY --chmod=0755 health.sh /usr/local/bin/anet-health

# The socket named here is the one a personal site's service opens anyway.
# Naming it tells every command in the container to use the container's own
# service and never to set up a site or start a service itself.
ENV HOME=/data \
    ANET_HOME=/data/site \
    ANET_SOCKET=/data/site/anet.sock

USER 10001:10001
WORKDIR /data
RUN printed="$(/opt/anet/anet version)" && echo "$printed" | grep -x "release ${RELEASE} (.*)"

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["/usr/local/bin/anet-health"]
ENTRYPOINT ["/usr/local/bin/anet-start"]
CMD ["serve"]

LABEL org.opencontainers.image.title="anet" \
      org.opencontainers.image.description="Specialized inference engine for local AI agents. Run and serve open weight and ML models safely on CPUs, GPUs, NPUs, accelerator cards and microcontrollers." \
      org.opencontainers.image.source="https://github.com/antinet-ai/anet" \
      org.opencontainers.image.url="https://antinet.co" \
      org.opencontainers.image.documentation="https://antinet.co/docs" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${RELEASE}" \
      org.opencontainers.image.revision="${REVISION}"
