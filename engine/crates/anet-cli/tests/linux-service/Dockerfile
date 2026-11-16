# A Debian 12 machine booted with systemd 252, for the service and release
# checks of specs/0053 and specs/0054 (run.sh). It holds nothing of the
# engine; the releases are mounted at /releases. libgomp1 is the one
# library the release needs beyond libc and libgcc: the runtime's OpenMP.
FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends systemd systemd-sysv dbus procps iproute2 util-linux libgomp1 \
 && rm -rf /var/lib/apt/lists/*
STOPSIGNAL SIGRTMIN+3
CMD ["/lib/systemd/systemd"]
