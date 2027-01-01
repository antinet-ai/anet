#!/bin/sh
# What the container starts with (specs/0204 IMG-7). `serve`, the default
# command, sets up a personal site first when the data folder holds none,
# which asks nothing and needs no terminal. Every other command goes to anet
# as it is, so `docker run <image> version` prints the release.
set -eu

if [ "${1:-}" = serve ] && [ ! -e "$ANET_HOME" ]; then
    /opt/anet/anet setup
fi
# anet replaces this script, so it is the process Docker stops.
exec /opt/anet/anet "$@"
