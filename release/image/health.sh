#!/bin/bash
# The container's health check (specs/0204 IMG-10): asks the service's
# /health on the address for apps and is healthy only for its own answer.
# `anet status` would sign in, and every sign-in is a record in the site's
# security log; /health answers without one. bash opens the connection
# itself, so the image needs no HTTP client.
set -euo pipefail

exec 3<>/dev/tcp/127.0.0.1/11434
printf 'GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' >&3
answer="$(tr -d '\r' <&3)"
[ "$(head -n 1 <<<"$answer")" = "HTTP/1.1 200 OK" ]
[ "$(tail -n 1 <<<"$answer")" = '{"status":"ok"}' ]
