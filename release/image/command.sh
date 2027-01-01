#!/bin/bash
# `anet` as a person types it in the container, for example with
# `docker exec <container> anet pull <model>` (specs/0204 IMG-22). A command
# typed right after the container starts waits here until the service
# answers, a minute at most, and then runs unchanged.
set -euo pipefail

service_process_exists() {
    local process
    for process in /proc/[0-9]*; do
        case "$(2>/dev/null tr '\0' ' ' <"$process/cmdline")" in
            *"/anet-start serve"* | "/opt/anet/anet serve"*) return 0 ;;
        esac
    done
    return 1
}

# The socket's file says nothing: a service that was killed leaves it behind.
# The health check writes no record, so it is asked first. Where another
# program holds the address for apps it fails although the service runs, and
# only then is the service asked over its socket. A refusal there, which
# another account than the owner's gets, is an answer too.
service_answers() {
    timeout 3 /usr/local/bin/anet-health 2>/dev/null && return 0
    local said status=0
    said="$(timeout 5 /opt/anet/anet status 2>&1 </dev/null)" || status=$?
    [ "$status" -eq 0 ] && return 0
    [ "$status" -ne 124 ] && [[ "$said" != *"could not reach the service"* ]]
}

while [ "$SECONDS" -lt 60 ] && service_process_exists && ! service_answers; do
    sleep 0.1
done
exec /opt/anet/anet "$@"
