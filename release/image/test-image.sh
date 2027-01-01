#!/usr/bin/env bash
# Uses an anet image as a person does, before it is pushed (specs/0204 IMG-13;
# the checks T1 to T13 of its Verification):
#
#   release/image/test-image.sh <image> <chat model.gguf> [--next <image>] [--host-network]
#
# --next <image> is the image of the release after it: the same volume is then
# served by that image and by the first again.
# --host-network also starts it as a person does on a Linux machine, with the
# machine's network and the caller's own account, and asks the address for
# apps with curl. It needs 127.0.0.1:11434 free on this machine.
set -euo pipefail
shopt -s inherit_errexit

[ $# -ge 2 ] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
image="$1" model="$2"
shift 2
next="" host_network=no
while [ $# -gt 0 ]; do
    case "$1" in
        --next) next="${2:?--next needs a value}"; shift 2 ;;
        --host-network) host_network=yes; shift ;;
        *) echo "test-image.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -f "$model" ] || { echo "test-image.sh: $model is not a file" >&2; exit 2; }
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"

fail() { echo "FAIL: $*" >&2; exit 1; }
# grep that reads its input to the end: `grep -q` leaves at the first match,
# which ends the command before it in the pipe with an error.
has() { grep "$@" >/dev/null; }
step() { echo "== $*"; }

name="anet-image-test-$$"
volume="$name"
folder=""
finish() {
    local code=$?
    if [ "$code" != 0 ]; then
        docker logs "$name" 2>&1 | tail -n 40 >&2 || true
    fi
    docker rm -f "$name" "$name-port" "$name-refused" >/dev/null 2>&1 || true
    docker volume rm "$volume" "$name-other" >/dev/null 2>&1 || true
    [ -z "$folder" ] || rm -rf "$folder"
    exit "$code"
}
trap finish EXIT

# One request to the address for apps from inside the container, as the
# account <user>. bash opens the connection, so neither the image nor this
# machine needs a tool for it.
ask_as() {
    local user="$1" path="$2" body="${3:-}" method=GET
    [ -z "$body" ] || method=POST
    docker exec -u "$user" -e REQUEST_METHOD="$method" -e REQUEST_PATH="$path" -e REQUEST_BODY="$body" "$name" bash -c '
        exec 3<>/dev/tcp/127.0.0.1/11434
        printf "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %s\r\nConnection: close\r\n\r\n%s" \
            "$REQUEST_METHOD" "$REQUEST_PATH" "${#REQUEST_BODY}" "$REQUEST_BODY" >&3
        cat <&3' | tr -d '\r'
}
rome='{"model":"small","max_tokens":400,"temperature":0,"messages":[{"role":"user","content":"What is the capital of Italy?"}]}'
# The small model names another city now and then when it picks its words by
# chance, so one of three chats has to be right, as in test-release-session.sh.
chat_names_paris() {
    for _ in 1 2 3; do
        if docker exec "$name" anet chat small "What is the capital of France?" | tee /dev/stderr | has -i paris; then return 0; fi
    done
    fail "the model does not name Paris in three answers"
}
api_names_rome() {
    local answer
    answer="$(ask_as 10001 /v1/chat/completions "$rome")"
    sed -n 1p <<<"$answer" | has -x "HTTP/1.1 200 OK" || fail "the address for apps does not answer its owner: $answer"
    tail -n 1 <<<"$answer" | has -i '"content":"[^"]*rome' || fail "the address for apps does not name Rome: $answer"
}
wait_until_healthy() {
    for _ in $(seq 1 90); do
        case "$(docker inspect --format '{{.State.Health.Status}}' "$name")" in
            healthy) return 0 ;;
            unhealthy) fail "the container is unhealthy" ;;
        esac
        [ "$(docker inspect --format '{{.State.Running}}' "$name")" = true ] || fail "the container ended"
        sleep 1
    done
    fail "the container is not healthy after 90 seconds"
}
security_log_bytes() { docker exec "$name" bash -o pipefail -c 'cat /data/site/log/security-*.jsonl | wc -c'; }
release_of() { docker inspect --format '{{index .Config.Labels "org.opencontainers.image.version"}}' "$1"; }

step "T1 the release"
release="$(release_of "$image")"
docker run --rm "$image" version | tee /dev/stderr | has -x "release $release (.*)" || fail "the image does not run the release its label names ($release)"

step "T2 what the image declares"
declared="$(docker inspect --format 'user={{.Config.User}} ports={{len .Config.ExposedPorts}} volumes={{len .Config.Volumes}}' "$image")"
[ "$declared" = "user=10001:10001 ports=0 volumes=0" ] || fail "the image declares $declared"
environment="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image")"
for setting in HOME=/data ANET_HOME=/data/site ANET_SOCKET=/data/site/anet.sock; do
    has -xF "$setting" <<<"$environment" || fail "the image does not set $setting"
done
for label in title description source url documentation licenses version revision; do
    [ -n "$(docker inspect --format "{{index .Config.Labels \"org.opencontainers.image.$label\"}}" "$image")" ] ||
        fail "the image has no label org.opencontainers.image.$label"
done
docker run --rm --entrypoint /bin/sh "$image" -c 'ls -ldn /data; grep "^anet:" /etc/passwd' | tee /dev/stderr |
    tr '\n' ' ' | has '^drwxr-xr-x [0-9]* 10001 10001 .*anet:x:10001:10001::/data:/usr/sbin/nologin' || fail "/data or the account is not as specified"

step "T3 a first start with no terminal, and a command typed at once"
docker volume create "$volume" >/dev/null
docker run -d --name "$name" --memory 3g -v "$volume:/data" -v "$model:/models/small.gguf:ro" "$image" >/dev/null
# The catalog has no such model, so the command must have reached the service
# to say so; it waited for it instead of setting up a second site.
typed_at_once="$(docker exec "$name" anet pull no-such-model 2>&1 || true)"
has "is not in this release's catalog" <<<"$typed_at_once" || fail "a command typed at once did not reach the service: $typed_at_once"
[ "$(docker inspect --format '{{.State.Running}}' "$name")" = true ] || fail "a command typed at once ended the container"
# A health probe may be running beside the service at this moment; it runs
# as the same account.
processes="$(docker top "$name" -eo pid,uid,args | tail -n +2 | awk '{ $1 = ""; $0 = $0; $1 = $1; print }')"
echo "$processes"
[ "$(grep -cx "10001 /opt/anet/anet serve" <<<"$processes")" = 1 ] || fail "the container does not run one anet serve as user 10001"
if grep -v "^10001 " <<<"$processes"; then fail "a process of the container runs as another account"; fi

step "T4 a model, a chat and the address for apps"
docker exec "$name" anet import /models/small.gguf --name small
docker exec "$name" anet list | tee /dev/stderr | has '^small ' || fail "the imported model is not listed"
chat_names_paris
api_names_rome

step "T5 another account and root are refused"
ask_as 12345 /v1/models | sed -n 1p | tee /dev/stderr | has -x "HTTP/1.1 401 Unauthorized" || fail "another account is answered on the address for apps"
ask_as 0 /v1/models | sed -n 1p | has -x "HTTP/1.1 401 Unauthorized" || fail "root is answered on the address for apps"
if refused="$(docker exec -u 0 "$name" anet status 2>&1)"; then fail "root's anet status is answered: $refused"; fi
has "401 unbound_peer" <<<"$refused" || fail "root's anet status fails for another reason: $refused"

step "T6 a published port reaches nothing"
docker run -d --name "$name-port" -p 127.0.0.1::11434 "$image" >/dev/null
port="$(docker port "$name-port" 11434/tcp | sed -n '1s/.*://p')"
[ -n "$port" ] || fail "Docker published no port"
for _ in $(seq 1 60); do
    docker exec "$name-port" anet-health 2>/dev/null && break
    sleep 1
done
docker exec "$name-port" anet-health || fail "the second container's service does not answer inside it"
code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "http://127.0.0.1:$port/health" || true)"
[ "$code" = 000 ] || fail "a published port is answered with $code"
docker rm -f "$name-port" >/dev/null

step "T7 the memory limit is followed"
docker logs "$name" 2>&1 | has "follows a limit below the machine's memory limit_bytes=3221225472" || fail "the log does not name the limit of 3 GiB"
docker exec "$name" anet status | tee /dev/stderr | has -E '^memory: .* of (2(\.[0-9])?|[01](\.[0-9])?) GB reserved$' || fail "the budget is not below the limit"

step "T8 the health check, and what it writes"
wait_until_healthy
before="$(security_log_bytes)"
[ "$before" -gt 0 ] || fail "the security log cannot be measured"
for _ in $(seq 1 10); do docker exec "$name" anet-health; done
[ "$(security_log_bytes)" = "$before" ] || fail "ten health checks grew the security log from $before to $(security_log_bytes) bytes"

step "T9 stop, start, and the model is still there"
settings_before="$(docker exec "$name" sh -c 'cd /data/site/access && sha256sum principals.json bindings.json policies.cedar site-signing-key.json')"
started="$(date +%s)"
docker stop "$name" >/dev/null
[ $(($(date +%s) - started)) -lt 10 ] || fail "the stop took Docker's whole 10 seconds"
[ "$(docker inspect --format '{{.State.ExitCode}}' "$name")" = 0 ] || fail "the service did not end with 0"
docker logs "$name" 2>&1 | tail -n 1 | has -x "anet: stopped" || fail "the service did not say it stopped"
docker start "$name" >/dev/null
docker exec "$name" anet list | has '^small ' || fail "the model is gone after a restart"
chat_names_paris
[ "$(docker exec "$name" sh -c 'cd /data/site/access && sha256sum principals.json bindings.json policies.cedar site-signing-key.json')" = "$settings_before" ] ||
    fail "a second start changed the site's people, bindings, policies or key"

step "T10 a volume of another account is refused"
docker volume create "$name-other" >/dev/null
if refused="$(timeout 120 docker run --name "$name-refused" --user 12345:12345 -v "$name-other:/data" "$image" 2>&1)"; then fail "a start on another account's folder went on: $refused"; fi
has "above the model store could let another account replace the store" <<<"$refused" || fail "the refusal does not say why: $refused"
if has "serving on" <<<"$refused"; then fail "the service started after a failed setup"; fi

step "T11 after a killed service: no network, a read-only root, no capabilities, and a command typed at once"
docker rm -f "$name" >/dev/null
docker run --rm --entrypoint /bin/sh -v "$volume:/data" "$image" -c 'test -S /data/site/anet.sock' ||
    fail "the killed service left no socket behind, so this does not show what it should"
docker run -d --name "$name" --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
    -v "$volume:/data" "$image" >/dev/null
# One try: a command that met the old socket would be refused here.
docker exec "$name" anet list | has '^small ' || fail "a command typed at once after a killed service did not reach the new one"
chat_names_paris
api_names_rome

if [ -n "$next" ]; then
    step "T12 the next release on the same volume, and back"
    for other in "$next" "$image"; do
        docker rm -f "$name" >/dev/null
        docker run -d --name "$name" -v "$volume:/data" "$other" >/dev/null
        serving="$(docker exec "$name" anet status | sed -n 1p)"
        echo "$serving"
        has "^service: anet release $(release_of "$other"), " <<<"$serving" || fail "the volume is not served by the release of $other"
        docker exec "$name" anet list | has '^small ' || fail "the model is not listed under $other"
        chat_names_paris
    done
fi

if [ "$host_network" = yes ]; then
    step "T13 the machine's own apps, with the machine's network and account"
    docker rm -f "$name" >/dev/null
    # A folder of this account that group and others cannot write to, as the
    # engine asks of what lies above a site.
    folder="$(mktemp -d "$HOME/anet-image-test.XXXXXX")"
    chmod 0755 "$folder"
    docker run -d --name "$name" --network host --user "$(id -u):$(id -g)" \
        -v "$folder:/data" -v "$model:/models/small.gguf:ro" "$image" >/dev/null
    docker exec "$name" anet status | tee /dev/stderr | has -x "apps: http://127.0.0.1:11434" ||
        fail "the address for apps is not open on this machine; another program may hold it"
    docker exec "$name" anet import /models/small.gguf --name small
    curl -sS --fail-with-body --max-time 600 -H 'content-type: application/json' \
        http://127.0.0.1:11434/v1/chat/completions -d "$rome" | tee /dev/stderr | has -i '"content":"[^"]*rome' ||
        fail "an app on this machine does not get an answer that names Rome"
    echo
    docker rm -f "$name" >/dev/null
fi

echo "test-image.sh: ALL CHECKS PASSED"
