#!/usr/bin/env bash
# Uses a release as a new person does, on the machine it is for (specs/0181
# OPR-15): installs it into an empty home folder, imports a model, chats, calls
# both APIs and a tool, updates to a second release, goes back and stops.
#
#   release/public/test-release-session.sh <anet-<n>-<platform>.tar.gz> <anet-<m>-<platform>.tar.gz> <chat model.gguf>
#
# Each archive's .sha256 must lie beside it. The installer is given a throwaway
# signing key, so what the release workflow signs is not checked here.
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd)"
first="$1" second="$2" model="$3"
fail() { echo "FAIL: $*" >&2; exit 1; }
step() { echo "== $*"; }

# A socket's path may have about 100 characters, so the home folder is short.
home="$(mktemp -d "$HOME/r.XXXX")"
anet="$home/.local/bin/anet"
in_home() { env -u XDG_DATA_HOME -u XDG_CONFIG_HOME -u ANET_HOME -u ANET_SOCKET HOME="$home" "$@"; }
finish() {
    local code=$?
    in_home "$anet" stop >/dev/null 2>&1 || true
    if [ "$code" != 0 ]; then
        find "$home" -name "*.log" -size -200k -exec sh -c 'echo "--- $1"; tail -n 40 "$1"' _ {} \; >&2 || true
    fi
    rm -rf "$home"
    exit "$code"
}
trap finish EXIT

ssh-keygen -q -t ed25519 -N "" -C "" -f "$home/installer-key"
mkdir "$home/carried"
for archive in "$first" "$second"; do
    cp "$archive" "$archive.sha256" "$home/carried/"
    ssh-keygen -q -Y sign -f "$home/installer-key" -n anet-release "$home/carried/$(basename "$archive")"
done
number_of() { basename "$1" | cut -d- -f2; }
name="$(basename "$first" .tar.gz)"
mkdir "$home/peek"
tar -C "$home/peek" -xzf "$first"
release_key="$("$home/peek/$name/anet" version | sed -n 's/^release key //p')"
"$here/stamp-install.sh" "$here/install.sh" "$release_key" "$(cut -d' ' -f1,2 "$home/installer-key.pub")" "$home/install.sh"
install_release() {
    in_home SHELL=/bin/bash bash "$home/install.sh" --archive "$home/carried/$(basename "$1")"
    local printed
    printed="$(in_home "$anet" version)"
    grep -q "^release $(number_of "$1") " <<<"$printed" || fail "release $(number_of "$1") is not the one installed: $printed"
}

step "install release $(number_of "$first")"
install_release "$first"

step "import and list a model"
in_home "$anet" import "$model" --name small
in_home "$anet" list | grep small || fail "the imported model is not listed"

step "chat"
# A chat picks its words by chance, and the small model then names another city
# now and then (2 of 17 answers by 2026-12-31), so one of three has to be
# right. The requests below ask for the likeliest answer and get one try.
chat_names_paris() {
    for _ in 1 2 3; do
        in_home "$anet" chat small "What is the capital of France?" | tee "$home/answer"
        if grep -qi paris "$home/answer"; then return 0; fi
    done
    fail "the model does not name Paris in three answers on release $(number_of "$1")"
}
chat_names_paris "$first"

socket="$(find "$home" -name anet.sock -type s | head -n 1)"
[ -n "$socket" ] || fail "the site has no socket"
ask() { curl -sS --fail-with-body --max-time 600 --unix-socket "$socket" -H 'content-type: application/json' "http://localhost$1" -d "$2"; }

step "OpenAI chat route"
ask /v1/chat/completions '{"model":"small","max_tokens":400,"temperature":0,"messages":[{"role":"user","content":"What is the capital of Italy?"}]}' | tee "$home/openai"
echo
jq -e '.choices[0].message.content | test("rome"; "i")' "$home/openai" >/dev/null || fail "the chat route does not name Rome"

# Apps built for a local model service, which know nothing of anet
# (specs/0196): the models, and nothing else of the owner's.
step "the address for local apps"
apps=http://127.0.0.1:11434
in_home "$anet" status | grep "^apps: $apps" || fail "the status does not name the address for apps"
curl -sS --fail-with-body --max-time 600 -H 'content-type: application/json' "$apps/v1/chat/completions" \
    -d '{"model":"small:latest","max_tokens":400,"temperature":0,"messages":[{"role":"user","content":"What is the capital of Italy?"}]}' | tee "$home/app"
echo
jq -e '.choices[0].message.content | test("rome"; "i")' "$home/app" >/dev/null || fail "an app's chat does not name Rome"
code_of() { "$@" -s -o /dev/null -w '%{http_code}' --max-time 20 || true; }
for path in v1/settings v1/records metrics; do
    [ "$(code_of curl "$apps/$path")" = 403 ] || fail "an app reads /$path"
done
# Another account gets no list of models: a refusal, or no answer at all.
refuses_another_account() {
    sudo -n true 2>/dev/null || return 0
    local answer
    answer="$(code_of sudo -n -u nobody curl "$@")"
    case "$answer" in 000 | 401) ;; *) fail "another account got $answer from $1" ;; esac
    echo "another account is refused at $1 ($answer)"
}
refuses_another_account "$apps/v1/models"

step "the address for code editors"
editors=http://127.0.0.1:11435
in_home "$anet" editor >"$home/editor"
key="$(awk '$1 == "key" { print $2; exit }' "$home/editor")"
[ "$(code_of curl "$editors/v1/models" -H "authorization: Bearer $key")" = 200 ] || fail "the editors' address does not answer its key"
refuses_another_account "$editors/v1/models" -H "authorization: Bearer $key"
in_home "$anet" editor --off

# As a reader runs it, with only the model's name changed: the examples have
# to work on every system the README names.
step "the Python examples of README.md"
command -v uv >/dev/null || fail "uv is needed to run the examples of README.md"
repository="$(cd "$here/../.." && pwd)"
python3 - "$repository/README.md" "$home" <<'EXAMPLES'
import pathlib, re, sys
readme, folder = map(pathlib.Path, sys.argv[1:])
blocks = re.findall(r"^```python\n(.*?)^```", readme.read_text(), re.S | re.M)
if not blocks:
    sys.exit("README.md holds no Python example")
for number, block in enumerate(blocks):
    if '"qwen3-4b"' not in block:
        sys.exit("a Python example of README.md names another model than qwen3-4b")
    (folder / f"example-{number}.py").write_text(block.replace('"qwen3-4b"', '"small"'))
EXAMPLES
for example in "$home"/example-*.py; do
    in_home uv run --quiet --locked --project "$repository/sdk/python" --all-extras python "$example" | tee "$home/printed"
    grep -q '[[:alnum:]]' "$home/printed" || fail "$(basename "$example") prints nothing"
done

step "Anthropic messages route"
ask /v1/messages '{"model":"small","max_tokens":400,"messages":[{"role":"user","content":"Say hello."}]}' | tee "$home/anthropic"
echo
jq -e '[.content[] | select(.type == "text") | .text] | add | length > 0' "$home/anthropic" >/dev/null || fail "the messages route gives no text"

step "a call of a tool"
ask /v1/chat/completions '{"model":"small","max_tokens":400,"temperature":0,"messages":[{"role":"user","content":"What is the weather in Oslo?"}],"tools":[{"type":"function","function":{"name":"weather_in","description":"The weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required"}' | tee "$home/tool"
echo
jq -e '.choices[0].message.tool_calls[0].function | .name == "weather_in" and (.arguments | fromjson | .city | test("oslo"; "i"))' "$home/tool" >/dev/null ||
    fail "the tool is not called for Oslo"

step "an answer in a fixed form"
ask /v1/chat/completions '{"model":"small","max_tokens":600,"temperature":0,"messages":[{"role":"user","content":"Ada Lovelace was born in 1815. Give her name and year of birth."}],"response_format":{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"born":{"type":"integer"}},"required":["name","born"],"additionalProperties":false}}}}' | tee "$home/form"
echo
jq -e '.choices[0].message.content | fromjson | .born == 1815' "$home/form" >/dev/null || fail "the form does not hold 1815"

for archive in "$second" "$first"; do
    step "change to release $(number_of "$archive") and chat again"
    install_release "$archive"
    chat_names_paris "$archive"
done

step "stop"
in_home "$anet" stop
[ ! -S "$socket" ] || ! curl -s --max-time 5 --unix-socket "$socket" http://localhost/healthz >/dev/null || fail "the service still answers"
echo "test-release-session.sh: ALL CHECKS PASSED"
