#!/usr/bin/env bash
# One model family on real weights (specs/0192, FAM-14), on a machine that
# holds one of its files: a plain answer, an answer over a document of about
# 8,000 tokens, and a tool call and the use of its result. What the model wrote
# is printed whole, to be read by a person; the script fails only where there
# is no answer, or where it lacks the one fact it has to hold.
#
#   release/round/family.sh <anet program> <what to pull> <memory in MiB>
set -euo pipefail

anet="$(realpath "$1")"
reference="$2"
memory_mib="$3"
here="$(cd "$(dirname "$0")" && pwd)"
fail() { echo "FAIL: $*" >&2; exit 1; }
step() { echo "== $*"; }

step "the machine"
grep -m1 "^model name" /proc/cpuinfo || true
free -m
df -h "$HOME" | tail -1

site="$HOME/.local/share/anet/site"
[ -d "$site" ] || "$anet" setup
step "serve with $memory_mib MiB"
"$anet" serve --memory-mib "$memory_mib" >"$HOME/serve.log" 2>&1 &
trap '"$anet" stop || true; grep -E " (WARN|ERROR) |^anet" "$HOME/serve.log" | tail -40' EXIT
socket="$site/anet.sock"
for _ in $(seq 60); do [ -S "$socket" ] && break; sleep 1; done
[ -S "$socket" ] || fail "the service did not start"

step "pull $reference"
"$anet" pull "$reference"
"$anet" list
model="$(curl -sS --fail-with-body --unix-socket "$socket" http://anet/v1/models | jq -r '.data[0].id')"
echo "the model is stored as $model"

# The answer to the request in the file $1, whole, in the file $2.
ask() {
    curl -sS --fail-with-body --max-time 5400 --unix-socket "$socket" -H 'content-type: application/json' \
        http://anet/v1/chat/completions -d @"$1" >"$2" || fail "no answer: $(cat "$2")"
}
shown() { jq '{message: .choices[0].message, finish: .choices[0].finish_reason, usage}' "$1"; }

failures=0
check() { # <what> <answer file> <pattern>
    shown "$2"
    if jq -r '.choices[0].message.content // ""' "$2" | grep -Eqi "$3"; then
        echo "holds: $1"
    else
        echo "MISSING: $1"
        failures=$((failures + 1))
    fi
}

work="$(mktemp -d)"
step "a plain answer"
python3 "$here/family_requests.py" plain "$model" >"$work/plain.json"
ask "$work/plain.json" "$work/plain.answer"
check "Canberra" "$work/plain.answer" canberra

step "an answer over a document"
python3 "$here/family_requests.py" document "$model" >"$work/document.json"
ask "$work/document.json" "$work/document.answer"
check "the deposit of room 47" "$work/document.answer" "1[,. ]?847"

step "a tool call"
python3 "$here/family_requests.py" call "$model" >"$work/call.json"
ask "$work/call.json" "$work/call.answer"
shown "$work/call.answer"
if jq -e '.choices[0].message.tool_calls[0].function | select(.name == "find_invoice") | .arguments | fromjson | .item | test("bike"; "i")' "$work/call.answer" >/dev/null; then
    step "the use of its result"
    python3 "$here/family_requests.py" result "$model" "$work/call.answer" >"$work/result.json"
    ask "$work/result.json" "$work/result.answer"
    check "480 euros" "$work/result.answer" 480
else
    echo "MISSING: a call of find_invoice for the bike"
    failures=$((failures + 1))
fi

"$anet" list
[ "$failures" -eq 0 ] || fail "$failures of the answers lack what they have to hold"
echo "family.sh: ALL CHECKS PASSED"
