#!/usr/bin/env bash
# The newest public release as a new person meets it (specs/0181 OPR-9): the
# documented command installs it, a small model is downloaded by its name, and
# the same easy question is asked many times. A small model can get one of them
# wrong by chance; a processor on which the engine computes wrongly shows as
# many wrong answers or as a wrong likeliest answer.
#
#   release/round/first-day.sh [<how often to ask>]
set -euo pipefail

times="${1:-40}"
fail() { echo "FAIL: $*" >&2; exit 1; }
step() { echo "== $*"; }

step "the processor"
if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
    socket="$HOME/Library/Application Support/anet/site/anet.sock"
else
    lscpu | grep -E "^Model name" || true
    grep -m1 ^flags /proc/cpuinfo | tr ' ' '\n' | grep -E "^(avx2|avx512|amx|avx_vnni|fma|f16c)" | tr '\n' ' '
    echo
    socket="$HOME/.local/share/anet/site/anet.sock"
fi

step "install with the documented command"
curl -fsSL https://antinet.co/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
anet version

step "download a model by its name and chat"
anet pull qwen3:0.6b
anet list
anet chat qwen3:0.6b "What is the capital of France?"

ask() {
    curl -sS --fail-with-body --max-time 300 --unix-socket "$socket" -H 'content-type: application/json' \
        http://anet/v1/chat/completions -d "{\"model\":\"qwen3-0.6b\",\"max_tokens\":800,$1\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}]}" |
        jq -r '.choices[0].message.content' | tr '\n' ' '
}

step "the likeliest answer, with and without thinking"
for thinking in true false; do
    answer="$(ask "\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":$thinking},")"
    echo "thinking $thinking: $answer"
    grep -qi paris <<<"$answer" || fail "the likeliest answer does not name Paris"
done

for thinking in true false; do
    step "$times answers as people get them, thinking $thinking"
    wrong=0
    for _ in $(seq "$times"); do
        answer="$(ask "\"chat_template_kwargs\":{\"enable_thinking\":$thinking},")"
        grep -qi paris <<<"$answer" || { wrong=$((wrong + 1)); echo "wrong: $answer"; }
    done
    echo "$wrong of $times are wrong"
    [ "$((wrong * 10))" -le "$times" ] || fail "more than one answer in ten is wrong"
done
anet stop
echo "first-day.sh: ALL CHECKS PASSED"
