#!/usr/bin/env bash
# Fetches the small models of the test round (specs/0181 OPR-15), checks each
# against its pinned SHA-256 and prints the settings the tests read them by:
#
#   release/round/fetch-models.sh <folder>
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
# The tests refuse a model below a folder others may write to.
umask 022
mkdir -p "$1"
folder="$(cd "$1" && pwd)"

fetch() {
    local variable="$1" repository="$2" commit="$3" file="$4" sha256="$5" digest
    # Each in a folder of its own, since a test takes all of a folder.
    mkdir -p "$folder/$variable"
    curl -fsSL --retry 5 --retry-all-errors -o "$folder/$variable/$file" \
        "https://huggingface.co/$repository/resolve/$commit/$file"
    digest="$(shasum -a 256 "$folder/$variable/$file" | cut -d' ' -f1)"
    [ "$digest" = "$sha256" ] || { echo "fetch-models.sh: $file has the SHA-256 $digest, not $sha256" >&2; exit 1; }
    printf '%s=%s\n' "$variable" "$folder/$variable/$file"
}

fetch TEST_MODEL bartowski/Qwen_Qwen3-0.6B-GGUF 60b85c0e3d8fe0f6474f406922a26d12aca4550d \
    Qwen_Qwen3-0.6B-Q4_K_M.gguf 9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14
fetch ANET_TEST_EMBEDDING_MODEL CompendiumLabs/bge-small-en-v1.5-gguf d32f8c040ea3b516330eeb75b72bcc2d3a780ab7 \
    bge-small-en-v1.5-q8_0.gguf ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514
fetch ANET_TEST_SLIDING_WINDOW_MODEL unsloth/gemma-3-270m-it-GGUF c90975dbd40c0c7b275fefaae758c3415c906238 \
    gemma-3-270m-it-Q4_K_M.gguf b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39
fetch ANET_TEST_RECURRENT_MODEL unsloth/Qwen3.5-0.8B-GGUF 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 \
    Qwen3.5-0.8B-Q4_K_M.gguf bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517
