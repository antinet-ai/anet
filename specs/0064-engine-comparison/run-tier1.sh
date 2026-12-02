#!/bin/sh
# Tier 1 of specs/0064: every engine that runs on this machine's CPU, on
# the same model file, each alone on the machine, taking turns round by
# round (CMP-12).
#
#   run-tier1.sh <label> <gguf file> <ollama model to build on> [rounds]
#
# PROMPT_STORES=off runs anet and llama-server with their host prompt
# stores off and records them under results/no-prompt-stores/, apart from
# the default comparison (specs/0128, PSA-9).
#
# Run from the repository root after `cargo build --release -p anet-coverage`
# and after building llama-server in vendor/llama.cpp/build-compare and
# vendor/ik_llama.cpp/build-compare.
set -eu

label=$1
model_file=$2
ollama_base=$3
rounds=${4:-5}

threads=4
at_once=4
context=4096
all_slots_context=$((context * at_once))
root=$(pwd)
out=$root/specs/0064-engine-comparison/results
prompt_stores=${PROMPT_STORES:-on}
anet_store_option=""
llama_store_option=""
case $prompt_stores in
    on) default_engines="anet llama-server ik_llama.cpp ollama" ;;
    off)
        default_engines="anet llama-server"
        anet_store_option="--prefix-store-megabytes 0"
        llama_store_option="--cache-ram 0"
        out=$out/no-prompt-stores
        mkdir -p "$out"
        ;;
    *)
        echo "PROMPT_STORES must be on or off, not $prompt_stores" >&2
        exit 2
        ;;
esac
work=$(mktemp -d)
tool=$root/engine/target/release/anet-coverage
sha256=$(shasum -a 256 "$model_file" | cut -d' ' -f1)
quantisation=Q4_K_M

# ENGINES names the engines to run, for a rerun of some of them.
engines=${ENGINES:-$default_engines}
if [ "$prompt_stores" = off ]; then
    for engine in $engines; do
        case $engine in
            anet | llama-server) ;;
            *)
                echo "$engine has no prompt-store switch in this runner; PROMPT_STORES=off runs anet and llama-server only" >&2
                exit 2
                ;;
        esac
    done
fi
wanted() {
    case " $engines " in *" $1 "*) return 0 ;; esac
    return 1
}

# Each engine is one JSON object of the plan, added by `plan_engine`.
engines_json=$work/engines.jsonl
: > "$engines_json"
# Every engine is told in its own request field to answer without
# thinking, beside the prompt's /no_think, which Ollama ignores on Qwen3
# (specs/0077, EFM-14): the llama.cpp servers and anet take the template
# setting, Ollama its reasoning effort.
template_no_thinking='{"chat_template_kwargs": {"enable_thinking": false}}'
ollama_no_thinking='{"reasoning_effort": "none"}'

plan_engine() {
    engine=$1 version=$2 revision=$3 runtime=$4 request_model=$5 start=$6 target=$7 target_file=$8 ready_marker=$9 no_thinking=${10}
    wanted "$engine" || return 0
    jq -n --arg name "$engine" --arg version "$version" --arg revision "$revision" \
        --arg runtime "$runtime" --arg start "$start" --arg request_model "$request_model" \
        --arg target "$target" --arg target_file "$target_file" --arg ready_marker "$ready_marker" \
        --argjson no_thinking "$no_thinking" \
        '{name: $name, version: $version, revision: $revision, runtime: $runtime,
          gpu: "none (CPU only)", start: $start, request_model: $request_model,
          target: (if $target == "" then null else $target end),
          target_file: (if $target_file == "" then null else $target_file end),
          ready_marker: (if $ready_marker == "" then null else $ready_marker end),
          no_thinking_fields: $no_thinking}' >> "$engines_json"
}

# One row for each engine, each at its best settings on the same threads,
# context and model file. anet runs at normal priority, the site setting of
# specs/0065, as every other engine does; its default is the idle class,
# which protects the product it runs beside and is not what a speed
# comparison measures.
anet_revision=$(git -C "$root" rev-parse --short HEAD)
plan_engine anet "0.1.0" "$anet_revision" "llama.cpp as pinned by llama-cpp-2 0.1.154" test-model \
    "TEST_MODEL=$model_file exec $tool compare serve-anet --socket-file $work/anet.socket --ready-marker $work/anet.ready --threads $threads --at-once $at_once --context $context --priority normal $anet_store_option" \
    "" "$work/anet.socket" "$work/anet.ready" "$template_no_thinking"

llama_server=$root/vendor/llama.cpp/build-compare/bin/llama-server
llama_revision=$(git -C "$root/vendor/llama.cpp" rev-parse --short HEAD)
plan_engine llama-server "build of $llama_revision" "$llama_revision" "llama.cpp $llama_revision" "$label" \
    "exec $llama_server -m $model_file --host 127.0.0.1 --port 18081 -ngl 0 -t $threads -tb $threads -c $all_slots_context -np $at_once --no-webui $llama_store_option" \
    tcp:127.0.0.1:18081 "" "" "$template_no_thinking"

ik_server=$root/vendor/ik_llama.cpp/build-compare/bin/llama-server
ik_revision=$(git -C "$root/vendor/ik_llama.cpp" rev-parse --short HEAD)
plan_engine ik_llama.cpp "build of $ik_revision" "$ik_revision" "its own fork of llama.cpp" "$label" \
    "exec $ik_server -m $model_file --host 127.0.0.1 --port 18082 -ngl 0 -t $threads -tb $threads -c $all_slots_context -np $at_once" \
    tcp:127.0.0.1:18082 "" "" "$template_no_thinking"

# Ollama serves a model by name, so a model is made on the same weights
# with the same threads and context and no GPU layers. It is removed from
# Ollama's store once the run is over.
ollama_model=compare-$label
ollama_environment="OLLAMA_HOST=127.0.0.1:18083 OLLAMA_NUM_PARALLEL=$at_once OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=60m"
ollama_store_command() {
    env $ollama_environment ollama serve > "$work/ollama-$1.log" 2>&1 &
    store_server=$!
    sleep 3
    shift
    OLLAMA_HOST=127.0.0.1:18083 ollama "$@"
    kill "$store_server"
    wait "$store_server" 2>/dev/null || true
}
if wanted ollama; then
    printf 'FROM %s\nPARAMETER num_gpu 0\nPARAMETER num_thread %s\nPARAMETER num_ctx %s\n' \
        "$ollama_base" "$threads" "$context" > "$work/Modelfile"
    ollama_store_command create create "$ollama_model" -f "$work/Modelfile"
    # With no Ollama server running, `ollama --version` prints a warning
    # line before the client version, which ended up in the table.
    ollama_version=$(ollama --version 2>/dev/null | tail -n 1 | sed 's/.*is //')
    plan_engine ollama "$ollama_version" "release $ollama_version" "its own runner" "$ollama_model" \
        "exec env $ollama_environment ollama serve" \
        tcp:127.0.0.1:18083 "" "" "$ollama_no_thinking"
fi

jq -s --arg model "$label" --arg sha256 "$sha256" --arg quantisation "$quantisation" \
    --argjson threads "$threads" --argjson context "$context" --argjson at_once "$at_once" \
    --argjson rounds "$rounds" --arg out "$out" --arg logs "$work/logs" \
    '{model: $model, model_sha256: $sha256, quantisation: $quantisation, threads: $threads,
      context_tokens_per_request: $context, requests_served_at_once: $at_once, rounds: $rounds,
      pause_seconds: 20, out: $out, logs: $logs, engines: .}' "$engines_json" > "$work/plan.json"

status=0
"$tool" compare run "$work/plan.json" || status=$?
if wanted ollama; then
    ollama_store_command remove rm "$ollama_model"
fi
[ "$status" -eq 0 ] || exit "$status"

"$tool" compare table "$out"
echo "engine logs: $work/logs"
