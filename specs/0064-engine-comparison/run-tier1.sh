#!/bin/sh
# Tier 1 of specs/0064: every engine that runs on this machine's CPU, on
# the same model file, one after another, each alone on the machine.
#
#   run-tier1.sh <label> <gguf file> <ollama model to build on> [passes]
#
# Run from the repository root after `cargo build --release -p anet-coverage`
# and after building llama-server in vendor/llama.cpp/build-compare and
# vendor/ik_llama.cpp/build-compare.
set -eu

label=$1
model_file=$2
ollama_base=$3
passes=${4:-5}

threads=4
at_once=4
context=4096
all_slots_context=$((context * at_once))
root=$(pwd)
out=$root/specs/0064-engine-comparison/results
work=$(mktemp -d)
tool=$root/engine/target/release/anet-coverage
sha256=$(shasum -a 256 "$model_file" | cut -d' ' -f1)
quantisation=Q4_K_M

# ENGINES names the engines to run, for a rerun of some of them.
engines=${ENGINES:-"anet llama-server llama-server-background ik_llama.cpp ollama"}
wanted() {
    case " $engines " in *" $1 "*) return 0 ;; esac
    return 1
}

measure() {
    engine=$1 version=$2 revision=$3 runtime=$4 request_model=$5 start=$6
    shift 6
    wanted "$engine" || return 0
    "$tool" compare run --engine "$engine" --engine-version "$version" --revision "$revision" \
        --runtime "$runtime" --gpu "none (CPU only)" --start "$start" "$@" \
        --request-model "$request_model" --model "$label" --model-sha256 "$sha256" \
        --quantisation "$quantisation" --threads "$threads" --context "$context" \
        --at-once "$at_once" --out "$out" --log "$work/$engine.log" --passes "$passes"
    sleep 20
}

anet_revision=$(git -C "$root" rev-parse --short HEAD)
measure anet "0.1.0" "$anet_revision" "llama.cpp as pinned by llama-cpp-2 0.1.154" test-model \
    "TEST_MODEL=$model_file exec $tool compare serve-anet --socket-file $work/anet.socket --ready-marker $work/anet.ready --threads $threads --at-once $at_once --context $context" \
    --target-file "$work/anet.socket" --ready-marker "$work/anet.ready"

llama_server=$root/vendor/llama.cpp/build-compare/bin/llama-server
llama_revision=$(git -C "$root/vendor/llama.cpp" rev-parse --short HEAD)
measure llama-server "build of $llama_revision" "$llama_revision" "llama.cpp $llama_revision" "$label" \
    "exec $llama_server -m $model_file --host 127.0.0.1 --port 18081 -ngl 0 -t $threads -tb $threads -c $all_slots_context -np $at_once --no-webui" \
    --target tcp:127.0.0.1:18081

# anet computes at the operating system's background priority so that it
# never slows the product it runs beside (specs/0004). This row puts
# llama-server at the same priority, to show how much of a gap is that.
measure llama-server-background "build of $llama_revision" "$llama_revision" "llama.cpp $llama_revision" "$label" \
    "exec taskpolicy -b $llama_server -m $model_file --host 127.0.0.1 --port 18084 -ngl 0 -t $threads -tb $threads -c $all_slots_context -np $at_once --no-webui" \
    --target tcp:127.0.0.1:18084

ik_server=$root/vendor/ik_llama.cpp/build-compare/bin/llama-server
ik_revision=$(git -C "$root/vendor/ik_llama.cpp" rev-parse --short HEAD)
measure ik_llama.cpp "build of $ik_revision" "$ik_revision" "its own fork of llama.cpp" "$label" \
    "exec $ik_server -m $model_file --host 127.0.0.1 --port 18082 -ngl 0 -t $threads -tb $threads -c $all_slots_context -np $at_once" \
    --target tcp:127.0.0.1:18082

# Ollama serves a model by name, so a model is made on the same weights
# with the same threads and context and no GPU layers.
ollama_model=compare-$label
if wanted ollama; then
ollama_environment="OLLAMA_HOST=127.0.0.1:18083 OLLAMA_NUM_PARALLEL=$at_once OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=60m"
printf 'FROM %s\nPARAMETER num_gpu 0\nPARAMETER num_thread %s\nPARAMETER num_ctx %s\n' \
    "$ollama_base" "$threads" "$context" > "$work/Modelfile"
env $ollama_environment ollama serve > "$work/ollama-create.log" 2>&1 &
create_server=$!
sleep 3
OLLAMA_HOST=127.0.0.1:18083 ollama create "$ollama_model" -f "$work/Modelfile"
kill "$create_server"
wait "$create_server" 2>/dev/null || true
ollama_version=$(ollama --version | sed 's/.*is //')
measure ollama "$ollama_version" "release $ollama_version" "its own runner" "$ollama_model" \
    "exec env $ollama_environment ollama serve" \
    --target tcp:127.0.0.1:18083
env $ollama_environment ollama serve > "$work/ollama-remove.log" 2>&1 &
remove_server=$!
sleep 3
OLLAMA_HOST=127.0.0.1:18083 ollama rm "$ollama_model"
kill "$remove_server"
wait "$remove_server" 2>/dev/null || true
fi

"$tool" compare table "$out"
echo "engine logs: $work"
