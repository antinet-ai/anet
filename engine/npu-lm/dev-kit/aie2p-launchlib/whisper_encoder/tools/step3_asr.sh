#!/bin/bash
#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
#
# step3_asr.sh VARIANT [TIER] -- step 3: AnetNpuLm's ASR test suite (npu_test,
# `anet_npu_lm serve -a 1`: Whisper alone on the NPU) on one AnetNpuLm install, the
# FLEURS set of TIER (default full: 84 clips). Run from whisper_encoder.
#
#   stock    build/rt/stock: a AnetNpuLm portable install (XRT) as shipped
#   tree     build/rt/tree: the same, with this tree's libwhisper_npu.so and
#            Whisper xclbins (build/xroot); the switch off
#   switch   build/rt/tree with ANET_NPU_LM_WHISPER_SWITCH_DIR=build/switch
#
# Needs ANET_NPU_LM_TEST_DIR (AnetNpuLm's .github/script, which holds npu_test) and
# ANET_NPU_LM_MODEL_PATH (a model folder with Whisper-V3-Turbo-NPU2). Output:
# build/step3/VARIANT/ (results.json, summary.md, server logs), or
# build/step3/$STEP3_NAME/.

set -eu
variant=$1 tier=${2:-full}
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${ANET_NPU_LM_TEST_DIR:?set ANET_NPU_LM_TEST_DIR to AnetNpuLm/.github/script}"
: "${ANET_NPU_LM_MODEL_PATH:?set ANET_NPU_LM_MODEL_PATH to a model folder with Whisper-V3-Turbo-NPU2}"
export ANET_NPU_LM_MODEL_PATH
case $variant in
    stock) rt=$HERE/build/rt/stock ;;
    tree) rt=$HERE/build/rt/tree ;;
    switch) rt=$HERE/build/rt/tree; export ANET_NPU_LM_WHISPER_SWITCH_DIR=$HERE/build/switch ;;
    *) echo "unknown variant $variant" >&2; exit 2 ;;
esac
out=$HERE/build/step3/${STEP3_NAME:-$variant}
mkdir -p "$out"
cd "$ANET_NPU_LM_TEST_DIR"
python3 -m npu_test --anet_npu_lm-bin "$rt/anet_npu_lm" --label "step3-$variant" --tier "$tier" --suites asr \
    --models whisper-v3:turbo --output-dir "$out"
