// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/openvino.hpp>

#include "anet_lm/whisper_generation_config.hpp"

namespace ov {
namespace anet_lm {

void do_suppress_tokens(ov::Tensor& logits, const size_t batch_idx, const std::vector<int64_t>& suppress_tokens);

void process_whisper_timestamp_logits(ov::Tensor& logits,
                                      const size_t batch_idx,
                                      const ov::anet_lm::WhisperGenerationConfig& config,
                                      const std::vector<int64_t>& generated_tokens,
                                      bool initial_step = false);

}  // namespace anet_lm
}  // namespace ov
