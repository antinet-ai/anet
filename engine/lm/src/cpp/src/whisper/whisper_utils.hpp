// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <string>

#include <openvino/openvino.hpp>

#include "anet_lm/perf_metrics.hpp"
#include "anet_lm/whisper_pipeline.hpp"

namespace ov {
namespace anet_lm {
namespace utils {

void infer_with_perf_metrics(ov::InferRequest& request,
                             ov::anet_lm::RawPerfMetrics& raw_metrics,
                             std::vector<ov::anet_lm::MicroSeconds>& extra_durations);

void filter_non_segment_metrics(ov::anet_lm::RawPerfMetrics& raw_metrics,
                                size_t offset,
                                std::vector<std::pair<size_t, size_t>>& ranges);

void filter_non_segment_metrics(ov::anet_lm::RawPerfMetrics& raw_metrics,
                                ov::anet_lm::WhisperRawPerfMetrics& whisper_raw_metrics,
                                size_t offset,
                                std::vector<std::pair<size_t, size_t>>& ranges);

int64_t argmax(const ov::Tensor& logits, const size_t batch_idx);

ov::anet_lm::WhisperGenerationConfig prepare_per_generate_config(
    const ov::anet_lm::WhisperGenerationConfig& base_config,
    const ov::anet_lm::OptionalWhisperGenerationConfig& per_generate_config);

std::string find_language_by_token_id(const std::map<std::string, int64_t>& lang_to_id, int64_t token_id);

// Resolve a Whisper language token id from a plain code ("en") or a wrapped
// token ("<|en|>"). Plain codes are normalized to the wrapped form used by
// lang_to_id. Throws if the normalized key is not present.
int64_t get_or_throw_token_id_by_language(const std::map<std::string, int64_t>& lang_to_id,
                                          const std::string& language);

// "<|en|>" -> "en"
std::string to_unescaped_language(const std::string& language);

}  // namespace utils
}  // namespace anet_lm
}  // namespace ov
