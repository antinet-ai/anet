// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/openvino.hpp>

#include "context_tokens.hpp"
#include "models/decoder.hpp"
#include "anet_lm/tokenizer.hpp"
#include "anet_lm/whisper_generation_config.hpp"
#include "anet_lm/whisper_pipeline.hpp"
#include "sampling/sampler.hpp"
#include "whisper/config.hpp"
#include "whisper/feature_extractor.hpp"
#include "whisper/models.hpp"

namespace ov {
namespace anet_lm {

struct Segment {
    float m_start;
    float m_end;
    std::vector<int64_t> m_tokens;
};

struct SotTokensResult {
    std::vector<int64_t> tokens;
    std::string language;  // language string, e.g. "en"
};

struct WhisperGenerateResult {
    std::vector<int64_t> output_tokens;
    std::string language;
    std::optional<std::vector<Segment>> segments = std::nullopt;
    std::optional<std::vector<WhisperWordTiming>> words = std::nullopt;
    WhisperPerfMetrics perf_metrics;
};

WhisperGenerateResult whisper_generate(const ov::anet_lm::WhisperGenerationConfig& config,
                                       const ov::anet_lm::WhisperConfig& model_config,
                                       const WhisperContextTokens& context_tokens,
                                       const RawSpeechInput& raw_speech,
                                       ov::InferRequest& encoder,
                                       std::shared_ptr<WhisperDecoder> decoder,
                                       WhisperFeatureExtractor& feature_extractor,
                                       const std::shared_ptr<StreamerBase> streamer,
                                       Sampler& sampler,
                                       Tokenizer& tokenizer);

}  // namespace anet_lm
}  // namespace ov
