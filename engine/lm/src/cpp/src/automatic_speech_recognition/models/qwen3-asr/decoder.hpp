// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/runtime/core.hpp>

#include "anet_lm/automatic_speech_recognition/generation_config.hpp"
#include "anet_lm/automatic_speech_recognition/perf_metrics.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/streamer_base.hpp"
#include "sampling/sampler.hpp"

namespace ov::anet_lm {

class Qwen3ASRDecoder {
public:
    Qwen3ASRDecoder(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties);

    EncodedResults generate(const ov::Tensor& input_ids,
                            const ov::Tensor& encoder_hidden_state,
                            const ASRGenerationConfig& config,
                            RawPerfMetrics& raw_metrics,
                            ASRRawPerfMetrics& asr_raw_metrics,
                            const std::shared_ptr<StreamerBase>& streamer_ptr = nullptr);

    void set_seed(size_t seed);

private:
    InferRequest m_request;
    Sampler m_sampler;
};

}  // namespace ov::anet_lm
