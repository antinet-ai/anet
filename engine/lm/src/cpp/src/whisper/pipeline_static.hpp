// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>

#include "anet_lm/streamer_base.hpp"
#include "anet_lm/tokenizer.hpp"
#include "anet_lm/whisper_pipeline.hpp"
#include "whisper/models.hpp"
#include "whisper/pipeline_base.hpp"
#include "sampling/sampler.hpp"

namespace ov {
namespace anet_lm {

class WhisperPipeline::StaticWhisperPipeline : public WhisperPipeline::WhisperPipelineImplBase {
public:
    StaticWhisperPipeline(const std::filesystem::path& model_path, const ov::AnyMap& properties);

    WhisperDecodedResults generate(const RawSpeechInput& raw_speech_input,
                                   OptionalWhisperGenerationConfig generation_config,
                                   const std::shared_ptr<StreamerBase> streamer) override;

private:
    WhisperInitializedModels m_models;
    Sampler m_sampler;
};

}  // namespace anet_lm
}  // namespace ov
