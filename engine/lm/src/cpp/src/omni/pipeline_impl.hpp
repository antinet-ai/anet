// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "anet_lm/chat_history.hpp"
#include "anet_lm/omni/pipeline.hpp"
#include "anet_lm/omni/speech_streamer_base.hpp"
#include "anet_lm/omni/talker.hpp"
#include "anet_lm/omni/talker_speech_config.hpp"
#include "anet_lm/streamer_base.hpp"
#include "omni/talker_speech_config_utils.hpp"
#include "anet_lm/visual_language/pipeline.hpp"
#include "anet_lm/visual_language/video_metadata.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::anet_lm {

/// @brief Implementation backing OmniPipeline. Holds a VLMPipelineBase (text-side) and a
/// TalkerBase (speech-side). Speech is gated per-call via OmniTalkerSpeechConfig::return_audio.
class OmniPipeline::OmniPipelineImpl {
public:
    OmniPipelineImpl(const std::shared_ptr<VLMPipelineBase>& vlm,
                     const std::shared_ptr<TalkerBase>& talker);

    OmniDecodedResults generate(const std::string& prompt,
                                const std::vector<ov::Tensor>& images,
                                const std::vector<ov::Tensor>& videos,
                                const std::vector<VideoMetadata>& videos_metadata,
                                const std::vector<ov::Tensor>& audios,
                                const GenerationConfig& text_config,
                                const OmniTalkerSpeechConfig& talker_speech_config,
                                const StreamerVariant& streamer,
                                const OmniSpeechStreamerVariant& speech_streamer);

    OmniDecodedResults generate(const ChatHistory& history,
                                const std::vector<ov::Tensor>& images,
                                const std::vector<ov::Tensor>& videos,
                                const std::vector<VideoMetadata>& videos_metadata,
                                const std::vector<ov::Tensor>& audios,
                                const GenerationConfig& text_config,
                                const OmniTalkerSpeechConfig& talker_speech_config,
                                const StreamerVariant& streamer,
                                const OmniSpeechStreamerVariant& speech_streamer);

    /// @brief Return the VLM's loaded GenerationConfig (parsed from generation_config.json).
    /// Used as the default text_config when callers don't pass one explicitly.
    GenerationConfig get_text_generation_config() const {
        return m_vlm->get_generation_config();
    }

    OmniTalkerSpeechConfig get_talker_speech_config() const {
        return m_default_talker_speech_config;
    }

    std::shared_ptr<VLMPipelineBase> get_vlm() const {
        return m_vlm;
    }

    std::shared_ptr<TalkerBase> get_talker() const {
        return m_talker;
    }

private:
    /// @brief Reject non-Omni-capable models early, before any inference work.
    void assert_omni_capable() const;

    std::shared_ptr<VLMPipelineBase> m_vlm;
    std::shared_ptr<TalkerBase> m_talker;
    OmniTalkerSpeechConfig m_default_talker_speech_config;
};

}  // namespace ov::anet_lm
