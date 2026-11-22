// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anet_lm/omni/talker.hpp"
#include "anet_lm/visual_language/pipeline.hpp"

namespace ov::anet_lm {

/**
 * @brief Omni-specific decoded results including speech outputs.
 *
 * Extends VLMDecodedResults with a TalkerResults that holds speech waveforms and perf metrics.
 *
 * @note This is a preview API and is subject to change.
 */
class ANET_LM_EXPORTS OmniDecodedResults : public VLMDecodedResults {
public:
    /// Talker-side result: speech waveforms + perf metrics.
    /// `speech_result.waveforms` is empty when speech generation was not requested.
    TalkerResults speech_result;
};

}  // namespace ov::anet_lm
