// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <map>
#include <string>
#include <vector>

#include "anet_lm/perf_metrics.hpp"
#include "anet_lm/visibility.hpp"

namespace ov::anet_lm {

struct ANET_LM_EXPORTS SpeechGenerationPerfMetrics : public PerfMetrics {
    size_t num_generated_samples = 0;

    void evaluate_statistics(std::optional<TimePoint> start_time = std::nullopt) override;
};
}  // namespace ov::anet_lm
