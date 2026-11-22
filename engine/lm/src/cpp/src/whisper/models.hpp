// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/runtime/core.hpp>

namespace ov {
namespace anet_lm {

struct WhisperInitializedModels {
    ov::InferRequest encoder;
    ov::InferRequest decoder;
    ov::InferRequest decoder_with_past;
};
}  // namespace anet_lm
}  // namespace ov
