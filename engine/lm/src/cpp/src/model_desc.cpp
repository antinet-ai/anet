// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "model_desc.hpp"
#include "utils.hpp"

namespace ov {
namespace anet_lm {
ov::anet_lm::ModelDesc get_draft_model_from_config(const ov::AnyMap& config) {
    ov::anet_lm::ModelDesc draft_model;
    if (config.find(utils::DRAFT_MODEL_ARG_NAME) != config.end()) {
        draft_model = config.at(utils::DRAFT_MODEL_ARG_NAME).as<ov::anet_lm::ModelDesc>();
    }
    return draft_model;
}

ov::anet_lm::ModelDesc extract_draft_model_from_config(ov::AnyMap& config) {
    ov::anet_lm::ModelDesc draft_model;
    if (config.find(ov::anet_lm::utils::DRAFT_MODEL_ARG_NAME) != config.end()) {
        draft_model = config.at(ov::anet_lm::utils::DRAFT_MODEL_ARG_NAME).as<ov::anet_lm::ModelDesc>();
        config.erase(ov::anet_lm::utils::DRAFT_MODEL_ARG_NAME);
    }
    return draft_model;
}
}  // namespace anet_lm
}  // namespace ov
