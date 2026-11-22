// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>

#include <openvino/runtime/properties.hpp>

#include "anet_lm/scheduler_config.hpp"
#include "anet_lm/generation_config.hpp"
#include "anet_lm/tokenizer.hpp"

namespace ov {
class Model;

namespace anet_lm {
class InputsEmbedder;

struct ModelDesc {
    std::shared_ptr<ov::Model> model = nullptr;
    ov::anet_lm::Tokenizer tokenizer;
    std::shared_ptr<ov::anet_lm::InputsEmbedder> inputs_embedder;
    std::string device;
    ov::AnyMap properties;
    ov::anet_lm::SchedulerConfig scheduler_config;
    ov::anet_lm::GenerationConfig generation_config;

    ModelDesc(const std::shared_ptr<ov::Model>& model,
              const ov::anet_lm::Tokenizer& tokenizer,
              const std::string& device = {},
              const ov::AnyMap& properties = {},
              const ov::anet_lm::SchedulerConfig& scheduler_config = {},
              const ov::anet_lm::GenerationConfig& generation_config = {})
        : model(model),
          tokenizer(tokenizer),
          device(device),
          properties(properties),
          scheduler_config(scheduler_config),
          generation_config(generation_config) {}

    ModelDesc(const std::shared_ptr<ov::Model>& model,
              const ov::anet_lm::Tokenizer& tokenizer,
              std::shared_ptr<ov::anet_lm::InputsEmbedder> inputs_embedder,
              const std::string& device = {},
              const ov::AnyMap& properties = {},
              const ov::anet_lm::SchedulerConfig& scheduler_config = {},
              const ov::anet_lm::GenerationConfig& generation_config = {})
        : model(model),
          tokenizer(tokenizer),
          inputs_embedder(std::move(inputs_embedder)),
          device(device),
          properties(properties),
          scheduler_config(scheduler_config),
          generation_config(generation_config) {}

    ModelDesc() = default;
};

ov::anet_lm::ModelDesc get_draft_model_from_config(const ov::AnyMap& config);

ov::anet_lm::ModelDesc extract_draft_model_from_config(ov::AnyMap& config);

}  // namespace anet_lm
}  // namespace ov
