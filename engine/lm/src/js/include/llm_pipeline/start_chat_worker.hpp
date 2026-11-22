// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <napi.h>

#include "anet_lm/llm_pipeline.hpp"

using namespace Napi;

class StartChatWorker : public AsyncWorker {
public:
    StartChatWorker(Function& callback, std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe, std::string system_message);
    virtual ~StartChatWorker() {}

    void Execute() override;
    void OnOK() override;

private:
    std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe;
    std::string system_message;
};
