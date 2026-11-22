// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <napi.h>

#include "anet_lm/visual_language/pipeline.hpp"

using namespace Napi;

class VLMFinishChatWorker : public AsyncWorker {
public:
    VLMFinishChatWorker(Function& callback, std::shared_ptr<ov::anet_lm::VLMPipeline>& pipe);
    virtual ~VLMFinishChatWorker() {}

    void Execute() override;
    void OnOK() override;

private:
    std::shared_ptr<ov::anet_lm::VLMPipeline>& pipe;
};
