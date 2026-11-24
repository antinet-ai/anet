#pragma once

#include <napi.h>

#include "anet_lm/llm_pipeline.hpp"

using namespace Napi;

class FinishChatWorker : public AsyncWorker {
public:
    FinishChatWorker(Function& callback, std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe);
    virtual ~FinishChatWorker() {}

    void Execute() override;
    void OnOK() override;

private:
    std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe;
};
