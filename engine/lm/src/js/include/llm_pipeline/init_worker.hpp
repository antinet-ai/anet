#pragma once

#include <atomic>
#include <filesystem>
#include <napi.h>

#include "anet_lm/llm_pipeline.hpp"

using namespace Napi;

class InitWorker : public AsyncWorker {
public:
    InitWorker(Function& callback,
               std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe,
               std::shared_ptr<std::atomic<bool>> is_initializing,
               std::filesystem::path model_path,
               std::string device,
               ov::AnyMap properties);
    virtual ~InitWorker() {}

    void Execute() override;
    void OnOK() override;
    void OnError(const Error& e) override;

private:
    std::shared_ptr<ov::anet_lm::LLMPipeline>& pipe;
    std::shared_ptr<std::atomic<bool>> is_initializing;
    std::filesystem::path model_path;
    std::string device;
    ov::AnyMap properties;
};
