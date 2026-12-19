#include "include/vlm_pipeline/start_chat_worker.hpp"

VLMStartChatWorker::VLMStartChatWorker(Function& callback,
                                       std::shared_ptr<ov::anet_lm::VLMPipeline>& pipe,
                                       std::string system_message)
    : AsyncWorker(callback),
      pipe(pipe),
      system_message(system_message) {};

void VLMStartChatWorker::Execute() {
    this->pipe->start_chat(this->system_message);
};

void VLMStartChatWorker::OnOK() {
    Callback().Call({Env().Null()});
};
