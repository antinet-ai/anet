#include "include/vlm_pipeline/finish_chat_worker.hpp"

VLMFinishChatWorker::VLMFinishChatWorker(Function& callback, std::shared_ptr<ov::anet_lm::VLMPipeline>& pipe)
    : AsyncWorker(callback),
      pipe(pipe) {};

void VLMFinishChatWorker::Execute() {
    this->pipe->finish_chat();
};

void VLMFinishChatWorker::OnOK() {
    Callback().Call({Env().Null()});
};
