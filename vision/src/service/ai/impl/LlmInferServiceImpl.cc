// LlmInferServiceImpl — LLM inference service implementation — wraps the Qwen3VL model

#include "service/ai/impl/LlmInferServiceImpl.h"
#include "util/HandedModels.h"

#include <fstream>

#include "service/ai/impl/VisualDecisionProtocol.h"
#include "service/detail/ServiceRegistry.h"
#include "service/model/IModelPathMapping.h"
#include "service/system/IAppInfoService.h"
#include "util/Log.h"

static constexpr const char* kTag = "LlmInferService ";

namespace anet::vision::service {

bool LlmInferServiceImpl::EnsureInit(const std::string& atomic_code) {
#if (defined(ANET_VISION_NN_USE_HOST_BACKEND) && !defined(ANET_VISION_NN_USE_RKNN_BACKEND)) ||                           \
    (defined(ANET_VISION_NN_USE_RKNN_BACKEND) && !defined(ANET_VISION_NN_USE_RKLLM_BACKEND))
    // LLM inference (Qwen3VL/Qwen3.5) is not supported on x86 platform
    LOG_WARN("{}EnsureInit: LLM inference is not supported on x86 platform (atomicCode: {})", kTag,
             atomic_code);
    return false;
#else
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);

    // Already initialized
    if (inst_) {
        if (atomic_code_ != atomic_code)
            LOG_WARN("{}Bound model {} conflicts with loaded model {}", kTag, atomic_code, atomic_code_);
        return atomic_code_ == atomic_code;
    }

    // Failed attempts must not poison this shared service. A later task may
    // select another model, or retry a model after its resources are repaired.
    if (atomic_code.empty()) {
        LOG_WARN("{}EnsureInit: atomicCode is empty", kTag);
        return false;
    }

    std::string cfg_path, model_path;
    if (!ServiceRegistry::Instance().Get<IModelPathMapping>().GetModelCfg(atomic_code, cfg_path,
                                                                          model_path)) {
        LOG_WARN("{}EnsureInit: GetModelCfg failed for {}", kTag, atomic_code);
        return false;
    }

    // The tokenizer is a file handed with the model (specs/0041, VMF-5).
    const std::string tokenizer_path = util::HandedModels::SiblingPath(model_path, "tokenizer.json");
    if (tokenizer_path.empty()) {
        LOG_WARN("{}EnsureInit: tokenizer.json was not handed with model {}", kTag, atomic_code);
        return false;
    }

    LOG_INFO("{}EnsureInit: atomicCode:{} cfgPath:{} modelPath:{} tokenizerPath:{}", kTag, atomic_code,
             cfg_path, model_path, tokenizer_path);

    auto inst = std::make_shared<anet::vision::Qwen3VLUnify>(atomic_code, cfg_path, model_path, tokenizer_path);
    auto ret  = inst->Init();
    if (ret != anet::vision::util::ErrorEnum::Success) {
        LOG_WARN("{}EnsureInit: Init failed, error:{}", kTag, static_cast<int>(ret));
        return false;
    }

    native_identity_.clear();
    try {
        std::ifstream config(cfg_path);
        const auto info = nlohmann::json::parse(config);
        if (info.value("model_type", "") == "laya_v") {
            const auto assets = util::HandedModels::SiblingPath(model_path, "native-assets.json");
            std::ifstream manifest(assets, std::ios::binary);
            if (assets.empty() || !manifest)
                return false;
            const std::string bytes((std::istreambuf_iterator<char>(manifest)), {});
            native_identity_ = visual::Sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
        }
    } catch (const std::exception& e) {
        LOG_WARN("{}Cannot read model identity: {}", kTag, e.what());
        return false;
    }
    inst_        = inst;
    atomic_code_ = atomic_code;
    LOG_INFO("{}EnsureInit: Qwen3VL shared instance created. AtomicCode:{}", kTag, atomic_code);
    return true;
#endif
}

bool LlmInferServiceImpl::IsInitialized() const {
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    return inst_ != nullptr;
}

anet::vision::util::ErrorEnum LlmInferServiceImpl::Generate(const std::vector<VideoFramePtr>& images,
                                                     const std::vector<std::string>& prompts,
                                                     const anet::vision::Qwen3VLGenerationParam& gen_param,
                                                     std::vector<anet::vision::Qwen3VLResult>& results) {
    // Lock ordering: infer_mtx_ first, then lifecycle_mtx_.
    // This ensures Reset() (which also locks infer_mtx_ first) cannot destroy the
    // model instance while inference is in progress. By holding infer_mtx_ across
    // the entire call, we no longer need to copy the shared_ptr — the instance
    // is guaranteed to stay alive.
    std::lock_guard<std::mutex> infer_lk(infer_mtx_);
    anet::vision::Qwen3VLUnify* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(lifecycle_mtx_);
        raw = inst_.get();
    }
    if (!raw) {
        LOG_WARN("{}Generate: instance not initialized", kTag);
        return anet::vision::util::ErrorEnum::NotInit;
    }
    return raw->Generate(images, prompts, gen_param, results);
}

anet::vision::util::ErrorEnum LlmInferServiceImpl::GetMaxBatchSize(size_t& value) const {
    // Same lock ordering as Generate() for consistency.
    std::lock_guard<std::mutex> infer_lk(infer_mtx_);
    anet::vision::Qwen3VLUnify* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(lifecycle_mtx_);
        raw = inst_.get();
    }
    if (!raw) {
        LOG_WARN("{}GetMaxBatchSize: instance not initialized", kTag);
        return anet::vision::util::ErrorEnum::NotInit;
    }
    return raw->GetMaxBatchSize(&value);
}

bool LlmInferServiceImpl::PrepareText(const std::string& atomicCode, const std::string& input,
                                      std::string& output, std::string& modelIdentity) {
    if (!EnsureInit(atomicCode))
        return false;
    std::lock_guard<std::mutex> infer(infer_mtx_);
    std::lock_guard<std::mutex> lifecycle(lifecycle_mtx_);
    if (!inst_ || atomic_code_ != atomicCode || native_identity_.empty())
        return false;
    if (inst_->PrepareText(input, output) != anet::vision::util::ErrorEnum::Success)
        return false;
    modelIdentity = native_identity_;
    return true;
}

anet::vision::util::ErrorEnum LlmInferServiceImpl::GenerateBound(const std::string& atomicCode,
                                                          const std::string& modelIdentity,
                                                          const std::vector<VideoFramePtr>& images,
                                                          const std::vector<std::string>& prompts,
                                                          std::vector<anet::vision::Qwen3VLResult>& results) {
    std::lock_guard<std::mutex> infer(infer_mtx_);
    std::lock_guard<std::mutex> lifecycle(lifecycle_mtx_);
    if (!inst_ || atomic_code_ != atomicCode || native_identity_ != modelIdentity || modelIdentity.empty())
        return anet::vision::util::ErrorEnum::NotInit;
    return inst_->Generate(images, prompts, {}, results);
}

void LlmInferServiceImpl::Reset() {
    // Lock ordering: infer_mtx_ first, then lifecycle_mtx_.
    // Acquiring infer_mtx_ guarantees that any in-flight Generate() call has
    // completed before we destroy the model instance. This prevents the
    // shared_ptr copy race where Generate() held a copy that delayed
    // destruction past the Reset() call.
    std::lock_guard<std::mutex> infer_lk(infer_mtx_);
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    if (inst_) {
        LOG_INFO("{}Reset: releasing Qwen3VL shared instance. use_count:{}", kTag, inst_.use_count());
        inst_.reset();
    }
    atomic_code_.clear();
    native_identity_.clear();
    LOG_INFO("{}Reset: done, ready for re-initialization", kTag);
}

void LlmInferServiceImpl::NotifyWorkerStart() {
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    const auto count = active_worker_count_.fetch_add(1) + 1;
    LOG_INFO("{}NotifyWorkerStart: active model users: {}", kTag, count);
}

void LlmInferServiceImpl::NotifyWorkerStop() {
    // Release and a concurrent acquire/init share the lifecycle lock. Avoid
    // resetting a model just acquired by another task after the count hit zero.
    std::lock_guard<std::mutex> infer(infer_mtx_);
    std::lock_guard<std::mutex> lifecycle(lifecycle_mtx_);
    const auto count = active_worker_count_.load();
    if (count <= 0) {
        LOG_ERRO("{}Unbalanced model release", kTag);
        return;
    }
    active_worker_count_.store(count - 1);
    if (count == 1) {
        inst_.reset();
        atomic_code_.clear();
        native_identity_.clear();
        LOG_INFO("{}Last model user stopped; released local VLM", kTag);
    }
}

}  // namespace anet::vision::service
