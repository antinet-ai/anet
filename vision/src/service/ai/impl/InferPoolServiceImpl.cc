// InferPoolServiceImpl — Unified inference pool service implementation — merges the

#include "service/ai/impl/InferPoolServiceImpl.h"

// Include concrete Unify headers — required for template instantiation of
// InstancePool<T,PTR>::CreateTask / GetInst (they call make_shared<T>).
#include "infer/AiDetectorUnify.h"
#include "infer/AiLandmarkerUnify.h"
#include "infer/AiRecognizerUnify.h"

namespace anet::vision::service {

anet::vision::RecognizerPoolPtr InferPoolServiceImpl::GetRecognizerPool(const std::string& alg_code) {
    std::lock_guard<std::mutex> lock(recognizer_mtx_);
    auto& pool = recognizer_pools_[alg_code];
    if (!pool) {
        pool = std::make_shared<anet::vision::RecognizerPool>(alg_code);
    }
    return pool;
}

anet::vision::LandmarkPoolPtr InferPoolServiceImpl::GetLandmarkPool(const std::string& alg_code) {
    std::lock_guard<std::mutex> lock(landmark_mtx_);
    auto& pool = landmark_pools_[alg_code];
    if (!pool) {
        pool = std::make_shared<anet::vision::LandmarkPool>(alg_code);
    }
    return pool;
}

anet::vision::DetectorPoolPtr InferPoolServiceImpl::GetDetectPool(const std::string& alg_code) {
    std::lock_guard<std::mutex> lock(detect_mtx_);
    auto& pool = detect_pools_[alg_code];
    if (!pool) {
        pool = std::make_shared<anet::vision::DetectorPool>(alg_code);
    }
    return pool;
}

}  // namespace anet::vision::service
