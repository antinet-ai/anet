/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file llm_inference_manager.hpp
 * @brief Implementation for LLM inference manager
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_GENAI_LLM_INFERENCE_MANAGER_HPP_
#define _ANET_ACCEL_ANET_ACCEL_GENAI_LLM_INFERENCE_MANAGER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/infer_model.hpp"
#include "inference_manager.hpp"


namespace anet_accel_rt
{
namespace genai
{


class LLMInferenceManager : public InferenceManager
{
public:
    static Expected<std::unique_ptr<InferenceManager>> create(std::shared_ptr<anet_accel_rt::VDevice> vdevice,
        Hef hef, const std::string &model_name_suffix);
    LLMInferenceManager(std::shared_ptr<anet_accel_rt::VDevice> vdevice, std::shared_ptr<InferModel> model);

    virtual ~LLMInferenceManager() = default;

    virtual anet_accel_status generate(const std::map<std::string, MemoryView> &inputs, const std::map<std::string, MemoryView> &outputs) override;
    virtual Expected<std::pair<std::map<std::string, BufferPtr>, std::map<std::string, BufferPtr>>> allocate_buffers(const std::unordered_set<std::string> &layers_not_to_allocate = {}) override;
};

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_GENAI_LLM_INFERENCE_MANAGER_HPP_ */
