/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file inference_manager.hpp
 * @brief Implementation for genai inference manager
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_GENAI_INFERENCE_MANAGER_HPP_
#define _ANET_ACCEL_ANET_ACCEL_GENAI_INFERENCE_MANAGER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/infer_model.hpp"
#include "common/status_event.hpp"
#include <unordered_set>


namespace anet_accel_rt
{
namespace genai
{

const auto INFERENCE_TIMEOUT = std::chrono::seconds(15); // TODO Consider changing this timeout

class InferenceManager
{
public:
    static Expected<std::unique_ptr<InferenceManager>> create(std::shared_ptr<anet_accel_rt::VDevice> vdevice,
        Hef hef, const std::string &model_name="");
    InferenceManager(std::shared_ptr<anet_accel_rt::VDevice> vdevice, std::shared_ptr<InferModel> model);

    virtual ~InferenceManager() = default;

    virtual anet_accel_status generate(const std::map<std::string, MemoryView> &inputs, const std::map<std::string, MemoryView> &outputs);
    anet_accel_status generate();
    Expected<AsyncInferJob> generate_async();
    Expected<AsyncInferJob> generate_async(MemoryView input, MemoryView output);
    anet_accel_status generate(MemoryView input, MemoryView output);
    anet_accel_status set_input_buffer(MemoryView buffer, const std::string &name);
    anet_accel_status set_output_buffer(MemoryView buffer, const std::string &name);

    // Will return error if model has more the one input or output
    anet_accel_status set_input_buffer(MemoryView buffer);
    anet_accel_status set_output_buffer(MemoryView buffer);

    virtual Expected<std::pair<std::map<std::string, BufferPtr>, std::map<std::string, BufferPtr>>> allocate_buffers(const std::unordered_set<std::string> &layers_not_to_allocate = {});
    Expected<std::map<std::string, BufferPtr>> allocate_input_buffers(const std::unordered_set<std::string> &layers_not_to_allocate = {});
    Expected<std::map<std::string, BufferPtr>> allocate_output_buffers(const std::unordered_set<std::string> &layers_not_to_allocate = {});

    anet_accel_status configure();
    void set_ccws_ready_event(StatusEventPtr ccws_ready_event);
    anet_accel_status update_cache_offset(int32_t offset_delta_entries);
    anet_accel_status init_cache(uint32_t read_offset);

    Expected<std::unordered_map<uint32_t, BufferPtr>> get_cache_buffers();
    anet_accel_status update_cache_buffer(uint32_t cache_id, MemoryView buffer);

    const Hef &get_hef() const;
    std::map<std::string, size_t> get_inputs_frame_size() const;
    std::shared_ptr<InferModel> get_model();
    ConfiguredInferModel& get_configured_model();

protected:
    std::shared_ptr<anet_accel_rt::VDevice> m_vdevice;
    std::shared_ptr<InferModel> m_model;
    ConfiguredInferModel m_configured_model;
    ConfiguredInferModel::Bindings m_bindings;
};

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_GENAI_INFERENCE_MANAGER_HPP_ */
