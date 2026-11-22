/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file serializer.hpp
 * @brief AnetAccelRT-GenAI protocol serialization
 **/

#ifndef _ANET_ACCEL_SERIALIZER_HPP_
#define _ANET_ACCEL_SERIALIZER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/expected.hpp"
#include "common/utils.hpp"

#include "anet_accel/genai/llm/llm.hpp"

#include "genai_rpc.hpp"

namespace anet_accel_rt
{
namespace genai
{

// TODO: HRT-15919 - Text2Image Serialization
#pragma pack(push, 1)
typedef struct {
    uint32_t steps_count;
    uint32_t samples_count;
    float32_t guidance_scale;
    uint32_t seed;
} text2image_generator_params_t;

typedef struct {
    bool has_negative_prompt;
    bool has_ip_adapter;
} text2image_generation_info_t;
#pragma pack(pop)

struct LLMCreateSerializer
{
    LLMCreateSerializer() = delete;

    static Expected<Buffer> serialize_request(const anet_accel_vdevice_params_t &vdevice_params, const LLMParams &llm_params);
    static Expected<std::tuple<std::string, bool, std::string>> deserialize_request(const MemoryView &serialized_request); // string - lora_name, bool - model_is_builtin

    static Expected<Buffer> serialize_reply(anet_accel_status status);
    static anet_accel_status deserialize_reply(const MemoryView &serialized_reply);
};

struct LLMGetDefaultGeneratorParamsSerializer
{
    LLMGetDefaultGeneratorParamsSerializer() = delete;

    static Expected<Buffer> serialize_request();
    static anet_accel_status deserialize_request(const MemoryView &serialized_request);

    static Expected<Buffer> serialize_reply(const LLMGeneratorParams &default_generator_params, anet_accel_status status);
    static Expected<LLMGeneratorParams> deserialize_reply(const MemoryView &serialized_reply);
};

struct LLMGeneratorCreateSerializer
{
    LLMGeneratorCreateSerializer() = delete;

    static Expected<Buffer> serialize_request(const LLMGeneratorParams &params);
    static Expected<LLMGeneratorParams> deserialize_request(const MemoryView &serialized_request);

    static Expected<Buffer> serialize_reply(anet_accel_status status);
    static anet_accel_status deserialize_reply(const MemoryView &serialized_reply);
};

struct LLMGeneratorWriteSerializer
{
    LLMGeneratorWriteSerializer() = delete;

    static Expected<Buffer> serialize_request();
    static anet_accel_status deserialize_request(const MemoryView &serialized_request);

    static Expected<Buffer> serialize_reply(anet_accel_status status);
    static anet_accel_status deserialize_reply(const MemoryView &serialized_reply);
};

struct LLMGeneratorGenerateSerializer
{
    LLMGeneratorGenerateSerializer() = delete;

    static Expected<Buffer> serialize_request();
    static anet_accel_status deserialize_request(const MemoryView &serialized_request);

    static Expected<Buffer> serialize_reply(anet_accel_status status);
    static anet_accel_status deserialize_reply(const MemoryView &serialized_reply);
};

struct LLMGeneratorReadSerializer
{
    LLMGeneratorReadSerializer() = delete;

    static Expected<Buffer> serialize_request();
    static anet_accel_status deserialize_request(const MemoryView &serialized_request);

    static Expected<Buffer> serialize_reply(anet_accel_status status, const std::string &output = "",
        LLMGeneratorCompletion::Status generation_status = LLMGeneratorCompletion::Status::GENERATING);
    static Expected<std::pair<std::string, LLMGeneratorCompletion::Status>> deserialize_reply(const MemoryView &serialized_reply);
};

} /* namespace genai */

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_SERIALIZER_HPP_ */
