// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "anet_lm/generation_config.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/whisper_pipeline.hpp"
#include "anet_lm/whisper_generation_config.hpp"
#include "anet_lm/visibility.hpp"
#include "anet_lm/visual_language/pipeline.hpp"
#include "anet_lm/chat_history.hpp"
#include "anet_lm/json_container.hpp"

#define GET_PROPERTY_FROM_ARGS_LIST                                                                            \
    std::string property_key = va_arg(args_ptr, char*);                                                        \
    if (property_key == ov::cache_encryption_callbacks.name()) {                                               \
        ov_encryption_callbacks* _value = va_arg(args_ptr, ov_encryption_callbacks*);                          \
        auto encrypt_func = _value->encrypt_func;                                                              \
        auto decrypt_func = _value->decrypt_func;                                                              \
        std::function<std::string(const std::string&)> encrypt_value = [encrypt_func](const std::string& in) { \
            size_t out_size = 0;                                                                               \
            std::string out_str;                                                                               \
            encrypt_func(in.c_str(), in.length(), nullptr, &out_size);                                         \
            if (out_size > 0) {                                                                                \
                std::unique_ptr<char[]> output_ptr = std::make_unique<char[]>(out_size);                       \
                if (output_ptr) {                                                                              \
                    char* output = output_ptr.get();                                                           \
                    encrypt_func(in.c_str(), in.length(), output, &out_size);                                  \
                    out_str.assign(output, out_size);                                                          \
                }                                                                                              \
            }                                                                                                  \
            return out_str;                                                                                    \
        };                                                                                                     \
        std::function<std::string(const std::string&)> decrypt_value = [decrypt_func](const std::string& in) { \
            size_t out_size = 0;                                                                               \
            std::string out_str;                                                                               \
            decrypt_func(in.c_str(), in.length(), nullptr, &out_size);                                         \
            if (out_size > 0) {                                                                                \
                std::unique_ptr<char[]> output_ptr = std::make_unique<char[]>(out_size);                       \
                if (output_ptr) {                                                                              \
                    char* output = output_ptr.get();                                                           \
                    decrypt_func(in.c_str(), in.length(), output, &out_size);                                  \
                    out_str.assign(output, out_size);                                                          \
                }                                                                                              \
            }                                                                                                  \
            return out_str;                                                                                    \
        };                                                                                                     \
        ov::EncryptionCallbacks encryption_callbacks{std::move(encrypt_value), std::move(decrypt_value)};      \
        property[property_key] = encryption_callbacks;                                                         \
    } else {                                                                                                   \
        std::string _value = va_arg(args_ptr, char*);                                                          \
        ov::Any value = _value;                                                                                \
        property[property_key] = value;                                                                        \
    }

/**
 * @struct anet_lm_generation_config_opaque
 * @brief This is an interface of ov::anet_lm::GenerationConfig
 */
struct anet_lm_generation_config_opaque {
    std::shared_ptr<ov::anet_lm::GenerationConfig> object;
};

/**
 * @struct anet_lm_llm_pipeline_opaque
 * @brief This is an interface of ov::anet_lm::LLMPipeline
 */
struct anet_lm_llm_pipeline_opaque {
    std::shared_ptr<ov::anet_lm::LLMPipeline> object;
};
/**
 * @struct anet_lm_perf_metrics_opaque
 * @brief This is an interface of ov::anet_lm::PerfMetrics
 */
struct anet_lm_perf_metrics_opaque {
    std::shared_ptr<ov::anet_lm::PerfMetrics> object;
};
/**
 * @struct anet_lm_decoded_results_opaque
 * @brief This is an interface of ov::anet_lm::DecodedResults
 */
struct anet_lm_decoded_results_opaque {
    std::shared_ptr<ov::anet_lm::DecodedResults> object;
};

/**
 * @struct anet_lm_whisper_decoded_result_chunk_opaque
 * @brief This is an interface of ov::anet_lm::WhisperDecodedResultChunk
 */
struct anet_lm_whisper_decoded_result_chunk_opaque {
    std::shared_ptr<ov::anet_lm::WhisperDecodedResultChunk> object;
};

/**
 * @struct anet_lm_whisper_decoded_results_opaque
 * @brief This is an interface of ov::anet_lm::WhisperDecodedResults
 */
struct anet_lm_whisper_decoded_results_opaque {
    std::shared_ptr<ov::anet_lm::WhisperDecodedResults> object;
};

/**
 * @struct anet_lm_whisper_generation_config_opaque
 * @brief This is an interface of ov::anet_lm::WhisperGenerationConfig
 */
struct anet_lm_whisper_generation_config_opaque {
    std::shared_ptr<ov::anet_lm::WhisperGenerationConfig> object;
};

/**
 * @struct anet_lm_whisper_pipeline_opaque
 * @brief This is an interface of ov::anet_lm::WhisperPipeline
 */
struct anet_lm_whisper_pipeline_opaque {
    std::shared_ptr<ov::anet_lm::WhisperPipeline> object;
};

/**
 * @struct anet_lm_vlm_decoded_results_opaque
 * @brief This is an interface of ov::anet_lm::VLMDecodedResults
 */
struct anet_lm_vlm_decoded_results_opaque {
    std::shared_ptr<ov::anet_lm::VLMDecodedResults> object;
};

/**
 * @struct anet_lm_vlm_pipeline_opaque
 * @brief This is an interface of ov::anet_lm::VLMPipeline
 */
struct anet_lm_vlm_pipeline_opaque {
    std::shared_ptr<ov::anet_lm::VLMPipeline> object;
};

/**
 * @struct anet_lm_chat_history_opaque
 * @brief This is an interface of ov::anet_lm::ChatHistory
 */
struct anet_lm_chat_history_opaque {
    std::shared_ptr<ov::anet_lm::ChatHistory> object;
};

/**
 * @struct anet_lm_json_container_opaque
 * @brief This is an interface of ov::anet_lm::JsonContainer
 */
struct anet_lm_json_container_opaque {
    std::shared_ptr<ov::anet_lm::JsonContainer> object;
};
