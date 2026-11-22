// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <memory>
#include <napi.h>

#include <filesystem>
#include <set>

#include "openvino/core/type/element_type.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/automatic_speech_recognition/pipeline.hpp"
#include "anet_lm/image_generation/generation_config.hpp"
#include "anet_lm/image_generation/image_generation_perf_metrics.hpp"
#include "anet_lm/rag/text_embedding_pipeline.hpp"
#include "anet_lm/rag/text_rerank_pipeline.hpp"
#include "anet_lm/visual_language/pipeline.hpp"
#include "anet_lm/speech_generation/speech_generation_config.hpp"
#include "anet_lm/speech_generation/speech_generation_perf_metrics.hpp"
#include "anet_lm/speech_generation/text2speech_pipeline.hpp"
#include "anet_lm/whisper_pipeline.hpp"
#include "openvino/openvino.hpp"

template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

using GenerateInputs = std::variant<ov::anet_lm::StringInputs, ov::anet_lm::ChatHistory>;
using VLMGenerateInputs = std::variant<std::string, ov::anet_lm::ChatHistory>;

#define VALIDATE_ARGS_COUNT(info, expected_count, method_name)                                 \
    if (info.Length() != expected_count) {                                                     \
        Napi::TypeError::New(info.Env(), method_name " expects " #expected_count " arguments") \
            .ThrowAsJavaScriptException();                                                     \
        return info.Env().Undefined();                                                         \
    }

/**
 * @brief  Template function to convert Javascript data types into C++ data types
 * @tparam TargetType destinated C++ data type
 * @param info Napi::CallbackInfo contains all arguments passed to a function or method
 * @param idx specifies index of a argument inside info.
 * @return specified argument converted to a TargetType.
 */
template <typename TargetType>
TargetType js_to_cpp(const Napi::Env& env, const Napi::Value& value);

/** @brief  A template specialization for TargetType ov::Any */
template <>
ov::Any js_to_cpp<ov::Any>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::AnyMap */
template <>
ov::AnyMap js_to_cpp<ov::AnyMap>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::string */
template <>
std::map<std::string, int64_t> js_to_cpp<std::map<std::string, int64_t>>(const Napi::Env& env,
                                                                         const Napi::Value& value);
template <>
std::string js_to_cpp<std::string>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::filesystem::path */
template <>
std::filesystem::path js_to_cpp<std::filesystem::path>(const Napi::Env& env, const Napi::Value& value);
template <>
int64_t js_to_cpp<int64_t>(const Napi::Env& env, const Napi::Value& value);
template <>
size_t js_to_cpp<size_t>(const Napi::Env& env, const Napi::Value& value);
template <>
double js_to_cpp<double>(const Napi::Env& env, const Napi::Value& value);
template <>
float js_to_cpp<float>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<std::string> */
template <>
std::vector<std::string> js_to_cpp<std::vector<std::string>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<int64_t> js_to_cpp<std::vector<int64_t>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<size_t> js_to_cpp<std::vector<size_t>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<std::pair<size_t, size_t>> js_to_cpp<std::vector<std::pair<size_t, size_t>>>(const Napi::Env& env,
                                                                                         const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::StopCriteria (accepts number 0, 1, 2) */
template <>
ov::anet_lm::StopCriteria js_to_cpp<ov::anet_lm::StopCriteria>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<double> (e.g. raw speech) */
template <>
std::vector<double> js_to_cpp<std::vector<double>>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<float> (e.g. raw speech) */
template <>
std::vector<float> js_to_cpp<std::vector<float>>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::StringInputs */
template <>
ov::anet_lm::StringInputs js_to_cpp<ov::anet_lm::StringInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType GenerateInputs */
template <>
GenerateInputs js_to_cpp<GenerateInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType VLMGenerateInputs */
template <>
VLMGenerateInputs js_to_cpp<VLMGenerateInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::JsonContainer */
template <>
ov::anet_lm::JsonContainer js_to_cpp<ov::anet_lm::JsonContainer>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::SchedulerConfig */
template <>
ov::anet_lm::SchedulerConfig js_to_cpp<ov::anet_lm::SchedulerConfig>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::StructuredOutputConfig */
template <>
ov::anet_lm::StructuredOutputConfig js_to_cpp<ov::anet_lm::StructuredOutputConfig>(const Napi::Env& env,
                                                                               const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::StructuredOutputConfig::Tag */
template <>
ov::anet_lm::StructuredOutputConfig::Tag js_to_cpp<ov::anet_lm::StructuredOutputConfig::Tag>(const Napi::Env& env,
                                                                                         const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::StructuredOutputConfig::StructuralTag */
template <>
ov::anet_lm::StructuredOutputConfig::StructuralTag js_to_cpp<ov::anet_lm::StructuredOutputConfig::StructuralTag>(
    const Napi::Env& env,
    const Napi::Value& value);
template <>
ov::Tensor js_to_cpp<ov::Tensor>(const Napi::Env& env, const Napi::Value& value);
template <>
std::shared_ptr<ov::anet_lm::Parser> js_to_cpp<std::shared_ptr<ov::anet_lm::Parser>>(const Napi::Env& env,
                                                                                 const Napi::Value& value);
template <>
std::vector<std::shared_ptr<ov::anet_lm::Parser>> js_to_cpp<std::vector<std::shared_ptr<ov::anet_lm::Parser>>>(
    const Napi::Env& env,
    const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::GenerationConfig */
template <>
ov::anet_lm::GenerationConfig js_to_cpp<ov::anet_lm::GenerationConfig>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::WhisperGenerationConfig */
template <>
ov::anet_lm::WhisperGenerationConfig js_to_cpp<ov::anet_lm::WhisperGenerationConfig>(const Napi::Env& env,
                                                                                 const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::anet_lm::SpeechGenerationConfig */
template <>
ov::anet_lm::SpeechGenerationConfig js_to_cpp<ov::anet_lm::SpeechGenerationConfig>(const Napi::Env& env,
                                                                               const Napi::Value& value);
template <>
ov::anet_lm::ImageGenerationConfig js_to_cpp<ov::anet_lm::ImageGenerationConfig>(const Napi::Env& env,
                                                                              const Napi::Value& value);
template <>
std::vector<ov::Tensor> js_to_cpp<std::vector<ov::Tensor>>(const Napi::Env& env, const Napi::Value& value);
/**
 * @brief  Unwraps a C++ object from a JavaScript wrapper.
 * @tparam TargetType The C++ class type to extract.
 * @return Reference to the unwrapped C++ object. Valid only while the JS wrapper is alive.
 *         Callers that store the result for async use (e.g. in a variant passed to another thread) must copy.
 */
template <typename TargetType>
TargetType& unwrap(const Napi::Env& env, const Napi::Value& value);

template <>
ov::anet_lm::PerfMetrics& unwrap<ov::anet_lm::PerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::anet_lm::VLMPerfMetrics& unwrap<ov::anet_lm::VLMPerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::anet_lm::WhisperPerfMetrics& unwrap<ov::anet_lm::WhisperPerfMetrics>(const Napi::Env& env,
                                                                      const Napi::Value& value);

template <>
ov::anet_lm::ASRPerfMetrics& unwrap<ov::anet_lm::ASRPerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::anet_lm::SpeechGenerationPerfMetrics& unwrap<ov::anet_lm::SpeechGenerationPerfMetrics>(const Napi::Env& env,
                                                                                        const Napi::Value& value);

template <>
ov::anet_lm::ImageGenerationPerfMetrics& unwrap<ov::anet_lm::ImageGenerationPerfMetrics>(const Napi::Env& env,
                                                                                       const Napi::Value& value);

ov::anet_lm::ChatHistory unwrap_chat_history(const Napi::Env& env, const Napi::Value& value);

/**
 * @brief  Template function to convert C++ data types into Javascript data types
 * @tparam TargetType Destinated Javascript data type.
 * @tparam SourceType C++ data type.
 * @param info Contains the environment in which to construct a JavaScript object.
 * @return SourceType converted to a TargetType.
 */
template <typename SourceType, typename TargetType>
TargetType cpp_to_js(const Napi::Env& env, const SourceType& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType int64_t */
template <>
Napi::Value cpp_to_js<int64_t, Napi::Value>(const Napi::Env& env, const int64_t& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType size_t */
template <>
Napi::Value cpp_to_js<size_t, Napi::Value>(const Napi::Env& env, const size_t& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType float */
template <>
Napi::Value cpp_to_js<float, Napi::Value>(const Napi::Env& env, const float& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::EmbeddingResult */
template <>
Napi::Value cpp_to_js<ov::anet_lm::EmbeddingResult, Napi::Value>(const Napi::Env& env,
                                                               const ov::anet_lm::EmbeddingResult& embedding_result);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::EmbeddingResults */
template <>
Napi::Value cpp_to_js<ov::anet_lm::EmbeddingResults, Napi::Value>(const Napi::Env& env,
                                                                const ov::anet_lm::EmbeddingResults& embedding_result);

/** @brief  A template specialization for TargetType Napi::Value and SourceType std::vector<std::string> */
template <>
Napi::Value cpp_to_js<std::vector<std::string>, Napi::Value>(const Napi::Env& env,
                                                             const std::vector<std::string>& value);
/** @brief  A template specialization for TargetType Napi::Value and SourceType std::set<std::string> (JS Set) */
template <>
Napi::Value cpp_to_js<std::set<std::string>, Napi::Value>(const Napi::Env& env, const std::set<std::string>& value);
/** @brief  A template specialization for TargetType Napi::Value and SourceType std::set<int64_t> (JS Set) */
template <>
Napi::Value cpp_to_js<std::set<int64_t>, Napi::Value>(const Napi::Env& env, const std::set<int64_t>& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType std::vector<float> */
template <>
Napi::Value cpp_to_js<std::vector<float>, Napi::Value>(const Napi::Env& env, const std::vector<float>& value);

template <>
Napi::Value cpp_to_js<std::vector<double>, Napi::Value>(const Napi::Env& env, const std::vector<double>& value);

template <>
Napi::Value cpp_to_js<std::vector<size_t>, Napi::Value>(const Napi::Env& env, const std::vector<size_t>& value);

template <>
Napi::Value cpp_to_js<ov::anet_lm::JsonContainer, Napi::Value>(const Napi::Env& env,
                                                             const ov::anet_lm::JsonContainer& json_container);

template <>
Napi::Value cpp_to_js<std::vector<ov::anet_lm::JsonContainer>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<ov::anet_lm::JsonContainer>& value);

template <>
Napi::Value cpp_to_js<std::vector<std::pair<size_t, float>>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<std::pair<size_t, float>>& rerank_results);

template <>
Napi::Value cpp_to_js<ov::Tensor, Napi::Value>(const Napi::Env& env, const ov::Tensor& tensor);

template <>
Napi::Value cpp_to_js<ov::anet_lm::TokenizedInputs, Napi::Value>(const Napi::Env& env,
                                                               const ov::anet_lm::TokenizedInputs& tokenized_inputs);

/** @brief  A template specialization for TargetType Napi::Value and SourceType
 * ov::anet_lm::StructuredOutputConfig::StructuralTag */
template <>
Napi::Value cpp_to_js<ov::anet_lm::StructuredOutputConfig::StructuralTag, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::StructuredOutputConfig::StructuralTag& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::StructuredOutputConfig */
template <>
Napi::Value cpp_to_js<ov::anet_lm::StructuredOutputConfig, Napi::Value>(const Napi::Env& env,
                                                                      const ov::anet_lm::StructuredOutputConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType
 * std::vector<std::shared_ptr<ov::anet_lm::Parser>> */
template <>
Napi::Value cpp_to_js<std::vector<std::shared_ptr<ov::anet_lm::Parser>>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<std::shared_ptr<ov::anet_lm::Parser>>& parsers);

/**
 * @brief  Template function to convert C++ map into Javascript Object. Map key must be std::string.
 * @tparam MapElementType C++ data type of map elements.
 */

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::GenerationConfig */
template <>
Napi::Value cpp_to_js<ov::anet_lm::GenerationConfig, Napi::Value>(const Napi::Env& env,
                                                                const ov::anet_lm::GenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::WhisperGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::anet_lm::WhisperGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::WhisperGenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::ASRGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::anet_lm::ASRGenerationConfig, Napi::Value>(const Napi::Env& env,
                                                                   const ov::anet_lm::ASRGenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::SpeechGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::anet_lm::SpeechGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::SpeechGenerationConfig& config);

template <>
Napi::Value cpp_to_js<ov::anet_lm::ImageGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::ImageGenerationConfig& config);

template <>
Napi::Value cpp_to_js<ov::anet_lm::RawImageGenerationPerfMetrics, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::RawImageGenerationPerfMetrics& metrics);

template <>
Napi::Value cpp_to_js<ov::anet_lm::ImageGenerationPerfMetrics, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::ImageGenerationPerfMetrics& metrics);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::anet_lm::StopCriteria */
template <>
Napi::Value cpp_to_js<ov::anet_lm::StopCriteria, Napi::Value>(const Napi::Env& env, const ov::anet_lm::StopCriteria& value);

template <>
Napi::Value cpp_to_js<ov::anet_lm::GenerationFinishReason, Napi::Value>(
    const Napi::Env& env,
    const ov::anet_lm::GenerationFinishReason& value);

template <>
Napi::Value cpp_to_js<std::vector<ov::anet_lm::GenerationFinishReason>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<ov::anet_lm::GenerationFinishReason>& value);

template <typename MapElementType>
Napi::Object cpp_map_to_js_object(const Napi::Env& env, const std::map<std::string, MapElementType>& map) {
    Napi::Object obj = Napi::Object::New(env);
    for (const auto& [k, v] : map) {
        obj.Set(k, v);
    }
    return obj;
}

bool is_napi_value_int(const Napi::Env& env, const Napi::Value& num);

bool is_chat_history(const Napi::Env& env, const Napi::Value& value);

std::shared_ptr<ov::anet_lm::Parser> get_native_parser(const Napi::Env& env, const Napi::Object& object);

std::string json_stringify(const Napi::Env& env, const Napi::Value& value);

Napi::Value json_parse(const Napi::Env& env, const std::string& value);

Napi::Function get_prototype_from_ov_addon(const Napi::Env& env, const std::string& ctor_name);

Napi::Object to_decoded_result(const Napi::Env& env, const ov::anet_lm::DecodedResults& results);

Napi::Object to_vlm_decoded_result(const Napi::Env& env, const ov::anet_lm::VLMDecodedResults& results);

Napi::Object to_whisper_decoded_result(const Napi::Env& env, const ov::anet_lm::WhisperDecodedResults& results);

Napi::Object to_asr_decoded_result(const Napi::Env& env, const ov::anet_lm::ASRDecodedResults& results);

Napi::Object to_text2speech_decoded_result(const Napi::Env& env, const ov::anet_lm::Text2SpeechDecodedResults& results);
