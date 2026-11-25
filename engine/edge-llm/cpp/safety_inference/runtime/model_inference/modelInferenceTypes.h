#pragma once

#include "safety_inference/runtime/safetyStatus.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace anet_edge_llm::safety
{

//! Stage identifiers refer to immutable model-definition storage.
using LMStageId = std::string_view;

struct LMStageContext;

//! Runner invokes preparation after selecting its initialized context and before graph execution.
using LMStagePrepareCallback = SafetyStatus (*)(LMStageContext const& context, void* userData) noexcept;

//! Borrowed Runner output; the prepared context outlives request processing.
struct LMStageOutputs
{
    LMStageContext const* context{nullptr};
};

struct TokenIdView
{
    int32_t const* data{nullptr};
    std::size_t size{0};
};

//! Storage is prepared during Initialization and outlives the request strategy.
struct TokenIdBuffer
{
    int32_t* data{nullptr};
    std::size_t capacity{0};
};

enum class FinishReason
{
    kNotFinished,
    kEndId,
    kLength,
    kError,
};

} // namespace anet_edge_llm::safety
