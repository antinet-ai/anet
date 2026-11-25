#pragma once

#include "safetyAttentionPlugin.h"
#include <NvInferVersion.h>

namespace anet_edge_llm
{
namespace safety
{

//! Return the plugin-DSO-owned process recorder used for all registry operations.
//! The recorder, creators, and their DSO remain alive until process exit.
ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT nvinfer2::safe::ISafeRecorder& processRegistrationRecorder() noexcept;

//! Register admitted creators against processRegistrationRecorder().
//! Initialization only and externally serialized with other registry operations. Any error is terminal;
//! do not retry registration or substitute the Standard registry.
ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT nvinfer1::ErrorCode registerSafetyPlugins(
    nvinfer2::safe::ISafePluginRegistry& registry) noexcept;

} // namespace safety
} // namespace anet_edge_llm
