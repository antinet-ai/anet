#pragma once

#include "safetyAttentionContract.h"
#include "safetyPluginExport.h"

#include <NvInferSafeRecorder.h>

namespace anet_edge_llm
{
namespace safety
{

class SafetyAttentionModules;

//! Initialization-only creator routing; serialize with all registry/builder/graph-creation operations.
//! Plugins capture a borrowed owner; clones retain it. The owner must outlive every plugin and graph.
class ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT SafetyAttentionModuleScope
{
public:
    explicit SafetyAttentionModuleScope(SafetyAttentionModules& modules) noexcept;
    ~SafetyAttentionModuleScope() noexcept;
    SafetyAttentionModuleScope(SafetyAttentionModuleScope const&) = delete;
    SafetyAttentionModuleScope& operator=(SafetyAttentionModuleScope const&) = delete;

private:
    SafetyAttentionModules* mPrevious;
};

//! Obtain a process-lifetime creator owned by the linked Safety plugin DSO.
//! The DSO must remain loaded until process exit, like the Safety registry itself.
ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT nvinfer2::safe::ISafePluginCreatorV3One& safetyAttentionCreator(
    AttentionRole role) noexcept;

} // namespace safety
} // namespace anet_edge_llm

//! Host builder/remote tuning entry point. LLM uses "trt"; ViT uses "anet_edge_llm".
extern "C" ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT nvinfer1::IPluginCreatorInterface* getSafetyPluginCreator(
    char const* pluginNamespace, char const* pluginName) noexcept;

//! Host-only bridge: the session and creator routing belong to the same plugin DSO.
//! A local caller keeps its CUDA context current and loads before initializing cudart.
extern "C" ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT int32_t createSafetyAttentionBuildSession(
    void** session, bool loadModules) noexcept;

//! Call only after GPU completion and destruction of all borrowing plugins.
//! On a terminal CUDA failure, discard the owner without unloading modules.
extern "C" ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT int32_t destroySafetyAttentionBuildSession(
    void* session, bool releaseModules) noexcept;
