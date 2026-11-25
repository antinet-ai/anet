#pragma once

#include <initializer_list>
#include <memory>
#include <string>

namespace anet_edge_llm::safety::builder
{

class SafetyPluginRegistration;

struct SafetyPluginDescriptor
{
    char const* pluginNamespace;
    char const* pluginName;
    char const* pluginVersion;
};

//! Load the Safety plugin library and register the required creators.
//! The returned object keeps the library loaded and deregisters creators before
//! unloading it.
std::unique_ptr<SafetyPluginRegistration> loadSafetyPlugins(
    std::string const& configuredPath, std::initializer_list<SafetyPluginDescriptor> requiredPlugins);

class SafetyPluginRegistration
{
public:
    virtual ~SafetyPluginRegistration() noexcept = default;

    //! Bind attention creators before parsing ONNX; remote tuning performs no local CUDA setup.
    virtual bool initializeAttentionModules(bool remoteAutoTuning) noexcept = 0;

    //! Complete profiling while TRT objects and their borrowed buffers are still alive.
    virtual bool completeGpuWork() noexcept = 0;

    //! Destroy all TRT objects first. Returns false if GPU completion or teardown fails.
    virtual bool finishBuild() noexcept = 0;
};

} // namespace anet_edge_llm::safety::builder
