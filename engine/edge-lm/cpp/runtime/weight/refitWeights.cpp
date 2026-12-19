#include "runtime/weight/refitWeights.h"

#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/trtInterop.h"

#include <algorithm>
#include <string>
#include <unordered_map>

namespace anet_edge_lm
{
namespace rt
{

bool validateWeightlessConfig(nlohmann::json const& config)
{
    if (config.contains("weightless_engine"))
    {
        EDGE_LM_CHECK(config.at("weightless_engine").is_boolean(), "weightless_engine must be a boolean");
    }
    bool const enabled = config.value("weightless_engine", false);
    auto const bindings = config.value("checkpoint_weight_bindings", nlohmann::json::array());
    EDGE_LM_CHECK(bindings.is_array(), "checkpoint_weight_bindings must be an array");
    bool hasRefit = false;
    for (auto const& binding : bindings)
    {
        EDGE_LM_CHECK(binding.is_object(), "Checkpoint weight bindings must be objects");
        std::string const destination = binding.value("destination", "input");
        EDGE_LM_CHECK(destination == "input" || destination == "refit", "Unknown checkpoint weight destination");
        if (destination == "refit")
        {
            hasRefit = true;
            EDGE_LM_CHECK(binding.value("role", "") != "embedding" && binding.value("engine_name", "") != "__embedding__"
                    && !binding.contains("plugin_resource_id") && !binding.contains("plugin_resource_kind"),
                "Embedding tables and plugin resources cannot be refit weights");
        }
    }
    EDGE_LM_CHECK(enabled == hasRefit, "weightless_engine metadata and refit bindings must be present together");
#if !defined(ENABLE_EXPERIMENTAL_WEIGHTLESS)
    EDGE_LM_CHECK(!enabled,
        "Weightless engine requires a runtime built with ENABLE_EXPERIMENTAL_WEIGHTLESS=ON and qualified internal TRT");
#endif
    return enabled;
}

void refitEngineIfNeeded(nvinfer1::ICudaEngine& engine, EngineRefitOptions refit)
{
    if (refit.weights != nullptr)
    {
        refitEngine(engine, *refit.weights, refit.stream);
    }
#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS) && !IS_TRT_RTX
    else
    {
        // Null-placeholder plans can have zero serialized weight bytes; only -1 denotes a non-stripped engine.
        EDGE_LM_CHECK(engine.getEngineStat(nvinfer1::EngineStat::kSTRIPPED_WEIGHTS_SIZE) < 0,
            "Stripped engine requires weightless metadata and checkpoint refit weights");
    }
#endif
}

void refitEngine(nvinfer1::ICudaEngine& engine, RefitWeightSet const& weights, cudaStream_t stream)
{
#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS) && !IS_TRT_RTX
    EDGE_LM_CHECK(stream != nullptr, "Weightless refit requires an explicit non-default CUDA stream");
    EDGE_LM_CHECK(!weights.weights.empty(), "Weightless engine has no refit weights");
    auto refitter = std::unique_ptr<nvinfer1::IRefitter>(nvinfer1::createInferRefitter(engine, TrtLogger::instance()));
    EDGE_LM_CHECK(refitter != nullptr, "Failed to create weightless engine refitter");
    int32_t const count = refitter->getAllWeights(0, nullptr);
    EDGE_LM_CHECK(count > 0 && static_cast<size_t>(count) == weights.weights.size(),
        "Engine refittable-weight count differs from checkpoint manifest");
    std::vector<char const*> names(count);
    EDGE_LM_CHECK(refitter->getAllWeights(count, names.data()) == count, "Failed to enumerate refit weights");
    std::unordered_map<std::string, Tensor const*> supplied;
    for (auto const& tensor : weights.weights)
    {
        EDGE_LM_CHECK(supplied.emplace(tensor.getName(), &tensor).second, "Duplicate refit weight: " + tensor.getName());
    }
    for (char const* name : names)
    {
        EDGE_LM_CHECK(name != nullptr, "Engine returned a null refit weight name");
        auto const entry = supplied.find(name);
        EDGE_LM_CHECK(entry != supplied.end(), "Checkpoint manifest is missing refit weight: " + std::string(name));
        Tensor const& tensor = *entry->second;
        auto const prototype = refitter->getWeightsPrototype(name);
        // Tensor storage is byte-addressable; native FP4 weights retain the
        // checkpoint's packed U8 shape until they reach TensorRT's refitter.
        bool const packedFp4 = fromTrt(prototype.type) == anet_edge_lm::DataType::kFP4
            && tensor.getDataType() == anet_edge_lm::DataType::kUINT8 && prototype.count > 0 && prototype.count % 2 == 0
            && tensor.getShape().volume() == prototype.count / 2;
        EDGE_LM_CHECK(tensor.getDeviceType() == DeviceType::kGPU && tensor.rawPointer() != nullptr
                && (packedFp4
                    || (tensor.getDataType() == fromTrt(prototype.type)
                        && tensor.getShape().volume() == prototype.count)),
            "Refit weight has incompatible storage, dtype or count: " + std::string(name));
        nvinfer1::Weights const values{prototype.type, tensor.rawPointer(), prototype.count};
        EDGE_LM_CHECK(refitter->setNamedWeights(name, values, nvinfer1::TensorLocation::kDEVICE),
            "Failed to supply refit weight: " + std::string(name));
    }
    EDGE_LM_CHECK(refitter->getMissingWeights(0, nullptr) == 0, "Engine still has missing refit weights");
    detail::completeRefit(
        [&] { return refitter->refitCudaEngineAsync(stream); }, [&] { return cudaStreamSynchronize(stream); });
#else
    (void) engine;
    (void) weights;
    (void) stream;
    EDGE_LM_CHECK(false, "Weightless refit is unavailable in this runtime build");
#endif
}

} // namespace rt
} // namespace anet_edge_lm
