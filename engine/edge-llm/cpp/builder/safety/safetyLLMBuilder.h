#pragma once

#include "builder/safety/safetyBuilderConfig.h"

#include <NvInfer.h>
#include <filesystem>
#include <vector>

namespace anet_edge_llm::safety::builder
{

class SafetyLLMBuilder
{
public:
    SafetyLLMBuilder(std::filesystem::path onnxDir, std::filesystem::path engineDir, SafetyLLMBuilderConfig config);

    bool build() noexcept;

private:
    bool parseConfig() noexcept;
    bool setupOptimizationProfiles(
        nvinfer1::IBuilder& builder, nvinfer1::IBuilderConfig& config, nvinfer1::INetworkDefinition const& network);
    bool setupStaticProfile(nvinfer1::IOptimizationProfile& profile, SafetyLLMStaticShapeProfile const& shapeProfile,
        nvinfer1::INetworkDefinition const& network) const;
    bool saveArtifacts(std::filesystem::path const& directory);

    std::filesystem::path mOnnxDir;
    std::filesystem::path mEngineDir;
    SafetyLLMBuilderConfig mBuilderConfig;
    int64_t mHiddenSize{0};
    int64_t mNumKVHeads{0};
    int64_t mHeadSize{0};
    int64_t mRotaryDim{0};
    Json mModelConfig;
};

} // namespace anet_edge_llm::safety::builder
