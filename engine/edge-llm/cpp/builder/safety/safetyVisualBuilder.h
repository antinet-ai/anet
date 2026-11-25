#pragma once

#include "builder/safety/safetyBuilderConfig.h"

#include <NvInfer.h>
#include <filesystem>

namespace anet_edge_llm::safety::builder
{

class SafetyVisualBuilder
{
public:
    SafetyVisualBuilder(
        std::filesystem::path onnxDir, std::filesystem::path engineDir, SafetyVisualBuilderConfig config);

    bool build() noexcept;

private:
    bool parseConfig() noexcept;
    bool setupOptimizationProfiles(
        nvinfer1::IBuilder& builder, nvinfer1::IBuilderConfig& config, nvinfer1::INetworkDefinition const& network);
    bool validateOutputTokenShape(nvinfer1::INetworkDefinition& network);
    bool saveArtifacts(std::filesystem::path const& directory);

    std::filesystem::path mOnnxDir;
    std::filesystem::path mEngineDir;
    SafetyVisualBuilderConfig mBuilderConfig;
    int64_t mNumChannels{0};
    int64_t mImageSizeH{0};
    int64_t mImageSizeW{0};
    int64_t mTokensPerTile{0};
    Json mModelConfig;
};

} // namespace anet_edge_llm::safety::builder
