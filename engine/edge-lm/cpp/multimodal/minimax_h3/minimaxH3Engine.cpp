#include "multimodal/minimax_h3/minimaxH3Engine.h"

#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/trtInterop.h"

#include <filesystem>
#include <fstream>

namespace anet_edge_lm
{
namespace rt
{
namespace minimax_h3
{

MiniMaxH3Engine::MiniMaxH3Engine(std::string const& artifactDir, std::string const& component, cudaStream_t stream)
    : mComponent(component)
{
    std::filesystem::path const directory(artifactDir);
    std::filesystem::path const configPath = directory / "config.json";
    std::ifstream configFile(configPath);
    EDGE_LM_CHECK(configFile.is_open(), "Missing MiniMax-H3 config: " + configPath.string());
    configFile >> mConfig;

    mRuntime.reset(nvinfer1::createInferRuntime(TrtLogger::instance()));
    EDGE_LM_CHECK(mRuntime != nullptr, "Failed to create a TensorRT runtime");
    std::filesystem::path const enginePath = directory / (mComponent + ".engine");
    mEngine = deserializeCudaEngineFromFile(*mRuntime, enginePath);
    EDGE_LM_CHECK(mEngine != nullptr, "Failed to load MiniMax-H3 engine: " + enginePath.string());
    mWeights.load(directory, configPath, stream);
    rt::refitEngineIfNeeded(*mEngine, rt::EngineRefitOptions{mWeights.takeRefitWeights(), stream});
    mContext.reset(mEngine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kSTATIC));
    EDGE_LM_CHECK(mContext != nullptr, "Failed to create a context for MiniMax-H3 " + mComponent);
    setNonBlockingAuxStreams(mContext.get(), mEngine.get(), mAuxStreams);
    if (mWeights.size() > 0)
    {
        mWeights.bindToContext(*mEngine, *mContext, mComponent);
    }
    LOG_INFO("Loaded MiniMax-H3 %s engine (%zu checkpoint weights, context memory %.1f MiB)", mComponent.c_str(),
        mWeights.size(), static_cast<double>(mEngine->getDeviceMemorySizeV2()) / (1024.0 * 1024.0));
}

void MiniMaxH3Engine::bind(char const* name, rt::Tensor& tensor)
{
    bind(name, tensor.rawPointer(), tensor.getShape());
}

void MiniMaxH3Engine::bind(char const* name, void* data, rt::Coords const& inputShape)
{
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
    {
        EDGE_LM_CHECK(mContext->setInputShape(name, toTrtDims(inputShape)),
            "Invalid shape for MiniMax-H3 " + mComponent + " input " + name);
    }
    EDGE_LM_CHECK(mContext->setTensorAddress(name, data), "Failed to bind MiniMax-H3 " + mComponent + " tensor " + name);
}

void MiniMaxH3Engine::enqueue(cudaStream_t stream)
{
    EDGE_LM_CHECK(mContext->enqueueV3(stream), "MiniMax-H3 " + mComponent + " enqueue failed");
}

} // namespace minimax_h3
} // namespace rt
} // namespace anet_edge_lm
