#include "multimodal/pi05VisualRunner.h"

#include "common/pi05Bindings.h"

#include <stdexcept>

using anet_edge_llm::DataType;
using nvinfer1::Dims;

namespace anet_edge_llm
{
namespace pi05
{

Pi05VisualRunner::Pi05VisualRunner(std::string const& engineDir, Pi05PolicyConfig const& config, cudaStream_t stream)
    : mConfig(config)
    , mStream(stream)
{
    mEngine.load(engineDir, "visual");

    // The tower's batch axis counts views, not requests: a batched request with its
    // own cameras needs a profile built for batch * views.
    Dims const viewsMax
        = mEngine.engine->getProfileShape(binding_names::kPixelValues, 0, nvinfer1::OptProfileSelector::kMAX);
    mImageFeatures = rt::Tensor({viewsMax.d[0], mConfig.numImageTokens, mConfig.hiddenSize}, rt::DeviceType::kGPU,
        DataType::kHALF, "pi05::imageFeatures");

    CUDA_CHECK(cudaEventCreate(&mBegin));
    CUDA_CHECK(cudaEventCreate(&mEnd));
}

Pi05VisualRunner::~Pi05VisualRunner() noexcept
{
    for (cudaEvent_t event : {mBegin, mEnd})
    {
        if (event != nullptr)
        {
            cudaEventDestroy(event);
        }
    }
}

rt::Tensor const& Pi05VisualRunner::encode(rt::Tensor const& pixelValues)
{
    cudaEventRecord(mBegin, mStream);

    rt::Coords const shape = pixelValues.getShape();
    int32_t const views = static_cast<int32_t>(shape[0]);

    bool ok = mEngine.context->setInputShape(
        binding_names::kPixelValues, Dims{4, {views, 3, mConfig.imageSize, mConfig.imageSize}});
    ok &= mEngine.context->setTensorAddress(binding_names::kPixelValues, const_cast<void*>(pixelValues.rawPointer()));
    ok &= mImageFeatures.reshape({views, mConfig.numImageTokens, mConfig.hiddenSize});
    ok &= mEngine.context->setTensorAddress(binding_names::kImageFeatures, mImageFeatures.rawPointer());
    if (!ok || !mEngine.context->enqueueV3(mStream))
    {
        throw std::runtime_error("pi0.5 visual engine execution failed");
    }

    cudaEventRecord(mEnd, mStream);
    return mImageFeatures;
}

float Pi05VisualRunner::getElapsedMs() const noexcept
{
    float elapsed = 0.0F;
    if (cudaEventElapsedTime(&elapsed, mBegin, mEnd) != cudaSuccess)
    {
        return 0.0F;
    }
    return elapsed;
}

} // namespace pi05
} // namespace anet_edge_llm
