#include "multimodal/cosmos3/cosmos3EdgeViTRunner.h"
#include "common/checkMacros.h"
#include "kernels/preprocessKernels/imageUtilKernels.h"
#include <cmath>

namespace anet_edge_llm
{
namespace rt
{

bool Cosmos3EdgeViTRunner::validateExtraConfig(nlohmann::json const& jsonConfig)
{
    auto const& visionConfig = jsonConfig["vision_config"];
    // SigLIP2 stores its learned pos-emb size as num_patches (256 -> 16x16 grid); the runtime resizes it to
    // each image grid through the inherited Qwen3-VL fast-pos-emb bilinear idx/weight inputs.
    auto const numPatches = visionConfig["num_patches"].get<int64_t>();
    mNumGridPerSide = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(numPatches))));
    if (mNumGridPerSide <= 0 || mNumGridPerSide * mNumGridPerSide != numPatches)
    {
        LOG_ERROR("vision_config.num_patches = %ld is not a positive square", numPatches);
        return false;
    }
    mNumDeepstackFeatures = 0;       // SigLIP2 has no deepstack taps
    mConfig.mropeInterleaved = true; // Cosmos3-Edge uses interleaved mrope_section [24, 20, 20] (architectural)
    return true;
}

void Cosmos3EdgeViTRunner::buildExtraInputs(
    std::vector<VisionSpan> const& spans, int64_t totalSeqLength, int64_t /*totalImageTokens*/, cudaStream_t stream)
{
    check::check(mFastPosEmbIdx.reshape({4, totalSeqLength}), "Tensor reshape failed");
    check::check(mFastPosEmbWeight.reshape({4, totalSeqLength}), "Tensor reshape failed");

    for (auto const& span : spans)
    {
        kernel::initFastPosEmbedCosmos3ViT(mFastPosEmbIdx, mFastPosEmbWeight,
            {span.vit.gridT, span.vit.gridH, span.vit.gridW}, mConfig.mergeSize, mNumGridPerSide, span.vit.patchStart,
            stream);
    }
}

bool Cosmos3EdgeViTRunner::validateAndFillConfig(std::string const& engineDir)
{
    if (!Qwen3VLViTRunner::validateAndFillConfig(engineDir))
    {
        return false;
    }
    // SigLIP2 has no temporal patching: its preprocessor config has no temporal_patch_size and the base
    // defaults it to 1. Anything else means a foreign preprocessor config was exported with this engine.
    if (mConfig.temporalPatchSize != 1)
    {
        LOG_ERROR("Cosmos3-Edge expects temporal_patch_size == 1, got %ld", mConfig.temporalPatchSize);
        return false;
    }
    // Linear patch embed over one [3, patchSize, patchSize] patch — the engine's packed-patch input width.
    int64_t const expectedInputDim = 3 * mConfig.patchSize * mConfig.patchSize;
    if (mConfig.inputDim != expectedInputDim)
    {
        LOG_ERROR(
            "Visual engine input dim %ld does not match the SigLIP2 Linear patch-embed width %ld "
            "(3 * patchSize^2, patchSize = %ld)",
            mConfig.inputDim, expectedInputDim, mConfig.patchSize);
        return false;
    }
    return true;
}

} // namespace rt
} // namespace anet_edge_llm
