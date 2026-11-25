#pragma once

#include "common/checkMacros.h"
#include "runtime/decoding/decodingStrategy.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

class BlockDiffusionDecoder final : public DecodingStrategy
{
public:
    explicit BlockDiffusionDecoder(
        DecodingRuntimeContext& runtime, std::filesystem::path const& engineDir, cudaStream_t stream);

    DecodingStrategyKind kind() const noexcept override
    {
        return DecodingStrategyKind::kBlockDiffusion;
    }

    char const* name() const noexcept override
    {
        return "block_diffusion";
    }

    bool isSpeculative() const noexcept override
    {
        return false;
    }

    DecodingKvHeadroomPolicy kvHeadroom() const override
    {
        // Every denoise step materializes a full canvas in the base KV cache, irrespective of
        // how many positions are eventually committed. Reserve it before prefill so decode
        // cannot overrun a capacity that was sized only for the accepted prefix.
        DecodingKvHeadroom const headroom{/*.baseExtraTokens=*/mCanvasLen, /*.draftExtraTokens=*/0};
        return {/*.plain=*/headroom, /*.jumpForward=*/headroom};
    }

    DecodingTokenStateContract tokenStateContract() const noexcept override
    {
        return DecodingTokenStateContract::kFullyCommitted;
    }

    bool decodeStep(DecodingInferenceContext& context) override;
    bool captureCudaGraphs(cudaStream_t stream) override;

    int64_t getRequiredContextMemorySize() const noexcept override;
    void setContextMemory(Tensor& memory) override;

    void resetForNewSequences(Tensor&, cudaStream_t) override {}
    void onBatchEvict(std::vector<int32_t> const&, int32_t, int32_t, Tensor&, cudaStream_t) override {}

private:
    struct DenoiseStepParams
    {
        int32_t batchSize{0};
        int32_t canvasLen{0};
        int32_t step{0};
        std::vector<int32_t> const* validCanvasLengths{nullptr};
        std::vector<int32_t> const* committedLengths{nullptr};
        std::vector<ResidentRef> const* residentRefs{nullptr};
        float selfConditioningTemperature{0.0F};
        cudaStream_t stream{};
    };

    bool initializeCanvas(int32_t batchSize, int32_t canvasLen, cudaStream_t stream);
    bool prepareCanvasMetadata(int32_t batchSize, int32_t canvasLen, InferenceDims const& dims, cudaStream_t stream,
        std::vector<int32_t> const* queryLengths = nullptr, std::vector<int32_t> const* pastLengths = nullptr,
        std::vector<ResidentRef> const* residentRefs = nullptr);
    bool updateSelfConditioningTemperature(float temperature, cudaStream_t stream);
    bool prepareUnifiedConditioning(
        int32_t batchSize, int32_t canvasLen, int32_t step, float temperature, cudaStream_t stream);
    void bindUnifiedBackboneTensors();
    void bindDefaultSelfConditioningTensors();
    Tensor& currentDenoiseLogits() noexcept;
    bool runDenoiseStep(DenoiseStepParams const& params);
    bool sampleCanvasEntropyBound(
        int32_t batchSize, int32_t canvasLen, int32_t step, int32_t maxDenoisingSteps, cudaStream_t stream);
    int32_t effectiveMaxDenoisingSteps(DecodingInferenceContext const& context) const noexcept;
    float denoiseTemperature(int32_t step, int32_t maxDenoisingSteps) const noexcept;
    float denoiseTemperature(int32_t step) const noexcept;
    bool copyCanvasStateToHost(int32_t batchSize, int32_t canvasLen, cudaStream_t stream);
    void fillCommittedLengths(DecodingInferenceContext const& context, std::vector<int32_t>& committedLengths) const;
    bool compactCommitCanvas(int32_t batchSize, int32_t canvasLen, int32_t maxBlockLen,
        std::vector<int32_t> const& commitLengths, cudaStream_t stream);
    bool commitBlock(DecodingInferenceContext& context, std::vector<int32_t> const& commitLengths, int32_t canvasLen);

    DecodingRuntimeContext& mRuntime;
    Tensor mCanvasIds;
    Tensor mArgmaxCanvasIds;
    Tensor mSampledCanvasIds;
    Tensor mCommitCanvasIds;
    Tensor mCommitLengths;
    Tensor mSelfConditioningEmbedsA;
    Tensor mSelfConditioningEmbedsB;
    Tensor mSelfConditioningTemperature;
    Tensor mHostSelfConditioningTemperature;
    Tensor mPreviousArgmaxIds;
    Tensor mStableCounts;
    Tensor mAcceptedMask;
    Tensor mPrefixLengths;
    Tensor mHostPrefixLengths;
    std::vector<int32_t> mCommittedLengthsScratch;
    std::vector<int32_t> mRemainingLengthsScratch;
    std::vector<int32_t> mValidCanvasLengthsScratch;
    std::vector<int32_t> mCommitLengthsScratch;
    RaggedExecutionBatch mCanvasMetadataScratch;
    Tensor* mCurrentDenoiseLogits{nullptr};
    uint64_t mRandomOffset{0};
    int32_t mCanvasLen{0};
    int32_t mMaxConditioningSeqLen{0};
    int32_t mMaxDenoisingSteps{0};
};

} // namespace rt
} // namespace anet_edge_llm
