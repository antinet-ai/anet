#pragma once

#include "common/tensor.h"
#include "runtime/exec/scheduledStep.h"
#include "runtime/state/contextCache/contextCacheManager.h"
#include "runtime/state/kvPageTable.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace anet_edge_llm::rt
{

//! Retained read-only LLM prefixes, compacted into action request order.
struct ActionKvBatchView
{
    KVPageTable const& pageTable;
    Tensor const& kvLengthsDevice;
    Tensor const& kvLengthsHost;
    std::vector<int64_t> const& mropeDeltas;
    int32_t batchSize{};
};

//! Collects request-local terminal KV rows and materializes the final action-local paged batch.
class ActionKvBatchCollector
{
public:
    ActionKvBatchCollector(
        int32_t maxBatch, int32_t maxPagesPerSeq, int32_t numPages, ContextCacheManager* pageManager = nullptr);

    void beginRequest(std::vector<bool> const& actionSlots, std::vector<int64_t> const& mropeDeltas);
    void captureFinished(KVPageTable const& pageTable, Tensor const& deviceKvLengths,
        std::vector<int8_t> const& finished, std::vector<int32_t> const& originalIndices,
        std::vector<ResidentRef> const& residentRefs, cudaStream_t stream);
    //! Complete pending snapshots after length transfers finish. Managed snapshots complete inside captureFinished.
    void completeCapture();

    //! Validate completeness and materialize one action-local logical KV batch.
    ActionKvBatchView materialize(cudaStream_t stream);
    //! Release retained prefix pins after all dependent GPU work on stream is terminal.
    void releaseMaterialized(cudaStream_t stream);

    std::vector<int32_t> const& originalRequestIndices() const noexcept;

private:
    struct SequenceSnapshot
    {
        int32_t finalKvLength{};
        std::vector<int32_t> pageIds;
    };

    int32_t mMaxBatch{};
    KVPageTable mPageTable;
    ContextCacheManager* mPageManager{};
    std::vector<CacheRequestLease> mCapturedPageLeases;
    Tensor mHostLengths;
    Tensor mDeviceLengths;
    std::vector<bool> mActionSlots;
    std::vector<int64_t> mRequestMropeDeltas;
    std::vector<uint8_t> mPending;
    std::vector<std::optional<SequenceSnapshot>> mByOriginalIndex;
    std::vector<int32_t> mOriginalRequestIndices;
    std::vector<int64_t> mDenseMropeDeltas;
    bool mMaterialized{};
};

} // namespace anet_edge_llm::rt
