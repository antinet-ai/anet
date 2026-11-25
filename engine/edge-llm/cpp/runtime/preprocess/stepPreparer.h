#pragma once

#include "common/tensor.h"
#include "runtime/config/inferencePhase.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/hybridCacheManager.h"
#include "runtime/state/pipelineIO.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace rt
{

//! Prepares per-step sequence metadata (selectTokenIndices, contextLengths).
//!
//! Extracted from the former `LLMEngineRunner::executePrefillStep()` and
//! `vanillaDecodingStepPrepareInputs()` / `vanillaDecodingStepBindTensors()`
//! methods. The class is stateless beyond configuration and a small host
//! scratch buffer for selectTokenIndices computation.
//!
//! Binding management is NOT this class's concern:
//!   * `kvcache_start_index` is a static registry binding whose per-phase
//!     shape comes from `InferenceDims::startIndexLen`.
//!   * `deepstack_embeds_*` bindings are owned by `DeepstackBinding` (the
//!     runtime calls `useRealFeatures` / `useZeroTarget` directly).
class StepPreparer
{
public:
    //! Construct with the engine configuration.
    explicit StepPreparer(LLMEngineConfig const& config);

    //! Prepare per-step sequence metadata (`selectTokenIndices`,
    //! `contextLengths`) for the given phase. Does not modify `tensorMap`.
    //!
    //! Fills PipelineIO:
    //!   - selectTokenIndices: prefill = ctxLen-1, decode = 0
    //!   - contextLengths: prefill = H2D copy from hostContextLengths,
    //!                     decode  = KV lengths (plugin) or zeros (native) + 1
    //!
    //! @param phase       Inference phase (Prefill or Decode).
    //! @param batchSize   Active batch size for this step.
    //! @param kvCache     KV cache to query for lengths.
    //! @param io          Pipeline I/O — selectTokenIndices & contextLengths are written.
    //! @param stream      CUDA stream for async operations.
    void prepare(
        InferencePhase phase, int32_t batchSize, HybridCacheManager& kvCache, PipelineIO& io, cudaStream_t stream);

private:
    LLMEngineConfig mConfig;

    //! Host-side scratch for computing selectTokenIndices before H2D copy.
    Tensor mHostSelectTokenIndices;
};

} // namespace rt
} // namespace anet_edge_llm
